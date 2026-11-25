"""Offline tests for Work Edition discovery and ISBN source checks."""

import asyncio

import pytest

from app.tools import bibliographic_tools, isbn_lookup


class FakeResponse:
	def __init__(self, payload: dict) -> None:
		self.payload = payload
		self.status_code = 200
		self.headers = {}

	def raise_for_status(self) -> None:
		return None

	def json(self) -> dict:
		return self.payload


class FakeClient:
	def __init__(self, **kwargs) -> None:
		self.calls: list[dict] = []

	async def __aenter__(self):
		return self

	async def __aexit__(self, *exc_info) -> None:
		return None

	async def get(self, url: str, *, params: dict) -> FakeResponse:
		self.calls.append(params)
		return FakeResponse(
			{
				'entries': [
					{
						'key': '/books/OL1M',
						'title': 'Database Systems',
						'isbn_10': ['0306406152'],
						'isbn_13': ['9780306406157'],
						'publishers': ['Example Press'],
						'publish_date': '2020',
					},
					{
						'key': '/books/OL2M',
						'title': 'Database Systems',
						'isbn_13': ['9780306406157'],
						'publishers': ['Example Press'],
						'publish_date': '2021',
					},
				]
			}
		)


def _result(record: dict, url: str) -> dict:
	return {'results': [record], 'source_urls': [url]}


def test_invalid_isbn_skips_external_search(monkeypatch: pytest.MonkeyPatch) -> None:
	async def unexpected(**kwargs):
		raise AssertionError('external search should not run')

	monkeypatch.setattr(isbn_lookup, 'search_google_books_editions', unexpected)
	monkeypatch.setattr(isbn_lookup, 'search_library_of_congress_digitized_books', unexpected)

	result = asyncio.run(isbn_lookup.inspect_open_library_work_editions_and_check_isbn(isbn='123'))

	assert result['results'][0]['valid_input_isbn'] == '123'
	assert result['results'][0]['isbn_checks'] == []
	assert 'Invalid ISBN' in result['limitations'][0]


def test_isbn10_normalizes_and_compares_google_books_with_loc(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	async def google(isbn: str, **kwargs) -> dict:
		assert isbn == '9780306406157'
		return _result(
			{
				'title': 'Database Systems',
				'authors': ['Ada Example'],
				'publisher': 'Example Press',
				'publication_year': 2020,
				'isbns': ['9780306406157'],
				'url': 'https://books.google.com/books?id=test',
			},
			'https://books.google.com/books?id=test',
		)

	async def loc(isbn: str, **kwargs) -> dict:
		assert isbn == '9780306406157'
		return _result(
			{
				'title': 'Database Systems',
				'authors': ['Ada Example'],
				'publisher': 'Example Press',
				'publication_year': 2020,
				'isbn': '9780306406157',
				'url': 'https://www.loc.gov/item/test/',
			},
			'https://www.loc.gov/item/test/',
		)

	monkeypatch.setattr(isbn_lookup, 'search_google_books_editions', google)
	monkeypatch.setattr(isbn_lookup, 'search_library_of_congress_digitized_books', loc)

	result = asyncio.run(
		isbn_lookup.inspect_open_library_work_editions_and_check_isbn(isbn='030-6406152')
	)
	check = result['results'][0]['isbn_checks'][0]

	assert check['isbn'] == '9780306406157'
	assert all(item['isbn_match'] for item in check['source_checks'])
	assert all(item['match'] for item in check['metadata_comparisons'])


def test_discovery_deduplicates_editions_and_isbn_formats(monkeypatch: pytest.MonkeyPatch) -> None:
	client = FakeClient()
	monkeypatch.setattr(bibliographic_tools.httpx, 'AsyncClient', lambda **kwargs: client)
	checked = []

	async def google(isbn: str, **kwargs) -> dict:
		checked.append(isbn)
		return {'results': [], 'source_urls': ['https://books.googleapis.com']}

	async def loc(isbn: str, **kwargs) -> dict:
		return {'results': [], 'source_urls': ['https://www.loc.gov/books/']}

	monkeypatch.setattr(isbn_lookup, 'search_google_books_editions', google)
	monkeypatch.setattr(isbn_lookup, 'search_library_of_congress_digitized_books', loc)

	result = asyncio.run(
		isbn_lookup.inspect_open_library_work_editions_and_check_isbn(
			work_id='OL123W',
			edition_limit=10,
		)
	)
	discovery = result['results'][0]

	assert len(discovery['editions']) == 2
	assert discovery['discovered_isbns'] == ['0306406152', '9780306406157']
	assert checked == ['9780306406157']
	assert len(client.calls) == 1
