"""Offline tests for bibliographic API tools."""

import asyncio

import httpx
import pytest

from app.tools import bibliographic_tools as tools


class FakeResponse:
	def __init__(self, payload: dict | Exception) -> None:
		self.payload = payload
		self.status_code = 200
		self.headers = {}

	def raise_for_status(self) -> None:
		if isinstance(self.payload, Exception):
			raise self.payload

	def json(self) -> dict:
		if isinstance(self.payload, Exception):
			raise self.payload
		return self.payload


class FakeClient:
	def __init__(self, response: FakeResponse) -> None:
		self.response = response
		self.calls: list[tuple[str, dict]] = []

	async def __aenter__(self):
		return self

	async def __aexit__(self, *exc_info) -> None:
		return None

	async def get(self, url: str, *, params: dict) -> FakeResponse:
		self.calls.append((url, params))
		return self.response


@pytest.fixture
def install_client(monkeypatch: pytest.MonkeyPatch):
	def install(payload: dict | Exception) -> FakeClient:
		client = FakeClient(FakeResponse(payload))
		monkeypatch.setattr(tools.httpx, 'AsyncClient', lambda **kwargs: client)
		monkeypatch.setattr(tools, 'dotenv_values', lambda path: {})
		monkeypatch.delenv('GOOGLE_BOOKS_API_KEY', raising=False)
		return client

	return install


@pytest.mark.parametrize(
	('search', 'terms', 'url', 'params', 'payload', 'expected'),
	[
		(
			tools.search_google_books_editions,
			{'title': 'Dune', 'author': 'Frank Herbert'},
			tools.GOOGLE_BOOKS_URL,
			{'q': 'intitle:Dune inauthor:Frank Herbert', 'maxResults': 3},
			{
				'items': [
					{
						'id': 'vol-1',
						'volumeInfo': {
							'title': 'Dune',
							'authors': ['Frank Herbert'],
							'publisher': 'Chilton',
							'publishedDate': '1965',
							'industryIdentifiers': [
								{'type': 'ISBN_10', 'identifier': '0441172717'}
							],
							'description': 'A novel.',
							'infoLink': 'https://books.example/dune',
						},
					}
				]
			},
			{
				'title': 'Dune',
				'authors': ['Frank Herbert'],
				'publisher': 'Chilton',
				'published_date': '1965',
				'publication_year': 1965,
				'isbns': ['0441172717'],
				'description': 'A novel.',
				'url': 'https://books.example/dune',
				'google_books_id': 'vol-1',
				'match_type': 'exact',
			},
		),
		(
			tools.search_crossref_publication_metadata,
			{'title': 'Dune', 'author': 'Frank Herbert'},
			tools.CROSSREF_URL,
			{
				'rows': 3,
				'select': 'DOI,title,author,publisher,issued,published-print,published-online,type,URL',
				'query.title': 'Dune',
				'query.author': 'Frank Herbert',
			},
			{
				'message': {
					'items': [
						{
							'title': ['Dune'],
							'author': [{'given': 'Frank', 'family': 'Herbert'}],
							'DOI': '10.1234/dune',
							'publisher': 'Chilton',
							'issued': {'date-parts': [[1965, 8]]},
							'type': 'book',
							'URL': 'https://doi.org/10.1234/dune',
						}
					]
				}
			},
			{
				'title': 'Dune',
				'authors': ['Frank Herbert'],
				'doi': '10.1234/dune',
				'publisher': 'Chilton',
				'publication_date': [1965, 8],
				'publication_year': 1965,
				'type': 'book',
				'url': 'https://doi.org/10.1234/dune',
				'match_type': 'exact',
			},
		),
		(
			tools.search_openalex_scholarly_works,
			{'title': 'Dune', 'author': 'Frank Herbert'},
			tools.OPENALEX_URL,
			{'search': 'Dune Frank Herbert', 'per-page': 3},
			{
				'results': [
					{
						'display_name': 'Dune',
						'authorships': [{'author': {'display_name': 'Frank Herbert'}}],
						'doi': 'https://doi.org/10.1234/dune',
						'publication_year': 1965,
						'primary_location': {'source': {'display_name': 'Publisher'}},
						'cited_by_count': 42,
						'type': 'book',
						'id': 'https://openalex.org/W123',
					}
				]
			},
			{
				'title': 'Dune',
				'authors': ['Frank Herbert'],
				'doi': 'https://doi.org/10.1234/dune',
				'publication_year': 1965,
				'source': 'Publisher',
				'cited_by_count': 42,
				'type': 'book',
				'url': 'https://openalex.org/W123',
				'match_type': 'exact',
			},
		),
		(
			tools.search_library_of_congress_digitized_books,
			{'title': 'Dune', 'author': 'Frank Herbert', 'subject': 'science fiction'},
			tools.LOC_BOOKS_URL,
			{
				'q': 'title:"Dune" AND contributor:"Frank Herbert" AND subject:"science fiction"',
				'fo': 'json',
				'c': 3,
			},
			{
				'results': [
					{
						'title': 'Dune',
						'contributor': ['Frank Herbert'],
						'subject': ['science fiction'],
						'date': '1965',
						'description': ['A novel.'],
						'format': ['book'],
						'url': 'https://loc.example/dune',
						'id': 'http://www.loc.gov/item/123/',
					}
				]
			},
			{
				'title': 'Dune',
				'authors': ['Frank Herbert'],
				'publisher': None,
				'publication_year': 1965,
				'date': '1965',
				'isbn': None,
				'identifiers': [],
				'subjects': ['science fiction'],
				'description': ['A novel.'],
				'format': ['book'],
				'url': 'https://loc.example/dune',
				'loc_id': 'http://www.loc.gov/item/123/',
				'match_type': 'exact',
			},
		),
	],
)
def test_search_tools_return_normalized_evidence(
	install_client,
	search,
	terms: dict[str, str],
	url: str,
	params: dict,
	payload: dict,
	expected: dict,
) -> None:
	client = install_client(payload)

	result = asyncio.run(search(**terms, limit=3))

	assert result['results'] == [expected]
	assert result['source_urls'] == [expected['url']]
	assert client.calls == [(url, params)]


def test_empty_search_is_not_reported_as_negative_evidence(install_client) -> None:
	client = install_client({})

	result = asyncio.run(tools.search_google_books_editions(title='Unknown title'))

	assert result['results'] == []
	assert 'No Google Books records matched this search.' in result['limitations']
	assert client.calls


@pytest.mark.parametrize(
	('title', 'limit'),
	[(' ', 5), ('x' * 301, 5), ('Dune', 0), ('Dune', 11)],
)
def test_invalid_inputs_do_not_call_api(install_client, title: str, limit: int) -> None:
	client = install_client({})

	result = asyncio.run(tools.search_google_books_editions(title=title, limit=limit))

	assert result['error']
	assert not client.calls


def test_api_errors_are_reported_without_leaking_details(install_client) -> None:
	client = install_client(httpx.ConnectError('private connection detail'))

	result = asyncio.run(tools.search_crossref_publication_metadata(title='Dune'))

	assert result['error'] == 'Crossref request failed (ConnectError).'
	assert 'private connection detail' not in str(result)
	assert client.calls


def test_invalid_json_is_reported(install_client) -> None:
	install_client(ValueError('bad json'))

	result = asyncio.run(tools.search_openalex_scholarly_works(title='Dune'))

	assert result['error'] == 'OpenAlex returned invalid JSON.'
