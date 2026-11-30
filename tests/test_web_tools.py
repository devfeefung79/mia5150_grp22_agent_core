"""Offline tests for the web tools: a fake replaces the Tavily client, so no API key is needed."""

import asyncio

import pytest

from app.tools import web
from app.tools.web import _safe_public_url, read_webpage, search_bookstores, search_web
from tests.fakes import make_settings

BLOCKED = 'Only public HTTP(S) URLs are allowed.'


class FakeTavily:
	"""Stands in for AsyncTavilyClient: records each call and returns (or raises) `response`."""

	def __init__(self) -> None:
		self.response: dict | Exception = {}
		self.calls: list[dict] = []

	async def _call(self, **kwargs) -> dict:
		self.calls.append(kwargs)
		if isinstance(self.response, Exception):
			raise self.response
		return self.response

	search = extract = _call


@pytest.fixture
def tavily(monkeypatch: pytest.MonkeyPatch) -> FakeTavily:
	fake = FakeTavily()
	monkeypatch.setattr(web, '_client', lambda: fake)
	return fake


def run(tool, **args) -> dict:
	return asyncio.run(tool.ainvoke(args))


@pytest.mark.parametrize(
	('url', 'allowed'),
	[
		('https://example.com/page', True),
		('https://8.8.8.8/', True),
		('ftp://example.com/file', False),
		('file:///etc/passwd', False),
		('http://localhost:8000/admin', False),
		('http://printer.local', False),
		('http://10.0.0.5', False),
		('http://169.254.169.254/latest/meta-data', False),
		('http://[::1]/', False),
		('https://user:pass@example.com', False),
		('http://[invalid', False),
	],
)
def test_only_public_http_urls_are_safe(url: str, allowed: bool) -> None:
	assert _safe_public_url(url) is allowed


def test_search_trims_results_and_sends_fixed_params(tavily: FakeTavily) -> None:
	tavily.response = {
		'results': [
			{
				'title': 'Dune',
				'url': 'https://example.com/dune',
				'content': 'x' * 2000,
				'score': 0.9,
			},
			{'title': 'No url, so dropped', 'content': 'a'},
		]
	}
	out = run(search_web, query='  Dune  ', include_domains=['indigo.ca'])

	assert out == {
		'query': 'Dune',
		'results': [
			{
				'title': 'Dune',
				'url': 'https://example.com/dune',
				'snippet': 'x' * 1600,
				'score': 0.9,
			}
		],
	}
	assert tavily.calls == [
		{
			'query': 'Dune',
			'max_results': 5,
			'search_depth': 'basic',
			'include_answer': False,
			'include_raw_content': False,
			'include_domains': ['indigo.ca'],
		}
	]


def test_bookstore_search_matches_title_without_subtitle(tavily: FakeTavily) -> None:
	tavily.response = {
		'results': [
			{
				'title': 'Dune (Deluxe Edition) by Frank Herbert | Indigo',
				'url': 'https://indigo.ca/dune',
				'content': 'a',
			},
			{'title': 'Children of Dune', 'url': 'https://waterstones.com/x', 'content': 'b'},
		]
	}
	out = run(search_bookstores, title='Dune: A Novel', author='Frank Herbert')

	assert out == {
		'query': '"Dune: A Novel" Frank Herbert',
		'found': True,
		'found_in_print': False,
		'matches': [
			{
				'title': 'Dune (Deluxe Edition) by Frank Herbert | Indigo',
				'url': 'https://indigo.ca/dune',
				'format': 'unknown',
				'snippet': 'a',
			}
		],
		'other_results': 1,
	}
	assert tavily.calls[0]['include_domains'] == ['indigo.ca', 'waterstones.com']
	assert tavily.calls[0]['search_depth'] == 'advanced'


def test_bookstore_search_without_matching_title_is_not_found(tavily: FakeTavily) -> None:
	tavily.response = {
		'results': [
			{'title': 'Aquarium Plants', 'url': 'https://indigo.ca/a'},
			{'title': 'Gene Editing in Plants by Ashwani Kumar', 'url': 'https://indigo.ca/b'},
		]
	}
	out = run(search_bookstores, title='Gene Editing in Plants', author='Yuan-Yeu Yau')

	assert (out['found'], out['matches'], out['other_results']) == (False, [], 2)


@pytest.mark.parametrize(
	('listing', 'listing_format', 'in_print'),
	[
		('Dune by Frank Herbert, (Kobo eBook) | Indigo', 'ebook', False),
		('Dune by Frank Herbert, Paperback | Indigo', 'print', True),
	],
)
def test_bookstore_search_reports_listing_format(
	tavily: FakeTavily, listing: str, listing_format: str, in_print: bool
) -> None:
	tavily.response = {'results': [{'title': listing, 'url': 'https://indigo.ca/dune'}]}
	out = run(search_bookstores, title='Dune')

	assert (out['found'], out['found_in_print'], out['matches'][0]['format']) == (
		True,
		in_print,
		listing_format,
	)


@pytest.mark.parametrize('query', ['   ', 'x' * 351])
def test_search_rejects_bad_query_without_calling_tavily(tavily: FakeTavily, query: str) -> None:
	assert run(search_web, query=query)['error'] == 'Query must be 1-350 characters.'
	assert tavily.calls == []


def test_read_returns_truncated_content(tavily: FakeTavily) -> None:
	tavily.response = {'results': [{'url': 'https://example.com/b', 'raw_content': 'y' * 12_001}]}
	out = run(read_webpage, url='https://example.com/a')

	assert out == {
		'url': 'https://example.com/b',
		'ok': True,
		'content': 'y' * 12_000,
		'truncated': True,
	}
	assert tavily.calls == [{'urls': 'https://example.com/a', 'extract_depth': 'basic'}]


def test_read_reports_when_nothing_was_extracted(tavily: FakeTavily) -> None:
	failed = [{'url': 'https://example.com/a', 'error': 'blocked'}]
	tavily.response = {'results': [], 'failed_results': failed}
	out = run(read_webpage, url='https://example.com/a')

	assert (out['ok'], out['error'], out['failed_results']) == (
		False,
		'No content extracted.',
		failed,
	)


def test_read_blocks_unsafe_urls_without_calling_tavily(tavily: FakeTavily) -> None:
	url = 'http://169.254.169.254/'
	assert run(read_webpage, url=url) == {'url': url, 'ok': False, 'error': BLOCKED}
	assert tavily.calls == []


def test_client_errors_are_reported_without_their_message(tavily: FakeTavily) -> None:
	tavily.response = ValueError('secret-token-123')
	search = run(search_web, query='dune')
	read = run(read_webpage, url='https://example.com/a')

	assert search['error'] == 'Search failed (ValueError).'
	assert read['error'] == 'Extraction failed (ValueError).'
	assert 'secret-token-123' not in str(search) + str(read)


def test_missing_api_key_is_reported_as_a_search_failure(monkeypatch: pytest.MonkeyPatch) -> None:
	web._client.cache_clear()
	monkeypatch.setattr(web, 'get_settings', lambda: make_settings(TAVILY_API_KEY=None))
	assert run(search_web, query='dune')['error'] == 'Search failed (RuntimeError).'
