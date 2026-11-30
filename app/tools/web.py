import logging
import re
from functools import lru_cache
from ipaddress import ip_address
from urllib.parse import urlsplit

from langchain_core.tools import tool
from tavily import AsyncTavilyClient

from app.core.config import get_settings

logger = logging.getLogger(__name__)

BOOKSTORE_DOMAINS = ['indigo.ca', 'waterstones.com']


@lru_cache
def _client() -> AsyncTavilyClient:
	key = get_settings().tavily_api_key
	if key is None or not key.get_secret_value():
		raise RuntimeError('TAVILY_API_KEY is not set')
	return AsyncTavilyClient(key.get_secret_value())


def _safe_public_url(url: str) -> bool:
	"""Return True only for http(s) URLs that don't obviously point to a private host."""
	try:
		parsed = urlsplit(url)
		host = (parsed.hostname or '').lower().rstrip('.')
		if parsed.scheme not in {'http', 'https'} or not host:
			return False
		if parsed.username or parsed.password:
			return False
		if host in {'localhost'} or host.endswith(('.localhost', '.local', '.internal')):
			return False
		try:
			ip = ip_address(host)
		except ValueError:
			return True
		return ip.is_global
	except ValueError:
		return False


@tool
async def search_web(
	query: str,
	include_domains: list[str] | None = None,
) -> dict:
	"""Search the public web for evidence about books, authors, or publishers.

	Use a targeted query (names, titles, or ISBNs) and, where possible, narrow it
	with include_domains, e.g. ["springer.com"] to search a publisher's own site.

	Returns {"query", "results", "error"?}: up to 5 results, each with title, url,
	snippet (max 1600 chars), and score. Score reflects relevance to the query,
	not	source credibility.
	"""
	query = query.strip()
	if not query or len(query) > 350:
		return {
			'query': query,
			'results': [],
			'error': 'Query must be 1-350 characters.',
		}

	try:
		search_params = {
			'query': query,
			'max_results': 5,
			'search_depth': 'basic',
			'include_answer': False,
			'include_raw_content': False,
		}

		if include_domains:
			search_params['include_domains'] = include_domains

		response = await _client().search(**search_params)

	except Exception as exc:
		logger.exception('Tavily search failed for query: %s', query)

		return {
			'query': query,
			'results': [],
			'error': f'Search failed ({type(exc).__name__}).',
		}

	results = [
		{
			'title': item.get('title', ''),
			'url': item.get('url', ''),
			'snippet': (item.get('content') or '')[:1600],
			'score': item.get('score'),
		}
		for item in response.get('results', [])
		if item.get('url')
	]

	return {
		'query': query,
		'results': results,
	}


def _normalize(text: str) -> str:
	return ' '.join(re.sub(r'[^\w\s]', ' ', text.lower()).split())


LISTING_FORMATS = (
	('audiobook', ('audiobook', 'audio book', 'audio cd')),
	('ebook', ('ebook', 'e book', 'kobo', 'kindle', 'epub')),
	('print', ('paperback', 'hardcover', 'hardback', 'board book', 'mass market')),
)


def _listing_format(item: dict) -> str:
	for text in (f'{item.get("title", "")} {item.get("url", "")}', item.get('content') or ''):
		normalized = f' {_normalize(text)} '
		for name, words in LISTING_FORMATS:
			if any(f' {word} ' in normalized for word in words):
				return name
	return 'unknown'


@tool
async def search_bookstores(title: str, author: str | None = None) -> dict:
	"""Check whether this specific book is listed by established bookstores (Indigo,
	Waterstones), as evidence for independent book recognition.

	Returns {"query", "found", "found_in_print", "matches", "other_results", "error"?}.
	found is true when a result title starts with the book's title (subtitle ignored) and,
	if an author is given, the listing names the author's surname;
	matches lists those results (title, url, format, snippet) and other_results counts the
	results that did not match. format is print, ebook, audiobook or unknown, read from the
	listing. found_in_print is true only when a matching listing is a print edition: ebook
	and audiobook listings show digital distribution, not physical stock. A miss means the
	search index returned no matching listing, which is not proof that no store stocks it.
	"""
	title = title.strip()
	query = f'"{title}" {(author or "").strip()}'.strip()
	if not title or len(query) > 350:
		return {
			'query': query,
			'found': False,
			'found_in_print': False,
			'matches': [],
			'other_results': 0,
			'error': 'Title and author must be 1-350 characters.',
		}

	try:
		response = await _client().search(
			query=query,
			max_results=5,
			search_depth='advanced',
			include_answer=False,
			include_raw_content=False,
			include_domains=BOOKSTORE_DOMAINS,
		)
	except Exception as exc:
		logger.exception('Tavily bookstore search failed for query: %s', query)
		return {
			'query': query,
			'found': False,
			'found_in_print': False,
			'matches': [],
			'other_results': 0,
			'error': f'Search failed ({type(exc).__name__}).',
		}

	wanted = _normalize(title.split(':', 1)[0])
	surname = _normalize(author or '').rsplit(' ', 1)[-1]

	def is_match(item: dict) -> bool:
		listing = f'{item.get("title", "")} {item.get("content") or ""}'
		return (
			bool(wanted)
			and f'{_normalize(item.get("title", ""))} '.startswith(f'{wanted} ')
			and (not surname or f' {surname} ' in f' {_normalize(listing)} ')
		)

	results = [item for item in response.get('results', []) if item.get('url')]
	matches = [
		{
			'title': item.get('title', ''),
			'url': item['url'],
			'format': _listing_format(item),
			'snippet': (item.get('content') or '')[:500],
		}
		for item in results
		if is_match(item)
	]
	return {
		'query': query,
		'found': bool(matches),
		'found_in_print': any(match['format'] == 'print' for match in matches),
		'matches': matches,
		'other_results': len(results) - len(matches),
	}


@tool
async def read_webpage(url: str) -> dict:
	"""Read a single public webpage returned by web search."""
	if not _safe_public_url(url):
		return {
			'url': url,
			'ok': False,
			'error': 'Only public HTTP(S) URLs are allowed.',
		}

	try:
		response = await _client().extract(
			urls=url,
			extract_depth='basic',
		)

	except Exception as exc:
		logger.exception('Tavily extraction failed for URL: %s', url)

		return {
			'url': url,
			'ok': False,
			'error': f'Extraction failed ({type(exc).__name__}).',
		}

	found = response.get('results') or []

	if not found:
		errors = response.get('failed_results') or []
		return {
			'url': url,
			'ok': False,
			'error': 'No content extracted.',
			'failed_results': errors,
		}

	item = found[0]
	raw = item.get('raw_content') or ''
	max_chars = 12_000

	return {
		'url': item.get('url', url),
		'ok': True,
		'content': raw[:max_chars],
		'truncated': len(raw) > max_chars,
	}
