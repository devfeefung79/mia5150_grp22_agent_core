import logging
from functools import lru_cache
from ipaddress import ip_address
from urllib.parse import urlsplit

from langchain_core.tools import tool
from tavily import AsyncTavilyClient

from app.core.config import get_settings

logger = logging.getLogger(__name__)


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
	with include_domains, e.g. ["indigo.ca", "search.worldcat.org"].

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
