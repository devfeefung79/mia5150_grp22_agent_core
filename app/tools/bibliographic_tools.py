"""Search tools for public bibliographic sources."""

import asyncio
import logging
import os
from pathlib import Path

import httpx
from dotenv import dotenv_values

USER_AGENT = 'mia5150-grp22-agent (University of Ottawa course project)'
GOOGLE_BOOKS_URL = 'https://www.googleapis.com/books/v1/volumes'
CROSSREF_URL = 'https://api.crossref.org/works'
OPENALEX_URL = 'https://api.openalex.org/works'
LOC_BOOKS_URL = 'https://www.loc.gov/books/'
MAX_RESULTS = 10
logger = logging.getLogger(__name__)


async def _search_json(
	url: str,
	params: dict[str, str | int],
	source: str,
) -> tuple[dict, str | None]:
	try:
		async with httpx.AsyncClient(
			timeout=20,
			headers={'User-Agent': USER_AGENT},
		) as client:
			for attempt in range(3):
				response = await client.get(url, params=params)
				if response.status_code not in {429, 500, 502, 503, 504} or attempt == 2:
					break
				retry_after = response.headers.get('Retry-After')
				try:
					delay = min(float(retry_after), 2.0) if retry_after else 0.25 * (2**attempt)
				except ValueError:
					delay = 0.25 * (2**attempt)
				await asyncio.sleep(delay)
			response.raise_for_status()
			payload = response.json()
	except httpx.HTTPError as exc:
		logger.warning('%s request failed (%s)', source, type(exc).__name__)
		return {}, f'{source} request failed ({type(exc).__name__}).'
	except ValueError:
		logger.warning('%s returned invalid JSON', source)
		return {}, f'{source} returned invalid JSON.'

	if not isinstance(payload, dict):
		logger.warning('%s returned an unexpected response', source)
		return {}, f'{source} returned an unexpected response.'
	return payload, None


def _validate_terms(
	terms: dict[str, str | None],
	limit: int,
) -> tuple[dict[str, str], str | None]:
	normalized = {
		field: value.strip()
		for field, value in terms.items()
		if value is not None and value.strip()
	}
	if not normalized:
		fields = ', '.join(terms)
		return {}, f'Provide at least one of: {fields}.'
	if any(len(value) > 300 for value in normalized.values()):
		return {}, 'Search fields must be 1-300 characters.'
	if not 1 <= limit <= MAX_RESULTS:
		return {}, f'Limit must be between 1 and {MAX_RESULTS}.'
	return normalized, None


def _error_result(tool_name: str, query: str, error: str, source_url: str) -> dict:
	return {
		'tool_name': tool_name,
		'query': query,
		'results': [],
		'source_urls': [source_url],
		'error': error,
	}


def _loc_query(terms: dict[str, str]) -> str:
	fields = {
		'title': 'title',
		'author': 'contributor',
		'isbn': 'isbn',
		'subject': 'subject',
	}
	clauses = []
	for key, field in fields.items():
		value = terms.get(key)
		if value:
			escaped = value.replace('\\', '\\\\').replace('"', '\\"')
			clauses.append(f'{field}:"{escaped}"')
	return ' AND '.join(clauses)


async def search_google_books_editions(
	title: str | None = None,
	author: str | None = None,
	isbn: str | None = None,
	limit: int = 5,
) -> dict:
	"""Find matching book editions in Google Books by title, author, and/or ISBN.

	ISBN is the strongest match key when available. Returns edition-level publisher, date,
	ISBNs, description and Google Books record URL for catalogue cross-checking.
	"""
	terms, error = _validate_terms(
		{'title': title, 'author': author, 'isbn': isbn},
		limit,
	)
	if error:
		return {'query': '', 'results': [], 'error': error}
	api_query = ' '.join(
		f'{prefix}:{value}'
		for prefix, value in (
			('intitle', terms.get('title')),
			('inauthor', terms.get('author')),
			('isbn', terms.get('isbn')),
		)
		if value
	)
	query = ' | '.join(terms.values())
	api_key = os.getenv('GOOGLE_BOOKS_API_KEY') or dotenv_values(Path.cwd() / '.env').get(
		'GOOGLE_BOOKS_API_KEY'
	)
	params: dict[str, str | int] = {'q': api_query, 'maxResults': limit}
	if api_key:
		params['key'] = api_key
	payload, error = await _search_json(
		GOOGLE_BOOKS_URL,
		params,
		'Google Books',
	)
	if error:
		return _error_result('search_google_books_editions', query, error, GOOGLE_BOOKS_URL)

	items = payload.get('items') or []
	results = []
	for item in items:
		info = item.get('volumeInfo') or {}
		identifiers = [
			identifier.get('identifier')
			for identifier in info.get('industryIdentifiers') or []
			if identifier.get('identifier')
		]
		record = {
			'title': info.get('title'),
			'authors': info.get('authors') or [],
			'publisher': info.get('publisher'),
			'published_date': info.get('publishedDate'),
			'publication_year': _publication_year(info.get('publishedDate')),
			'isbns': identifiers,
			'description': info.get('description'),
			'url': info.get('infoLink') or item.get('selfLink'),
			'google_books_id': item.get('id'),
		}
		record['match_type'] = _match_type(terms, record)
		results.append(record)
	limitations = [
		'A Google Books record is bibliographic evidence, not proof of publishing legitimacy.'
	]
	if not results:
		limitations.append('No Google Books records matched this search.')
	return {
		'query': query,
		'results': results,
		'source_urls': [record['url'] for record in results if record.get('url')]
		or [GOOGLE_BOOKS_URL],
		'limitations': limitations,
	}


async def search_crossref_publication_metadata(
	title: str | None = None,
	author: str | None = None,
	limit: int = 5,
) -> dict:
	"""Check Crossref for formally registered publication metadata by title and/or author.

	Useful for verifying DOI registration, publisher metadata and publication dates. Returns
	title, authors, DOI, publisher, type, date and canonical record URL.
	"""
	terms, error = _validate_terms({'title': title, 'author': author}, limit)
	if error:
		return {'query': '', 'results': [], 'error': error}
	query = ' | '.join(terms.values())
	params: dict[str, str | int] = {
		'rows': limit,
		'select': 'DOI,title,author,publisher,issued,published-print,published-online,type,URL',
	}
	if terms.get('title'):
		params['query.title'] = terms['title']
	if terms.get('author'):
		params['query.author'] = terms['author']
	payload, error = await _search_json(
		CROSSREF_URL,
		params,
		'Crossref',
	)
	if error:
		return _error_result('search_crossref_publication_metadata', query, error, CROSSREF_URL)

	items = (payload.get('message') or {}).get('items') or []
	results = []
	for item in items:
		record = {
			'title': _first(item.get('title')),
			'authors': [
				' '.join(filter(None, [author.get('given'), author.get('family')]))
				for author in item.get('author', [])
			],
			'doi': item.get('DOI'),
			'publisher': item.get('publisher'),
			'publication_date': _crossref_date(item),
			'publication_year': _crossref_year(item),
			'type': item.get('type'),
			'url': item.get('URL'),
		}
		record['match_type'] = _match_type(terms, record)
		results.append(record)
	return {
		'query': query,
		'results': results,
		'source_urls': [record['url'] for record in results if record.get('url')] or [CROSSREF_URL],
		'limitations': ['Crossref registration is not proof of publishing legitimacy.'],
	}


async def search_openalex_scholarly_works(
	title: str | None = None,
	author: str | None = None,
	limit: int = 5,
) -> dict:
	"""Look up scholarly works in OpenAlex by title and/or author.

	Emphasizes academic recognition: returns DOI, publication year, source, citation count,
	work type, authors and OpenAlex record URL.
	"""
	terms, error = _validate_terms({'title': title, 'author': author}, limit)
	if error:
		return {'query': '', 'results': [], 'error': error}
	query = ' | '.join(terms.values())
	api_query = ' '.join(terms.values())
	payload, error = await _search_json(
		OPENALEX_URL,
		{'search': api_query, 'per-page': limit},
		'OpenAlex',
	)
	if error:
		return _error_result('search_openalex_scholarly_works', query, error, OPENALEX_URL)

	results = []
	for item in payload.get('results') or []:
		record = {
			'title': item.get('display_name'),
			'authors': [
				(authorship.get('author') or {}).get('display_name')
				for authorship in item.get('authorships', [])
				if (authorship.get('author') or {}).get('display_name')
			],
			'doi': item.get('doi'),
			'publication_year': item.get('publication_year'),
			'source': (
				((item.get('primary_location') or {}).get('source') or {}).get('display_name')
			),
			'cited_by_count': item.get('cited_by_count'),
			'type': item.get('type'),
			'url': item.get('id'),
		}
		record['match_type'] = _match_type(terms, record)
		results.append(record)
	return {
		'query': query,
		'results': results,
		'source_urls': [record['url'] for record in results if record.get('url')] or [OPENALEX_URL],
		'limitations': ['Citation counts are not a legitimacy signal.'],
	}


async def search_library_of_congress_digitized_books(
	title: str | None = None,
	author: str | None = None,
	isbn: str | None = None,
	subject: str | None = None,
	limit: int = 5,
) -> dict:
	"""Search Library of Congress digitized book items by title, contributor, ISBN or subject.

	Returns matching item metadata and links. The LOC JSON API does not expose the complete
	library catalogue; no result is not evidence that the book is absent from the catalogue.
	"""
	terms, error = _validate_terms(
		{'title': title, 'author': author, 'isbn': isbn, 'subject': subject},
		limit,
	)
	if error:
		return {'query': '', 'results': [], 'error': error}
	query = ' | '.join(terms.values())
	api_query = _loc_query(terms)
	payload, error = await _search_json(
		LOC_BOOKS_URL,
		{'q': api_query, 'fo': 'json', 'c': limit},
		'Library of Congress',
	)
	if error:
		return _error_result(
			'search_library_of_congress_digitized_books', query, error, LOC_BOOKS_URL
		)

	results = []
	for item in payload.get('results') or []:
		record = {
			'title': item.get('title'),
			'authors': item.get('contributor') or [],
			'publisher': item.get('publisher'),
			'publication_year': _publication_year(item.get('date')),
			'date': item.get('date'),
			'isbn': item.get('isbn'),
			'identifiers': item.get('identifier') or [],
			'subjects': item.get('subject') or [],
			'description': item.get('description') or [],
			'format': item.get('format') or [],
			'url': item.get('url'),
			'loc_id': item.get('id'),
		}
		record['match_type'] = _match_type(terms, record)
		results.append(record)
	return {
		'query': query,
		'results': results,
		'source_urls': [record['url'] for record in results if record.get('url')]
		or [LOC_BOOKS_URL],
		'limitations': [
			'The LOC JSON API covers digitized items, not the complete library catalogue.',
			'Search results can be approximate; absence is not evidence of no catalogue record.',
		],
	}


def _first(value: list | None) -> str | None:
	return value[0] if value else None


def _crossref_date(item: dict) -> list[int] | None:
	for key in ('published-print', 'published-online', 'issued'):
		date_parts = (item.get(key) or {}).get('date-parts') or []
		if date_parts:
			return date_parts[0]
	return None


def _crossref_year(item: dict) -> int | None:
	date = _crossref_date(item)
	return date[0] if date else None


def _publication_year(value: object) -> int | None:
	if isinstance(value, int):
		return value
	if isinstance(value, str):
		for token in value.split('-'):
			if len(token) == 4 and token.isdigit():
				return int(token)
	return None


def _match_type(terms: dict[str, str], record: dict) -> str:
	"""Label exact field matches without treating a loose search hit as exact."""
	compared = 0
	for field, expected in terms.items():
		if field == 'isbn':
			candidates = record.get('isbns') or record.get('identifiers') or [record.get('isbn')]
			values = [_normalize_isbn(value) for value in candidates if value]
			expected_value = _normalize_isbn(expected)
		elif field == 'author':
			candidates = record.get('authors') or record.get('contributors') or []
			values = [_normalize_text(value) for value in candidates if value]
			expected_value = _normalize_text(expected)
		elif field == 'subject':
			candidates = record.get('subjects') or []
			values = [_normalize_text(value) for value in candidates if value]
			expected_value = _normalize_text(expected)
		else:
			candidates = [record.get(field) or record.get('title')]
			values = [_normalize_text(value) for value in candidates if value]
			expected_value = _normalize_text(expected)
		if not values:
			continue
		compared += 1
		if not any(expected_value == value for value in values):
			return 'approximate'
	return 'exact' if compared == len(terms) else 'approximate'


def _normalize_text(value: object) -> str:
	return ' '.join(''.join(char.lower() if char.isalnum() else ' ' for char in str(value)).split())


def _normalize_isbn(value: object) -> str:
	return ''.join(char for char in str(value) if char.isalnum()).upper()
