"""ISBN validation and Open Library Edition lookup."""

import asyncio
import re
from collections.abc import Iterable

from app.tools.bibliographic_tools import (
	_normalize_text,
	_search_json,
	search_google_books_editions,
	search_library_of_congress_digitized_books,
)

OPEN_LIBRARY_URL = 'https://openlibrary.org'
ISBN_SEPARATOR_RE = re.compile(r'[\s-]')


def _normalize_isbn(value: str) -> str:
	return ISBN_SEPARATOR_RE.sub('', value).upper()


def _isbn13_check_digit(first_twelve: str) -> str:
	total = sum(
		int(digit) * (1 if index % 2 == 0 else 3) for index, digit in enumerate(first_twelve)
	)
	return str((-total) % 10)


def _valid_isbn(value: str) -> bool:
	if len(value) == 10 and re.fullmatch(r'\d{9}[\dX]', value):
		return (
			sum(
				(10 if digit == 'X' else int(digit)) * (10 - index)
				for index, digit in enumerate(value)
			)
			% 11
			== 0
		)
	if len(value) == 13 and value.isdigit() and value.startswith(('978', '979')):
		return _isbn13_check_digit(value[:12]) == value[-1]
	return False


def _canonical_isbn13(value: str) -> str:
	if len(value) == 13:
		return value
	prefix = f'978{value[:9]}'
	return prefix + _isbn13_check_digit(prefix)


def _isbn_values(record: dict) -> set[str]:
	values = record.get('isbns') or record.get('identifiers') or [record.get('isbn')]
	if not isinstance(values, list):
		values = [values]
	return {
		_normalize_isbn(str(item.get('identifier') if isinstance(item, dict) else item))
		for item in values
		if item
	}


def _metadata_comparison(left: dict, right: dict) -> list[dict]:
	fields = ('title', 'authors', 'publisher', 'publication_year')
	comparisons = []
	for field in fields:
		left_value = left.get(field)
		right_value = right.get(field)
		if not left_value or not right_value:
			continue
		left_values = left_value if isinstance(left_value, list) else [left_value]
		right_values = right_value if isinstance(right_value, list) else [right_value]
		normalize = str if field == 'publication_year' else _normalize_text
		matches = {normalize(value).casefold() for value in left_values if value is not None} & {
			normalize(value).casefold() for value in right_values if value is not None
		}
		comparisons.append(
			{
				'field': field,
				'google_books_value': left_value,
				'loc_value': right_value,
				'match': bool(matches),
				'status': 'match' if matches else 'conflict',
			}
		)
	return comparisons


async def _discover_editions(work_id: str, edition_limit: int) -> tuple[list[dict], str | None]:
	url = f'{OPEN_LIBRARY_URL}/works/{work_id}/editions.json'
	editions = []
	offset = 0
	while len(editions) < edition_limit:
		page_size = min(100, edition_limit - len(editions))
		payload, error = await _search_json(
			url,
			{'limit': page_size, 'offset': offset},
			'Open Library editions',
		)
		if error:
			return editions, error
		page = payload.get('entries') or []
		editions.extend(page)
		if len(page) < page_size:
			break
		offset += len(page)
	return editions, None


def _edition_isbns(editions: Iterable[dict]) -> list[str]:
	values = []
	for edition in editions:
		for isbn in (edition.get('isbn_10') or []) + (edition.get('isbn_13') or []):
			normalized = _normalize_isbn(str(isbn))
			if _valid_isbn(normalized) and normalized not in values:
				values.append(normalized)
	return values


def _unique_isbn13(values: list[str]) -> list[str]:
	normalized = []
	for value in values:
		value13 = _canonical_isbn13(value)
		if value13 not in normalized:
			normalized.append(value13)
	return normalized


async def inspect_open_library_work_editions_and_check_isbn(
	work_id: str | None = None,
	isbn: str | None = None,
	edition_limit: int = 200,
	max_isbn_checks: int = 3,
) -> dict:
	"""Discover a Work's Editions or validate/check an ISBN against Google Books and LOC.

	An ISBN identifies an Edition, not an Open Library Work. Either input is optional, but at
	least one of work_id or isbn must be provided.
	"""
	work_id = work_id.strip().upper() if work_id else None
	isbn = _normalize_isbn(isbn) if isbn else None
	query = work_id or isbn or ''
	if not work_id and not isbn:
		return {'error': 'Provide an Open Library Work ID, an ISBN, or both.', 'results': []}
	if work_id and not re.fullmatch(r'OL\d+W', work_id):
		return {'error': 'work_id must look like OL123W.', 'results': []}
	if not 1 <= edition_limit <= 500 or not 1 <= max_isbn_checks <= 5:
		return {
			'error': 'edition_limit must be 1-500 and max_isbn_checks must be 1-5.',
			'results': [],
		}
	if isbn and not _valid_isbn(isbn):
		return {
			'query': query,
			'results': [
				{
					'work_id': work_id,
					'valid_input_isbn': isbn,
					'discovered_isbns': [],
					'editions_fetched': 0,
					'editions_truncated': False,
					'editions': [],
					'isbn_checks': [],
				}
			],
			'source_urls': [],
			'limitations': ['Invalid ISBN rejected before external search.'],
		}

	editions = []
	if work_id:
		editions, error = await _discover_editions(work_id, edition_limit)
		if error:
			return {
				'query': query,
				'results': [],
				'source_urls': [f'{OPEN_LIBRARY_URL}/works/{work_id}/editions.json'],
				'error': error,
			}
	edition_isbns = _edition_isbns(editions)
	check_isbns = _unique_isbn13([isbn] if isbn else edition_isbns)[:max_isbn_checks]

	async def check(value: str) -> dict:
		google, loc = await asyncio.gather(
			search_google_books_editions(isbn=value),
			search_library_of_congress_digitized_books(isbn=value),
		)
		checks = []
		for name, output in (
			('Google Books', google),
			('Library of Congress digitized items', loc),
		):
			for record in output.get('results', []):
				matches_isbn = value in _isbn_values(record)
				checks.append(
					{
						'source': name,
						'record': record,
						'isbn_match': matches_isbn,
						'matching_confidence': 0.99 if matches_isbn else 0.4,
					}
				)
		comparisons = _metadata_comparison(
			(google.get('results') or [{}])[0],
			(loc.get('results') or [{}])[0],
		)
		return {
			'isbn': value,
			'valid': True,
			'source_checks': checks,
			'metadata_comparisons': comparisons,
			'source_urls': google.get('source_urls', []) + loc.get('source_urls', []),
			'source_status': {
				'google_books': google.get('error', 'success'),
				'library_of_congress': loc.get('error', 'success'),
			},
		}

	checks = await asyncio.gather(*(check(value) for value in check_isbns))
	source_urls = list(dict.fromkeys(url for result in checks for url in result['source_urls']))
	if work_id:
		source_urls.insert(0, f'{OPEN_LIBRARY_URL}/works/{work_id}/editions.json')
	edition_results = [
		{
			'edition_id': edition.get('key'),
			'title': edition.get('title'),
			'isbn_10': edition.get('isbn_10') or [],
			'isbn_13': edition.get('isbn_13') or [],
			'publishers': edition.get('publishers') or [],
			'publish_date': edition.get('publish_date'),
			'source_url': f'{OPEN_LIBRARY_URL}{edition["key"]}' if edition.get('key') else None,
		}
		for edition in editions
	]
	return {
		'query': query,
		'results': [
			{
				'work_id': work_id,
				'valid_input_isbn': isbn,
				'discovered_isbns': edition_isbns,
				'editions_fetched': len(editions),
				'editions_truncated': len(editions) >= edition_limit,
				'editions': edition_results,
				'isbn_checks': checks,
			}
		],
		'source_urls': source_urls,
		'limitations': [
			'ISBNs describe Editions, not Works.',
			'LOC API coverage is digitized items only; it is not the complete LOC catalogue.',
			'A missing source record is not evidence that the book or publisher is illegitimate.',
		],
	}
