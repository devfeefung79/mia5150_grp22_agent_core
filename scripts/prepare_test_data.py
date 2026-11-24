import json
from pathlib import Path

import requests

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
DATA_FILE_PATH = PROJECT_DIR / 'data' / 'test-cases' / 'openlibrary_json'
OUTPUT_FILE_PATH = PROJECT_DIR / 'data' / 'test-cases' / 'test_data.jsonl'


def load_json_file(file_path):
	with file_path.open(encoding='utf-8') as json_file:
		return json.load(json_file)


def lookup_isbn_for_work_id(work_id):
	"""Return the first ISBN-10 and ISBN-13 found for a work."""
	api_url = f'https://openlibrary.org/works/{work_id}/editions.json'
	response = requests.get(api_url, timeout=30)
	if response.status_code != 200:
		raise ValueError(f'Failed to fetch editions for work_id {work_id}: {response.status_code}')

	data = response.json()
	isbn_10 = None
	isbn_13 = None
	for edition in data.get('editions', []):
		if not isinstance(edition, dict):
			continue

		if isbn_10 is None:
			isbn_10 = first_value(edition.get('isbn_10'))
		if isbn_13 is None:
			isbn_13 = first_value(edition.get('isbn_13'))
		if isbn_10 is not None and isbn_13 is not None:
			break

	return isbn_10, isbn_13


def first_value(value):
	if isinstance(value, list):
		return value[0] if value else None
	return value


def compress_row(row):
	"""
	Select informative fields used for test data.

	Part 1: Main book identifiers
	- Year
	- Author name(s)
	- Book title
	- Open Library work ID
	- ISBN-10 and ISBN-13 (if available)

	Part 2: Additional information to evaluate legitimacy
	- Publication volume: Counts per year
	- Subject diversity: Sample 5 books by author, and deduce subject diversity based on titles
	- Publisher credibility: Distinct count of authors, and number of books per author, first publish year of publisher, peak publish year of publisher
	"""

	# get other_works_by_author_count
	other_works_by_author_dict = {}

	for author in row.get('other_works_by_author', []):
		if not isinstance(author, dict):
			continue
		author_id = author.get('author_id')
		name = author.get('name')
		work_count = len(author.get('works', []))
		if author_id or name:
			other_works_by_author_dict[author_id or name] = work_count

	# get 5 sample_other_works_by_author
	sample_other_works_by_author = []
	for author in row.get('other_works_by_author', []):
		if not isinstance(author, dict):
			continue
		works = author.get('works', [])
		sample_other_works_by_author.extend(works[:5])  # Limit to 5 works per author

	return {
		'work_id': row.get('work_id'),
		'title': row.get('title'),
		'authors': row.get('authors'),
		'other_works_by_author_count': other_works_by_author_dict,
		'sample_other_works_by_author': sample_other_works_by_author,
		'publication_years': row.get('publication_years'),
		'first_publication_year': row.get('first_publication_year'),
		'publisher': row.get('publisher_analysis').get('publisher'),
		'publisher_authors_count': len(row.get('publisher_analysis').get('authors', [])),
	}


def prepare_rows(input_directory):
	rows = []
	for file_path in sorted(input_directory.glob('*.json')):
		row = load_json_file(file_path)
		if not isinstance(row, dict):
			raise ValueError(f'Expected a JSON object in {file_path}')

		work_id = file_path.stem
		print(f'Processing work_id: {work_id}')
		compressed_row = compress_row(row)
		isbn_10, isbn_13 = lookup_isbn_for_work_id(work_id)
		compressed_row['isbn_10'] = isbn_10
		compressed_row['isbn_13'] = isbn_13
		rows.append({key: value for key, value in compressed_row.items() if key != 'source_dumps'})
	return rows


def write_jsonl(rows, output_file):
	output_file.parent.mkdir(parents=True, exist_ok=True)
	with output_file.open('w', encoding='utf-8', newline='\n') as jsonl_file:
		for row in rows:
			jsonl_file.write(json.dumps(row, ensure_ascii=False) + '\n')


def main():
	rows = prepare_rows(DATA_FILE_PATH)
	write_jsonl(rows, OUTPUT_FILE_PATH)
	print(f'Wrote {len(rows)} rows to {OUTPUT_FILE_PATH}')
	print(
		f'Finished processing files in {DATA_FILE_PATH}. Saving cleaned data to {OUTPUT_FILE_PATH}'
	)


if __name__ == '__main__':
	main()
