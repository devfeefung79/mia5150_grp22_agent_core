import json
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
DATA_FILE_PATH = PROJECT_DIR / 'data' / 'test-cases' / 'openlibrary_json'
OUTPUT_FILE_PATH = PROJECT_DIR / 'data' / 'test-cases' / 'test_data.jsonl'


def load_json_file(file_path):
	with file_path.open(encoding='utf-8') as json_file:
		return json.load(json_file)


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

	Part 2: Additional information to evaluate legitimacy
	- Publication volume: Counts per year
	- Subject diversity: Sample 5 books by author
	- Publisher credibility: Distinct count of authors, and number of books per author (top 15)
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

	# publisher_analysis is a list (one entry per publisher) in data produced by
	# openlibrary_local.py. Accept the older object shape too, since existing
	# hand-authored fixtures may still use it.
	publisher_analysis = row.get('publisher_analysis') or []
	if isinstance(publisher_analysis, dict):
		publisher_analysis = [publisher_analysis]
	if not isinstance(publisher_analysis, list):
		publisher_analysis = []
	first_publisher = next((item for item in publisher_analysis if isinstance(item, dict)), {})
	publisher_authors = first_publisher.get('authors') or []
	if not isinstance(publisher_authors, list):
		publisher_authors = []

	# Keep the existing singular output columns, using the first publisher's
	# analysis, which is ordered by publisher name in the source data.
	most_active_authors = publisher_authors[:15]

	return {
		'work_id': row.get('work_id'),
		'title': row.get('title'),
		'authors': row.get('authors'),
		'genre_or_subjects': row.get('genre_or_subjects'),
		'other_works_by_author_count': other_works_by_author_dict,
		'sample_other_works_by_author': sample_other_works_by_author,
		'publication_years': row.get('publication_years'),
		'first_publication_year': row.get('first_publication_year'),
		'publisher': first_publisher.get('publisher'),
		'publisher_authors_count': len(publisher_authors),
		'publisher_publisher_first_publish_year': most_active_authors,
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
