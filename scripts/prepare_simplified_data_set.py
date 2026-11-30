import argparse
import json
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
SIMPLIFIED_DATA_SETS_DIR = PROJECT_DIR / 'data' / 'simplified_data_sets'
SETS = ('dev_set', 'test_set', 'all')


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


def prepare_row(file_path: Path) -> dict:
	row = load_json_file(file_path)
	if not isinstance(row, dict):
		raise ValueError(f'Expected a JSON object in {file_path}')

	work_id = file_path.stem
	print(f'Processing work_id: {work_id}')

	# Preserve the newer agent-input shape used by dev_set and test_set.
	if isinstance(row.get('work'), dict):
		nested_work_id = row['work'].get('work_id')
		if not isinstance(nested_work_id, str) or not nested_work_id.strip():
			raise ValueError(f"Expected a non-empty 'work.work_id' in {file_path}")
		nested_work_id = nested_work_id.strip()
		if nested_work_id != work_id:
			raise ValueError(
				f"work.work_id {nested_work_id!r} does not match file name {file_path.name}"
			)
		return {'work_id': work_id, **row}

	compressed_row = compress_row(row)
	row_work_id = compressed_row.get('work_id')
	if isinstance(row_work_id, str) and row_work_id.strip():
		row_work_id = row_work_id.strip()
		if row_work_id != work_id:
			raise ValueError(
				f"work_id {row_work_id!r} does not match file name {file_path.name}"
			)
	else:
		compressed_row['work_id'] = work_id
	return {key: value for key, value in compressed_row.items() if key != 'source_dumps'}


def prepare_rows(input_directory: Path) -> list[dict]:
	rows = []
	for file_path in sorted(input_directory.glob('*.json')):
		rows.append(prepare_row(file_path))
	if not rows:
		raise ValueError(f'No JSON files found in {input_directory}')
	return rows


def write_jsonl(rows: list[dict], output_file: Path) -> None:
	output_file.parent.mkdir(parents=True, exist_ok=True)
	with output_file.open('w', encoding='utf-8', newline='\n') as jsonl_file:
		for row in rows:
			jsonl_file.write(json.dumps(row, ensure_ascii=False) + '\n')


def prepare_set(set_name: str, output_file: Path | None = None) -> tuple[Path, int]:
	input_directory = SIMPLIFIED_DATA_SETS_DIR / set_name
	output_file = output_file or SIMPLIFIED_DATA_SETS_DIR / f'{set_name}.jsonl'
	rows = prepare_rows(input_directory)
	write_jsonl(rows, output_file)
	print(f'Wrote {len(rows)} rows to {output_file}')
	print(
		f'Finished processing files in {input_directory}. Saving cleaned data to {output_file}'
	)
	return output_file, len(rows)


def main():
	parser = argparse.ArgumentParser(
		description='Prepare simplified dev and/or test sets as JSONL.'
	)
	parser.add_argument('--set', choices=SETS, default='all', dest='set_name')
	parser.add_argument(
		'--output',
		type=Path,
		help='Default: data/simplified_data_sets/<set_name>.jsonl',
	)
	args = parser.parse_args()

	if args.output and args.set_name == 'all':
		parser.error('--output can only be used with --set dev_set or --set test_set')

	set_names = ('dev_set', 'test_set') if args.set_name == 'all' else (args.set_name,)
	for set_name in set_names:
		prepare_set(set_name, args.output)


if __name__ == '__main__':
	main()
