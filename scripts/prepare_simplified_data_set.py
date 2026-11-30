import argparse
import json
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
FULL_DATA_SETS_DIR = PROJECT_DIR / 'data' / 'full_data_sets'
SIMPLIFIED_DATA_SETS_DIR = PROJECT_DIR / 'data' / 'simplified_data_sets'
SETS = ('dev_set', 'test_set', 'all')


def load_json_file(file_path):
	with file_path.open(encoding='utf-8') as json_file:
		return json.load(json_file)


def compress_row(row):
	work = row.get('work')
	if not isinstance(work, dict):
		raise TypeError("Expected a 'work' object")

	authors = row.get('authors') or []
	if not isinstance(authors, list):
		raise TypeError("Expected 'authors' to be a list")
	author_summaries = []
	other_works_by_author_count = {}
	sample_other_works_by_author = []
	for author in authors:
		if not isinstance(author, dict):
			raise TypeError('Expected each author to be an object')
		author_id = author.get('author_id')
		name = author.get('name')
		author_summaries.append({'author_id': author_id, 'name': name})

		if author_id or name:
			output = author.get('output') or {}
			if not isinstance(output, dict):
				raise ValueError("Expected an author's 'output' to be an object")
			if 'total_works' in output:
				other_works_by_author_count[author_id or name] = output['total_works']

		titles = author.get('sample_titles') or []
		if not isinstance(titles, list):
			raise TypeError("Expected an author's 'sample_titles' to be a list")
		sample_other_works_by_author.extend(
			{'author_id': author_id, 'author': name, 'title': title} for title in titles[:5]
		)

	publishers = row.get('publishers') or []
	if not isinstance(publishers, list):
		raise TypeError("Expected 'publishers' to be a list")
	publisher = publishers[0] if publishers else {}
	if not isinstance(publisher, dict):
		raise TypeError('Expected each publisher to be an object')
	top_authors = publisher.get('top_authors') or []
	if not isinstance(top_authors, list):
		raise TypeError("Expected a publisher's 'top_authors' to be a list")
	publisher_top_authors = []
	for author in top_authors[:15]:
		if not isinstance(author, list) or len(author) != 2:
			raise TypeError('Expected publisher top authors as [name, book_count] pairs')
		publisher_top_authors.append({'author': author[0], 'number_of_books': author[1]})

	work_id = work.get('work_id')
	if not isinstance(work_id, str) or not work_id.strip():
		raise ValueError("Expected a non-empty 'work.work_id'")
	return {
		'work_id': work_id.strip(),
		'title': work.get('title'),
		'authors': author_summaries,
		'genre_or_subjects': work.get('subjects'),
		'other_works_by_author_count': other_works_by_author_count,
		'sample_other_works_by_author': sample_other_works_by_author,
		'publication_years': work.get('edition_years'),
		'first_publication_year': work.get('first_publish_year'),
		'publisher': publisher.get('name'),
		'publisher_authors_count': publisher.get('distinct_authors', 0),
		'publisher_top_authors': publisher_top_authors,
	}


def prepare_row(file_path: Path) -> dict:
	row = load_json_file(file_path)
	if not isinstance(row, dict):
		raise TypeError(f'Expected a JSON object in {file_path}')

	compressed_row = compress_row(row)
	if compressed_row['work_id'] != file_path.stem:
		raise ValueError(
			f'work_id {compressed_row["work_id"]!r} does not match file name {file_path.name}'
		)
	return compressed_row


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
	input_directory = FULL_DATA_SETS_DIR / set_name
	output_file = output_file or SIMPLIFIED_DATA_SETS_DIR / f'{set_name}.jsonl'
	rows = prepare_rows(input_directory)
	write_jsonl(rows, output_file)
	print(f'Wrote {len(rows)} rows to {output_file}')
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
