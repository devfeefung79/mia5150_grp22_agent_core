"""Convert a data/small_sets/<set>/ folder of Open Library JSON files into experiment input.

The small sets use the {work, authors, publishers, notes} report shape. Each file is passed
to the model unchanged; a top-level work_id is added because run_experiment.py and the API
response check key on it.
"""

import argparse
import json
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
SMALL_SETS_DIR = PROJECT_DIR / 'data' / 'small_sets'
SETS = ('dev_set', 'test_set')


def prepare_row(file_path: Path) -> dict:
	with file_path.open(encoding='utf-8') as json_file:
		data = json.load(json_file)
	if not isinstance(data, dict) or not isinstance(data.get('work'), dict):
		raise TypeError(f"Expected a JSON object with a 'work' object in {file_path}")
	work_id = data['work'].get('work_id')
	if not isinstance(work_id, str) or not work_id.strip():
		raise ValueError(f"Expected a non-empty 'work.work_id' in {file_path}")
	work_id = work_id.strip()
	if work_id != file_path.stem:
		raise ValueError(f'work.work_id {work_id!r} does not match file name {file_path.name}')
	return {'work_id': work_id, **data}


def prepare_rows(input_directory: Path) -> list[dict]:
	files = sorted(input_directory.glob('*.json'))
	if not files:
		raise ValueError(f'No JSON files found in {input_directory}')
	return [prepare_row(file_path) for file_path in files]


def write_jsonl(rows: list[dict], output_file: Path) -> None:
	output_file.parent.mkdir(parents=True, exist_ok=True)
	with output_file.open('w', encoding='utf-8', newline='\n') as jsonl_file:
		for row in rows:
			jsonl_file.write(json.dumps(row, ensure_ascii=False) + '\n')


def main() -> None:
	parser = argparse.ArgumentParser(description='Build experiment JSONL from a small set.')
	parser.add_argument('--set', choices=SETS, default='dev_set', dest='set_name')
	parser.add_argument('--output', type=Path, help='Default: data/small_sets/<set>.jsonl')
	args = parser.parse_args()

	input_directory = SMALL_SETS_DIR / args.set_name
	output_file = args.output or SMALL_SETS_DIR / f'{args.set_name}.jsonl'
	rows = prepare_rows(input_directory)
	write_jsonl(rows, output_file)
	print(f'Wrote {len(rows)} rows from {input_directory} to {output_file}')


if __name__ == '__main__':
	main()
