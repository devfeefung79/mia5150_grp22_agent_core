"""Filter invalid experiment records and merge their retry results."""

import argparse
import json
from pathlib import Path
from typing import Any

CLASS_LABELS = (0, 1, 2)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
	rows = []
	with path.open(encoding='utf-8') as file:
		for line_number, line in enumerate(file, start=1):
			if not line.strip():
				continue
			try:
				row: Any = json.loads(line)
			except json.JSONDecodeError as error:
				raise ValueError(f'Invalid JSON in {path} on line {line_number}') from error
			if not isinstance(row, dict):
				raise ValueError(f'Expected an object in {path} on line {line_number}')
			rows.append(row)
	return rows


def result_identity(row: dict[str, Any], path: Path) -> tuple[str, int]:
	work_id = row.get('work_id')
	if not isinstance(work_id, str) or not work_id.strip():
		raise ValueError(f'Expected a non-empty work_id in {path}')
	iteration = row.get('iteration', 1)
	if isinstance(iteration, bool) or not isinstance(iteration, int) or iteration < 1:
		raise ValueError(f'Expected a positive iteration for {work_id} in {path}')
	return work_id, iteration


def is_valid_result(row: dict[str, Any]) -> bool:
	response = row.get('response')
	result = response.get('result') if isinstance(response, dict) else None
	label = result.get('label') if isinstance(result, dict) else None
	return (
		row.get('valid') is True
		and isinstance(row.get('label'), int)
		and not isinstance(row.get('label'), bool)
		and row['label'] in CLASS_LABELS
		and isinstance(label, int)
		and not isinstance(label, bool)
		and label in CLASS_LABELS
		and row['label'] == label
	)


def clean_results(
	input_path: Path,
	retry_paths: list[Path],
	output_path: Path,
) -> dict[str, int]:
	source_paths = [input_path, *retry_paths]
	resolved_sources = {path.resolve() for path in source_paths}
	if output_path.resolve() in resolved_sources:
		raise ValueError('Output path must differ from the input and retry files')

	ordered_keys: list[tuple[str, int]] = []
	seen_keys: set[tuple[str, int]] = set()
	selected: dict[tuple[str, int], dict[str, Any]] = {}
	input_count = 0
	retry_count = 0
	invalid_count = 0
	replaced_count = 0

	for source_index, path in enumerate(source_paths):
		rows = read_jsonl(path)
		source_keys: set[tuple[str, int]] = set()
		is_retry = source_index > 0
		for row in rows:
			key = result_identity(row, path)
			if key in source_keys:
				raise ValueError(f'Duplicate work_id/iteration {key} in {path}')
			source_keys.add(key)
			already_seen = key in seen_keys
			if not already_seen:
				ordered_keys.append(key)
				seen_keys.add(key)
			if is_retry:
				retry_count += 1
			else:
				input_count += 1

			if not is_valid_result(row):
				invalid_count += 1
				if not is_retry:
					selected.pop(key, None)
				continue
			if is_retry and already_seen:
				replaced_count += 1
			selected[key] = row

	output_path.parent.mkdir(parents=True, exist_ok=True)
	with output_path.open('w', encoding='utf-8', newline='\n') as file:
		for key in ordered_keys:
			row = selected.get(key)
			if row is not None:
				file.write(json.dumps(row, ensure_ascii=False) + '\n')

	return {
		'input_rows': input_count,
		'retry_rows': retry_count,
		'invalid_rows': invalid_count,
		'replaced_rows': replaced_count,
		'output_rows': len(selected),
	}


def main() -> None:
	parser = argparse.ArgumentParser(
		description='Filter invalid results and merge one or more retry JSONL files.'
	)
	parser.add_argument('--input', required=True, type=Path, help='Original results JSONL')
	parser.add_argument(
		'--retry',
		action='append',
		default=[],
		type=Path,
		help='Retry JSONL file; may be supplied more than once, in precedence order',
	)
	parser.add_argument(
		'--output',
		type=Path,
		help='Cleaned JSONL output (default: <input-stem>_cleaned.jsonl)',
	)
	args = parser.parse_args()
	output_path = args.output or args.input.with_name(f'{args.input.stem}_cleaned.jsonl')
	summary = clean_results(args.input, args.retry, output_path)
	print(f'Wrote {summary["output_rows"]} valid results to {output_path}')
	print(
		f'Input rows: {summary["input_rows"]}; retry rows: {summary["retry_rows"]}; '
		f'invalid rows filtered: {summary["invalid_rows"]}; '
		f'valid retry rows replacing earlier results: {summary["replaced_rows"]}'
	)


if __name__ == '__main__':
	main()
