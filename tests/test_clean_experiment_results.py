import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

SCRIPT_PATH = Path(__file__).resolve().parents[1] / 'scripts' / 'clean_experiment_results.py'
SPEC = importlib.util.spec_from_file_location('clean_experiment_results', SCRIPT_PATH)
if SPEC is None or SPEC.loader is None:
	raise ImportError(f'Could not load clean_experiment_results from {SCRIPT_PATH}')
clean_experiment_results = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(clean_experiment_results)


def make_result(
	work_id: str, label: int, *, valid: bool = True, iteration: int = 1
) -> dict[str, Any]:
	return {
		'work_id': work_id,
		'iteration': iteration,
		'label': label,
		'valid': valid,
		'response': {'result': {'label': label}},
	}


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
	path.write_text(
		''.join(json.dumps(row) + '\n' for row in rows),
		encoding='utf-8',
	)


def test_clean_results_filters_and_prefers_valid_retries(tmp_path: Path) -> None:
	input_path = tmp_path / 'results.jsonl'
	retry_path = tmp_path / 'retry.jsonl'
	output_path = tmp_path / 'cleaned.jsonl'
	write_jsonl(
		input_path,
		[
			make_result('OL1W', 0),
			make_result('OL2W', 2, valid=False),
			make_result('OL3W', 1),
			make_result('OL4W', 0, iteration=1),
			make_result('OL4W', 1, iteration=2),
		],
	)
	write_jsonl(
		retry_path,
		[
			make_result('OL2W', 1),
			make_result('OL3W', 2, valid=False),
			make_result('OL5W', 0),
		],
	)

	summary = clean_experiment_results.clean_results(input_path, [retry_path], output_path)

	rows = [json.loads(line) for line in output_path.read_text(encoding='utf-8').splitlines()]
	assert [(row['work_id'], row['iteration'], row['label']) for row in rows] == [
		('OL1W', 1, 0),
		('OL2W', 1, 1),
		('OL3W', 1, 1),
		('OL4W', 1, 0),
		('OL4W', 2, 1),
		('OL5W', 1, 0),
	]
	assert summary == {
		'input_rows': 5,
		'retry_rows': 3,
		'invalid_rows': 2,
		'replaced_rows': 1,
		'output_rows': 6,
	}


def test_clean_results_rejects_malformed_json_without_writing_output(tmp_path: Path) -> None:
	input_path = tmp_path / 'results.jsonl'
	output_path = tmp_path / 'cleaned.jsonl'
	input_path.write_text('{"work_id": "OL1W"\n', encoding='utf-8')

	with pytest.raises(ValueError, match='Invalid JSON'):
		clean_experiment_results.clean_results(input_path, [], output_path)

	assert not output_path.exists()


def test_clean_results_will_not_overwrite_source_file(tmp_path: Path) -> None:
	input_path = tmp_path / 'results.jsonl'
	write_jsonl(input_path, [make_result('OL1W', 0)])

	with pytest.raises(ValueError, match='must differ'):
		clean_experiment_results.clean_results(input_path, [], input_path)

	assert len(input_path.read_text(encoding='utf-8').splitlines()) == 1
