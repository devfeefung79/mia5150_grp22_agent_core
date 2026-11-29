import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / 'scripts'


def load_script(module_name: str):
	spec = importlib.util.spec_from_file_location(module_name, SCRIPTS_DIR / f'{module_name}.py')
	if spec is None or spec.loader is None:
		raise ImportError(f'Could not load {module_name} from {SCRIPTS_DIR}')
	module = importlib.util.module_from_spec(spec)
	spec.loader.exec_module(module)
	return module


evaluate_experiments = load_script('evaluate_experiments')
run_experiment = load_script('run_experiment')
prepare_small_set = load_script('prepare_small_set')


def test_small_set_rows_keep_report_and_add_top_level_work_id(tmp_path: Path) -> None:
	report = {'work': {'work_id': 'OL2W', 'title': 'Two'}, 'authors': [], 'notes': ['n']}
	(tmp_path / 'OL2W.json').write_text(json.dumps(report), encoding='utf-8')
	(tmp_path / 'OL1W.json').write_text(json.dumps({'work': {'work_id': 'OL1W'}}), encoding='utf-8')
	output_file = tmp_path / 'out' / 'set.jsonl'

	prepare_small_set.write_jsonl(prepare_small_set.prepare_rows(tmp_path), output_file)

	rows = [json.loads(line) for line in output_file.read_text(encoding='utf-8').splitlines()]
	assert [row['work_id'] for row in rows] == ['OL1W', 'OL2W']
	assert rows[1] == {'work_id': 'OL2W', **report}
	assert run_experiment.load_test_data(output_file)[1]['work_id'] == 'OL2W'


def test_small_set_rejects_work_id_that_does_not_match_file_name(tmp_path: Path) -> None:
	(tmp_path / 'OL1W.json').write_text(json.dumps({'work': {'work_id': 'OL9W'}}), encoding='utf-8')

	with pytest.raises(ValueError, match='does not match file name'):
		prepare_small_set.prepare_rows(tmp_path)


@pytest.mark.parametrize(
	('system', 'endpoint'),
	[
		('baseline', '/api/v1/foundation/book/verify'),
		('agent', '/api/v1/agent/book/verify'),
	],
)
def test_experiment_runner_uses_separate_endpoint_and_resumes(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch, system: str, endpoint: str
) -> None:
	input_file = tmp_path / 'test_data.jsonl'
	input_file.write_text(
		'{"work_id":"OL1","title":"One"}\n{"work_id":"OL2","title":"Two"}\n',
		encoding='utf-8',
	)
	output_file = tmp_path / f'{system}.jsonl'
	requests = []
	delays = []

	def post(url, json, timeout):
		requests.append((url, json, timeout))
		work_id = json['book_metadata']['work_id']
		return SimpleNamespace(
			raise_for_status=lambda: None,
			json=lambda: {
				'book': {'work_id': work_id},
				'result': {'label': 0},
				'metrics': {'budget_exhausted': False},
			},
		)

	monkeypatch.setattr(run_experiment.requests, 'post', post)
	monkeypatch.setattr(run_experiment, 'sleep', delays.append)
	run_experiment.run_experiment(
		system, input_file, output_file, 'http://localhost:8000/', 'google', 30, delay_seconds=1.5
	)
	run_experiment.run_experiment(
		system, input_file, output_file, 'http://localhost:8000/', 'google', 30
	)

	assert [call[0] for call in requests] == [
		f'http://localhost:8000{endpoint}',
		f'http://localhost:8000{endpoint}',
	]
	assert len(output_file.read_text(encoding='utf-8').splitlines()) == 2
	assert all(call[1]['provider'] == 'google' and call[2] == 30 for call in requests)
	assert delays == [1.5]


def test_experiment_runner_can_select_one_work_id(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	input_file = tmp_path / 'test_data.jsonl'
	input_file.write_text(
		'{"work_id":"OL1","title":"One"}\n{"work_id":"OL2","title":"Two"}\n',
		encoding='utf-8',
	)
	output_file = tmp_path / 'baseline.jsonl'
	requested_work_ids = []

	def post(url, json, timeout):
		work_id = json['book_metadata']['work_id']
		requested_work_ids.append(work_id)
		return SimpleNamespace(
			raise_for_status=lambda: None,
			json=lambda: {
				'book': {'work_id': work_id},
				'result': {'label': 0},
				'metrics': {},
			},
		)

	monkeypatch.setattr(run_experiment.requests, 'post', post)
	run_experiment.run_experiment(
		'baseline',
		input_file,
		output_file,
		'http://localhost:8000',
		'google',
		30,
		{'OL2'},
		delay_seconds=0,
	)

	assert requested_work_ids == ['OL2']
	assert [json.loads(line)['work_id'] for line in output_file.read_text().splitlines()] == ['OL2']


def test_experiment_runner_sends_openai_provider_for_baseline(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	input_file = tmp_path / 'dev_set.jsonl'
	input_file.write_text('{"work_id":"OL1","title":"One"}\n', encoding='utf-8')
	output_file = tmp_path / 'openai-baseline.jsonl'
	requests = []

	def post(url, json, timeout):
		requests.append(json)
		return SimpleNamespace(
			raise_for_status=lambda: None,
			json=lambda: {
				'book': {'work_id': json['book_metadata']['work_id']},
				'result': {'label': 1},
				'metrics': {},
			},
		)

	monkeypatch.setattr(run_experiment.requests, 'post', post)
	run_experiment.run_experiment(
		'baseline',
		input_file,
		output_file,
		'http://localhost:8000',
		'openai',
		30,
		delay_seconds=0,
	)

	assert requests[0]['provider'] == 'openai'
	assert json.loads(output_file.read_text(encoding='utf-8'))['label'] == 1


def test_evaluator_excludes_invalid_completions_from_classification_metrics(
	tmp_path: Path,
) -> None:
	ground_truth = tmp_path / 'ground_truth.csv'
	ground_truth.write_text(
		'work_id,label\nOL1,0\nOL2,1\nOL3,2\n',
		encoding='utf-8',
	)
	results_file = tmp_path / 'agent.jsonl'
	results_file.write_text(
		'\n'.join(
			json.dumps(record)
			for record in (
				{'work_id': 'OL1', 'label': 0, 'valid': True, 'response': {}},
				{
					'work_id': 'OL2',
					'label': 2,
					'valid': False,
					'response': {'metrics': {'budget_exhausted': True}},
				},
				{'work_id': 'OL4', 'label': 1, 'valid': True, 'response': {}},
			)
		)
		+ '\n',
		encoding='utf-8',
	)
	report_file = tmp_path / 'report.txt'

	report = evaluate_experiments.evaluate_experiment(
		'agent', ground_truth, results_file, report_file
	)

	assert 'Valid matched predictions: 1' in report
	assert 'Ground-truth records without predictions: 1' in report
	assert 'Predictions without ground truth: 1' in report
	assert 'Invalid matched completions: 1' in report
	assert 'Macro-F1: 0.3333' in report
	assert report_file.read_text(encoding='utf-8').startswith('Experiment: agent\n')
