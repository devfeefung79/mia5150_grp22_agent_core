import importlib.util
import json
import sys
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
prepare_full_data_set = load_script('prepare_full_data_set')
prepare_simplified_data_set = load_script('prepare_simplified_data_set')


def test_full_set_rows_keep_report_and_add_top_level_work_id(tmp_path: Path) -> None:
	report = {'work': {'work_id': 'OL2W', 'title': 'Two'}, 'authors': [], 'notes': ['n']}
	(tmp_path / 'OL2W.json').write_text(json.dumps(report), encoding='utf-8')
	(tmp_path / 'OL1W.json').write_text(json.dumps({'work': {'work_id': 'OL1W'}}), encoding='utf-8')
	output_file = tmp_path / 'out' / 'set.jsonl'

	prepare_full_data_set.write_jsonl(prepare_full_data_set.prepare_rows(tmp_path), output_file)

	rows = [json.loads(line) for line in output_file.read_text(encoding='utf-8').splitlines()]
	assert [row['work_id'] for row in rows] == ['OL1W', 'OL2W']
	assert rows[1] == {'work_id': 'OL2W', **report}
	assert run_experiment.load_test_data(output_file)[1]['work_id'] == 'OL2W'


def test_full_set_rejects_work_id_that_does_not_match_file_name(tmp_path: Path) -> None:
	(tmp_path / 'OL1W.json').write_text(json.dumps({'work': {'work_id': 'OL9W'}}), encoding='utf-8')

	with pytest.raises(ValueError, match='does not match file name'):
		prepare_full_data_set.prepare_rows(tmp_path)


def test_simplified_set_compresses_nested_rows(tmp_path: Path) -> None:
	report = {
		'work': {
			'work_id': 'OL2W',
			'title': 'Two',
			'subjects': ['History'],
			'edition_years': [2022, 2024],
			'first_publish_year': 2022,
		},
		'authors': [
			{
				'author_id': 'OL1A',
				'name': 'Author One',
				'output': {'total_works': 12},
				'sample_titles': ['A book', 'Another book'],
				'profile': {'bio': 'dropped from the simplified row'},
			}
		],
		'publishers': [
			{
				'name': 'Publisher One',
				'distinct_authors': 42,
				'top_authors': [['Author One', 5]],
			}
		],
		'notes': ['n'],
	}
	(tmp_path / 'OL2W.json').write_text(json.dumps(report), encoding='utf-8')

	row = prepare_simplified_data_set.prepare_rows(tmp_path)[0]

	assert row == {
		'work_id': 'OL2W',
		'title': 'Two',
		'authors': [{'author_id': 'OL1A', 'name': 'Author One'}],
		'genre_or_subjects': ['History'],
		'other_works_by_author_count': {'OL1A': 12},
		'sample_other_works_by_author': [
			{'author_id': 'OL1A', 'author': 'Author One', 'title': 'A book'},
			{'author_id': 'OL1A', 'author': 'Author One', 'title': 'Another book'},
		],
		'publication_years': [2022, 2024],
		'first_publication_year': 2022,
		'publisher': 'Publisher One',
		'publisher_authors_count': 42,
		'publisher_top_authors': [{'author': 'Author One', 'number_of_books': 5}],
	}


def test_simplified_set_rejects_work_id_that_does_not_match_file_name(
	tmp_path: Path,
) -> None:
	(tmp_path / 'OL1W.json').write_text(
		json.dumps({'work': {'work_id': 'OL9W'}}),
		encoding='utf-8',
	)

	with pytest.raises(ValueError, match='does not match file name'):
		prepare_simplified_data_set.prepare_rows(tmp_path)


def test_simplified_set_supports_all_set_selection(tmp_path: Path, monkeypatch) -> None:
	source_directory = tmp_path / 'full_data_sets'
	output_directory = tmp_path / 'simplified_data_sets'
	dev_directory = source_directory / 'dev_set'
	test_directory = source_directory / 'test_set'
	dev_directory.mkdir(parents=True)
	test_directory.mkdir()
	(dev_directory / 'OL1W.json').write_text(
		json.dumps({'work': {'work_id': 'OL1W'}, 'authors': [], 'publishers': []}),
		encoding='utf-8',
	)
	(test_directory / 'OL2W.json').write_text(
		json.dumps({'work': {'work_id': 'OL2W'}, 'authors': [], 'publishers': []}),
		encoding='utf-8',
	)
	monkeypatch.setattr(
		prepare_simplified_data_set,
		'FULL_DATA_SETS_DIR',
		source_directory,
	)
	monkeypatch.setattr(
		prepare_simplified_data_set,
		'SIMPLIFIED_DATA_SETS_DIR',
		output_directory,
	)

	prepare_simplified_data_set.prepare_set('dev_set')
	prepare_simplified_data_set.prepare_set('test_set')

	assert (output_directory / 'dev_set.jsonl').is_file()
	assert (output_directory / 'test_set.jsonl').is_file()
	assert json.loads((output_directory / 'dev_set.jsonl').read_text(encoding='utf-8')) == {
		'work_id': 'OL1W',
		'title': None,
		'authors': [],
		'genre_or_subjects': None,
		'other_works_by_author_count': {},
		'sample_other_works_by_author': [],
		'publication_years': None,
		'first_publication_year': None,
		'publisher': None,
		'publisher_authors_count': 0,
		'publisher_top_authors': [],
	}


@pytest.mark.parametrize(
	('system', 'endpoint', 'provider', 'opencode_model'),
	[
		('baseline', '/api/v1/foundation/book/verify', 'google', None),
		('baseline', '/api/v1/foundation/book/verify', 'anthropic', None),
		('baseline', '/api/v1/foundation/book/verify', 'opencode', 'glm-5.3-flash'),
		('agent', '/api/v1/agent/book/verify', 'google', None),
		('agent', '/api/v1/agent/book/verify', 'anthropic', None),
		('agent', '/api/v1/agent/book/verify', 'opencode', 'qwen3.8-flash'),
	],
)
def test_experiment_runner_uses_separate_endpoint_and_resumes(
	tmp_path: Path,
	monkeypatch: pytest.MonkeyPatch,
	system: str,
	endpoint: str,
	provider: str,
	opencode_model: str | None,
) -> None:
	monkeypatch.delenv('LANGFUSE_PUBLIC_KEY', raising=False)
	monkeypatch.delenv('LANGFUSE_SECRET_KEY', raising=False)
	input_file = tmp_path / 'test_set.jsonl'
	input_file.write_text(
		'{"work_id":"OL1","title":"One"}\n{"work_id":"OL2","title":"Two"}\n',
		encoding='utf-8',
	)
	output_file = tmp_path / f'{system}.jsonl'
	requests = []
	delays = []

	def post(url, json, headers, timeout):
		requests.append((url, json, headers, timeout))
		work_id = json['book_metadata']['work_id']
		return SimpleNamespace(
			raise_for_status=lambda: None,
			headers={},
			json=lambda: {
				'book': {'work_id': work_id},
				'result': {'label': 0},
				'metrics': {'budget_exhausted': False},
			},
		)

	monkeypatch.setattr(run_experiment.requests, 'post', post)
	monkeypatch.setattr(run_experiment, 'sleep', delays.append)
	run_experiment.run_experiment(
		system,
		input_file,
		output_file,
		'http://localhost:8000/',
		provider,
		30,
		delay_seconds=1.5,
		opencode_model=opencode_model,
	)
	run_experiment.run_experiment(
		system,
		input_file,
		output_file,
		'http://localhost:8000/',
		provider,
		30,
		opencode_model=opencode_model,
	)

	assert [call[0] for call in requests] == [
		f'http://localhost:8000{endpoint}',
		f'http://localhost:8000{endpoint}',
	]
	assert len(output_file.read_text(encoding='utf-8').splitlines()) == 2
	assert all(call[1]['provider'] == provider and call[3] == 30 for call in requests)
	assert all(call[1].get('opencode_model') == opencode_model for call in requests)
	assert all(
		json.loads(line)['provider'] == provider
		for line in output_file.read_text(encoding='utf-8').splitlines()
	)
	assert [call[2]['X-Experiment-Work-ID'] for call in requests] == ['OL1', 'OL2']
	assert requests[0][2]['X-Experiment-Run-ID'] == requests[1][2]['X-Experiment-Run-ID']
	assert delays == [1.5]


def test_experiment_runner_cli_passes_opencode_model(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	monkeypatch.setattr(
		sys,
		'argv',
		[
			'run_experiment.py',
			'--system',
			'agent',
			'--provider',
			'opencode',
			'--opencode-model',
			'glm-5.3-flash',
		],
	)
	captured = {}
	monkeypatch.setattr(run_experiment, 'run_experiment', lambda *args: captured.update(args=args))

	run_experiment.main()

	assert captured['args'][9] == 'glm-5.3-flash'


def test_experiment_runner_cli_passes_iteration(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	monkeypatch.setattr(
		sys,
		'argv',
		['run_experiment.py', '--system', 'baseline', '--iteration', '3'],
	)
	captured = {}
	monkeypatch.setattr(
		run_experiment,
		'run_experiment',
		lambda *args: captured.update(args=args),
	)

	run_experiment.main()

	assert captured['args'][10] == 3


def test_experiment_runner_cli_passes_exact_iteration_index(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	monkeypatch.setattr(
		sys,
		'argv',
		['run_experiment.py', '--system', 'baseline', '--iteration-index', '2'],
	)
	captured = {}
	monkeypatch.setattr(
		run_experiment,
		'run_experiment',
		lambda *args: captured.update(args=args),
	)

	run_experiment.main()

	assert captured['args'][10] == 1
	assert captured['args'][11] == 2


@pytest.mark.parametrize('iteration_index', [0, -1])
def test_experiment_runner_rejects_non_positive_iteration_index(
	iteration_index: int,
) -> None:
	with pytest.raises(ValueError, match='Iteration index must be a positive integer'):
		run_experiment.run_experiment(
			'baseline',
			Path('unused.jsonl'),
			Path('unused-output.jsonl'),
			'http://localhost:8000',
			'google',
			30,
			iteration_index=iteration_index,
		)


def test_experiment_runner_can_select_one_work_id(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	monkeypatch.delenv('LANGFUSE_PUBLIC_KEY', raising=False)
	monkeypatch.delenv('LANGFUSE_SECRET_KEY', raising=False)
	input_file = tmp_path / 'test_set.jsonl'
	input_file.write_text(
		'{"work_id":"OL1","title":"One"}\n{"work_id":"OL2","title":"Two"}\n',
		encoding='utf-8',
	)
	output_file = tmp_path / 'baseline.jsonl'
	requested_work_ids = []

	def post(url, json, headers, timeout):
		work_id = json['book_metadata']['work_id']
		requested_work_ids.append(work_id)
		return SimpleNamespace(
			raise_for_status=lambda: None,
			headers={},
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


def test_experiment_runner_runs_selected_dataset_multiple_iterations(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	monkeypatch.delenv('LANGFUSE_PUBLIC_KEY', raising=False)
	monkeypatch.delenv('LANGFUSE_SECRET_KEY', raising=False)
	input_file = tmp_path / 'test_set.jsonl'
	input_file.write_text(
		'{"work_id":"OL1","title":"One"}\n',
		encoding='utf-8',
	)
	output_file = tmp_path / 'baseline.jsonl'
	request_headers = []

	def post(url, json, headers, timeout):
		request_headers.append(headers)
		work_id = json['book_metadata']['work_id']
		return SimpleNamespace(
			raise_for_status=lambda: None,
			headers={},
			json=lambda: {
				'book': {'work_id': work_id},
				'result': {'label': 0},
				'metrics': {},
			},
		)

	monkeypatch.setattr(run_experiment.requests, 'post', post)
	response_count, failed_count = run_experiment.run_experiment(
		'baseline',
		input_file,
		output_file,
		'http://localhost:8000',
		'google',
		30,
		delay_seconds=0,
		iteration=3,
	)

	assert response_count == 3
	assert failed_count == 0
	assert [header['X-Experiment-Iteration'] for header in request_headers] == ['1', '2', '3']
	records = [
		json.loads(line)
		for line in output_file.read_text(encoding='utf-8').splitlines()
	]
	assert [record['iteration'] for record in records] == [1, 2, 3]


def test_experiment_runner_runs_exact_iteration_index(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	monkeypatch.delenv('LANGFUSE_PUBLIC_KEY', raising=False)
	monkeypatch.delenv('LANGFUSE_SECRET_KEY', raising=False)
	input_file = tmp_path / 'test_set.jsonl'
	input_file.write_text('{"work_id":"OL1","title":"One"}\n', encoding='utf-8')
	output_file = tmp_path / 'retry.jsonl'
	request_headers = []

	def post(url, json, headers, timeout):
		request_headers.append(headers)
		work_id = json['book_metadata']['work_id']
		return SimpleNamespace(
			raise_for_status=lambda: None,
			headers={},
			json=lambda: {
				'book': {'work_id': work_id},
				'result': {'label': 0},
				'metrics': {},
			},
		)

	monkeypatch.setattr(run_experiment.requests, 'post', post)
	response_count, failed_count = run_experiment.run_experiment(
		'baseline',
		input_file,
		output_file,
		'http://localhost:8000',
		'google',
		30,
		delay_seconds=0,
		iteration_index=2,
	)

	assert response_count == 1
	assert failed_count == 0
	assert [header['X-Experiment-Iteration'] for header in request_headers] == ['2']
	record = json.loads(output_file.read_text(encoding='utf-8').splitlines()[0])
	assert record['iteration'] == 2


def test_experiment_runner_defaults_to_anthropic_provider(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	monkeypatch.delenv('BOOK_VERIFY_FOUNDATION_PROVIDER', raising=False)
	monkeypatch.setattr(sys, 'argv', ['run_experiment.py', '--system', 'agent'])
	captured = {}
	monkeypatch.setattr(
		run_experiment,
		'run_experiment',
		lambda *args: captured.update(provider=args[4]),
	)

	run_experiment.main()

	assert captured['provider'] == 'anthropic'


def test_experiment_runner_allows_openai_for_agent(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	monkeypatch.delenv('LANGFUSE_PUBLIC_KEY', raising=False)
	monkeypatch.delenv('LANGFUSE_SECRET_KEY', raising=False)
	input_file = tmp_path / 'test_set.jsonl'
	input_file.write_text('{"work_id":"OL1","title":"One"}\n', encoding='utf-8')
	output_file = tmp_path / 'agent.jsonl'
	requests = []

	def post(url, json, headers, timeout):
		requests.append((url, json))
		return SimpleNamespace(
			raise_for_status=lambda: None,
			headers={},
			json=lambda: {
				'book': {'work_id': json['book_metadata']['work_id']},
				'result': {'label': 0},
				'metrics': {},
			},
		)

	monkeypatch.setattr(run_experiment.requests, 'post', post)
	run_experiment.run_experiment(
		'agent', input_file, output_file, 'http://localhost:8000', 'openai', 30, delay_seconds=0
	)

	assert requests == [
		(
			'http://localhost:8000/api/v1/agent/book/verify',
			{'provider': 'openai', 'book_metadata': {'work_id': 'OL1', 'title': 'One'}},
		)
	]
	assert json.loads(output_file.read_text(encoding='utf-8'))['provider'] == 'openai'


def test_experiment_runner_exports_cloud_observations_to_separate_jsonl(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	monkeypatch.setenv('LANGFUSE_PUBLIC_KEY', 'public-test')
	monkeypatch.setenv('LANGFUSE_SECRET_KEY', 'secret-test')
	monkeypatch.setenv('LANGFUSE_BASE_URL', 'https://langfuse.example')
	input_file = tmp_path / 'test_set.jsonl'
	input_file.write_text('{"work_id":"OL1","title":"One"}\n', encoding='utf-8')
	output_file = tmp_path / 'agent.jsonl'
	trace_output_file = tmp_path / 'agent-traces.jsonl'
	request_headers = []
	api_requests = []
	api_pages = iter(
		[
			{
				'data': [
					{'id': 'root', 'traceId': 'trace-1', 'name': 'agent-root'},
				],
				'meta': {'cursor': 'next-page'},
			},
			{
				'data': [
					{'id': 'generation', 'traceId': 'trace-1', 'name': 'model-call'},
				],
				'meta': {},
			},
			{
				'data': [
					{'id': 'root', 'traceId': 'trace-1', 'name': 'agent-root'},
				],
				'meta': {'cursor': 'next-page'},
			},
			{
				'data': [
					{'id': 'generation', 'traceId': 'trace-1', 'name': 'model-call'},
				],
				'meta': {},
			},
		]
	)

	def post(url, json, headers, timeout):
		request_headers.append(headers)
		return SimpleNamespace(
			raise_for_status=lambda: None,
			headers={'X-Langfuse-Trace-ID': 'trace-1'},
			json=lambda: {
				'book': {'work_id': json['book_metadata']['work_id']},
				'result': {'label': 0},
				'metrics': {},
			},
		)

	def get(url, params, auth, timeout):
		api_requests.append((url, dict(params), auth, timeout))
		return SimpleNamespace(
			raise_for_status=lambda: None,
			json=lambda: next(api_pages),
		)

	monkeypatch.setattr(run_experiment.requests, 'post', post)
	monkeypatch.setattr(run_experiment.requests, 'get', get)
	monkeypatch.setattr(run_experiment, 'sleep', lambda _: None)

	run_experiment.run_experiment(
		'agent',
		input_file,
		output_file,
		'http://localhost:8000',
		'google',
		30,
		delay_seconds=0,
		trace_output_file=trace_output_file,
	)

	assert request_headers[0]['X-Experiment-System'] == 'agent'
	assert request_headers[0]['X-Experiment-Work-ID'] == 'OL1'
	run_id = request_headers[0]['X-Experiment-Run-ID']
	assert api_requests[0][0] == ('https://langfuse.example/api/public/v2/observations')
	assert api_requests[0][1]['traceId'] == 'trace-1'
	assert api_requests[0][1]['fields'] == run_experiment.TRACE_FIELDS
	assert api_requests[0][2] == ('public-test', 'secret-test')
	assert api_requests[1][1]['cursor'] == 'next-page'
	records = [
		json.loads(line) for line in trace_output_file.read_text(encoding='utf-8').splitlines()
	]
	assert len(records) == 1
	trace_record = records[0]
	assert sorted(observation['id'] for observation in trace_record['observations']) == [
		'generation',
		'root',
	]
	assert trace_record['trace_id'] == 'trace-1'
	assert trace_record['work_id'] == 'OL1'
	assert trace_record['experiment_run_id'] == run_id
	result_record = json.loads(output_file.read_text(encoding='utf-8').splitlines()[0])
	assert result_record['trace_id'] == 'trace-1'
	assert result_record['experiment_run_id'] == run_id


def test_langfuse_trace_fetch_retries_after_rate_limit(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	responses = iter(
		[
			SimpleNamespace(
				status_code=429,
				headers={'Retry-After': '12'},
				raise_for_status=lambda: None,
			),
			SimpleNamespace(
				status_code=200,
				headers={},
				raise_for_status=lambda: None,
				json=lambda: {
					'data': [{'id': 'root', 'traceId': 'trace-1'}],
					'meta': {},
				},
			),
		]
	)
	delays = []
	requests_made = []

	def get(url, params, auth, timeout):
		requests_made.append((url, params, auth, timeout))
		return next(responses)

	monkeypatch.setattr(run_experiment.requests, 'get', get)
	monkeypatch.setattr(run_experiment, 'sleep', delays.append)

	observations = run_experiment._fetch_trace_observations_once(
		'trace-1',
		'https://langfuse.example',
		'public-test',
		'secret-test',
	)

	assert [observation['id'] for observation in observations] == ['root']
	assert delays == [12.0]
	assert len(requests_made) == 2


def test_langfuse_trace_export_keeps_completed_traces_on_later_failure(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	output_file = tmp_path / 'traces.jsonl'

	def fetch(trace_id, base_url, public_key, secret_key):
		if trace_id == 'trace-2':
			raise RuntimeError('temporary export failure')
		return [{'id': 'root', 'traceId': trace_id}]

	monkeypatch.setattr(run_experiment, 'fetch_trace_observations', fetch)

	with pytest.raises(RuntimeError, match='temporary export failure'):
		run_experiment.export_langfuse_traces(
			[
				('OL1', 'trace-1', 'run-1'),
				('OL2', 'trace-2', 'run-1'),
			],
			output_file,
			'https://langfuse.example',
			'public-test',
			'secret-test',
		)

	records = [json.loads(line) for line in output_file.read_text(encoding='utf-8').splitlines()]
	assert [record['trace_id'] for record in records] == ['trace-1']


def test_experiment_runner_retries_saved_trace_export_without_reclassifying(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	monkeypatch.setenv('LANGFUSE_PUBLIC_KEY', 'public-test')
	monkeypatch.setenv('LANGFUSE_SECRET_KEY', 'secret-test')
	input_file = tmp_path / 'test_set.jsonl'
	input_file.write_text('{"work_id":"OL1","title":"One"}\n', encoding='utf-8')
	output_file = tmp_path / 'agent.jsonl'
	trace_output_file = tmp_path / 'agent.traces.jsonl'
	post_calls = []

	def post(url, json, headers, timeout):
		post_calls.append(url)
		return SimpleNamespace(
			raise_for_status=lambda: None,
			headers={'X-Langfuse-Trace-ID': 'trace-1'},
			json=lambda: {
				'book': {'work_id': 'OL1'},
				'result': {'label': 0},
				'metrics': {},
			},
		)

	def failed_get(*args, **kwargs):
		raise RuntimeError('temporary export failure')

	monkeypatch.setattr(run_experiment.requests, 'post', post)
	monkeypatch.setattr(run_experiment.requests, 'get', failed_get)
	monkeypatch.setattr(run_experiment, 'sleep', lambda _: None)

	with pytest.raises(RuntimeError, match='temporary export failure'):
		run_experiment.run_experiment(
			'agent',
			input_file,
			output_file,
			'http://localhost:8000',
			'google',
			30,
			delay_seconds=0,
			trace_output_file=trace_output_file,
		)
	assert len(post_calls) == 1

	def get(url, params, auth, timeout):
		return SimpleNamespace(
			raise_for_status=lambda: None,
			json=lambda: {
				'data': [{'id': 'root', 'traceId': 'trace-1'}],
				'meta': {},
			},
		)

	def unexpected_post(*args, **kwargs):
		raise AssertionError('reclassified completed work')

	monkeypatch.setattr(run_experiment.requests, 'post', unexpected_post)
	monkeypatch.setattr(run_experiment.requests, 'get', get)

	run_experiment.run_experiment(
		'agent',
		input_file,
		output_file,
		'http://localhost:8000',
		'google',
		30,
		delay_seconds=0,
		trace_output_file=trace_output_file,
	)

	assert len(post_calls) == 1
	trace_record = json.loads(trace_output_file.read_text(encoding='utf-8').splitlines()[0])
	assert trace_record['trace_id'] == 'trace-1'
	assert trace_record['experiment_run_id']
	assert trace_record['observations'][0]['id'] == 'root'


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
				{
					'work_id': 'OL1',
					'label': 0,
					'valid': True,
					'provider': 'anthropic',
					'response': {},
				},
				{
					'work_id': 'OL2',
					'label': 2,
					'valid': False,
					'provider': 'anthropic',
					'response': {'metrics': {'budget_exhausted': True}},
				},
				{
					'work_id': 'OL4',
					'label': 1,
					'valid': True,
					'provider': 'anthropic',
					'response': {},
				},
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
	assert 'Provider: anthropic' in report
	assert report_file.read_text(encoding='utf-8').startswith(
		'Experiment: agent\nProvider: anthropic\n'
	)


def test_evaluator_marks_legacy_results_provider_as_unknown(tmp_path: Path) -> None:
	ground_truth = tmp_path / 'ground_truth.csv'
	ground_truth.write_text('work_id,label\nOL1,0\n', encoding='utf-8')
	results_file = tmp_path / 'baseline.jsonl'
	results_file.write_text(
		json.dumps({'work_id': 'OL1', 'label': 0, 'valid': True, 'response': {}}) + '\n',
		encoding='utf-8',
	)

	report = evaluate_experiments.evaluate_experiment(
		'baseline', ground_truth, results_file, tmp_path / 'report.txt'
	)

	assert 'Provider: unknown' in report
