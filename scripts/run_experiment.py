import argparse
import json
import math
import os
from pathlib import Path
from time import sleep
from typing import Any
from uuid import uuid4

import requests
from dotenv import load_dotenv

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
DEFAULT_INPUT_FILE = PROJECT_DIR / 'data' / 'simplified_data_sets' / 'test_set.jsonl'
DEFAULT_OUTPUT_DIR = PROJECT_DIR / 'data' / 'experiments'
ENDPOINTS = {
	'baseline': '/api/v1/foundation/book/verify',
	'agent': '/api/v1/agent/book/verify',
}
CLASS_LABELS = {0, 1, 2}
TRACE_FIELDS = 'core,basic,time,io,metadata,model,usage,prompt,metrics,trace_context'
TRACE_FETCH_ATTEMPTS = 6
OPENCODE_MODELS = ('qwen3.8-flash', 'glm-5.3-flash')

load_dotenv(PROJECT_DIR / '.env')


def load_test_data(input_file: Path) -> list[dict[str, Any]]:
	rows = []
	work_ids = set()
	with input_file.open(encoding='utf-8') as file:
		for line_number, line in enumerate(file, start=1):
			if not line.strip():
				continue
			try:
				row = json.loads(line)
			except json.JSONDecodeError as error:
				raise ValueError(f'Invalid JSON in {input_file} on line {line_number}') from error
			if not isinstance(row, dict):
				raise ValueError(f'Expected a JSON object in {input_file} on line {line_number}')
			work_id = row.get('work_id')
			if not isinstance(work_id, str) or not work_id.strip():
				raise ValueError(f"Expected a non-empty 'work_id' on line {line_number}")
			work_id = work_id.strip()
			if work_id in work_ids:
				raise ValueError(f'Duplicate work_id {work_id!r} in {input_file}')
			row['work_id'] = work_id
			work_ids.add(work_id)
			rows.append(row)
	return rows


def load_completed_ids(output_file: Path) -> set[str]:
	if not output_file.exists():
		return set()

	work_ids = set()
	with output_file.open(encoding='utf-8') as file:
		for line_number, line in enumerate(file, start=1):
			if not line.strip():
				continue
			try:
				record = json.loads(line)
			except json.JSONDecodeError as error:
				raise ValueError(f'Invalid JSON in {output_file} on line {line_number}') from error
			if not isinstance(record, dict) or not isinstance(record.get('work_id'), str):
				raise ValueError(
					f"Expected a result object with 'work_id' in {output_file} "
					f'on line {line_number}'
				)
			work_id = record['work_id']
			label = record.get('label')
			if not work_id.strip():
				raise ValueError(
					f'Expected a non-empty work_id in {output_file} on line {line_number}'
				)
			if (
				isinstance(label, bool)
				or not isinstance(label, int)
				or label not in CLASS_LABELS
				or not isinstance(record.get('valid'), bool)
				or not isinstance(record.get('response'), dict)
			):
				raise ValueError(f'Invalid result record in {output_file} on line {line_number}')
			work_ids.add(work_id)
	return work_ids


def load_saved_trace_requests(output_file: Path) -> list[tuple[str, str, str]]:
	if not output_file.exists():
		return []

	traces = []
	with output_file.open(encoding='utf-8') as file:
		for line_number, line in enumerate(file, start=1):
			if not line.strip():
				continue
			record: Any = json.loads(line)
			trace_id = record.get('trace_id')
			if not trace_id:
				continue
			experiment_run_id = record.get('experiment_run_id')
			work_id = record.get('work_id')
			if not isinstance(trace_id, str) or not isinstance(experiment_run_id, str):
				raise ValueError(
					f'Invalid trace identifiers in {output_file} on line {line_number}'
				)
			if not isinstance(work_id, str):
				raise ValueError(f'Invalid trace work_id in {output_file} on line {line_number}')
			traces.append((work_id, trace_id, experiment_run_id))
	return traces


def load_exported_trace_ids(trace_file: Path) -> set[str]:
	if not trace_file.exists():
		return set()

	trace_ids = set()
	with trace_file.open(encoding='utf-8') as file:
		for line_number, line in enumerate(file, start=1):
			if not line.strip():
				continue
			try:
				record: Any = json.loads(line)
			except json.JSONDecodeError as error:
				raise ValueError(f'Invalid JSON in {trace_file} on line {line_number}') from error
			if (
				not isinstance(record, dict)
				or not isinstance(record.get('trace_id'), str)
				or not isinstance(record.get('observations'), list)
			):
				raise ValueError(f'Invalid trace record in {trace_file} on line {line_number}')
			trace_ids.add(record['trace_id'])
	return trace_ids


def langfuse_export_config() -> tuple[str, str, str] | None:
	public_key = os.getenv('LANGFUSE_PUBLIC_KEY', '').strip()
	secret_key = os.getenv('LANGFUSE_SECRET_KEY', '').strip()
	if not public_key and not secret_key:
		return None
	if not public_key or not secret_key:
		raise ValueError('Set both LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY to export traces')
	base_url = os.getenv('LANGFUSE_BASE_URL', 'https://cloud.langfuse.com').rstrip('/')
	return base_url, public_key, secret_key


def _fetch_trace_observations_once(
	trace_id: str,
	base_url: str,
	public_key: str,
	secret_key: str,
) -> list[dict[str, Any]]:
	url = f'{base_url}/api/public/v2/observations'
	params: dict[str, str | int] = {
		'traceId': trace_id,
		'fields': TRACE_FIELDS,
		'expandMetadata': 'experiment_run_id,experiment_work_id,experiment_system',
		'limit': 1000,
	}
	observations = []
	seen_cursors = set()

	while True:
		response = requests.get(
			url,
			params=params,
			auth=(public_key, secret_key),
			timeout=30,
		)
		if getattr(response, 'status_code', None) == 429:
			retry_after = response.headers.get('Retry-After')
			if retry_after is None:
				response.raise_for_status()
			try:
				delay_seconds = float(retry_after)
			except ValueError as error:
				raise ValueError(
					f'Langfuse returned an invalid Retry-After value: {retry_after!r}'
				) from error
			if not math.isfinite(delay_seconds) or delay_seconds < 0:
				raise ValueError(
					f'Langfuse returned an invalid Retry-After value: {retry_after!r}'
				)
			delay_seconds = max(delay_seconds, 1.0)
			print(f'Langfuse rate limit reached; retrying in {delay_seconds:g}s')
			sleep(delay_seconds)
			continue
		response.raise_for_status()
		payload: Any = response.json()
		if not isinstance(payload, dict) or not isinstance(payload.get('data'), list):
			raise ValueError(f'Unexpected Langfuse observations response for trace {trace_id}')
		for observation in payload['data']:
			if not isinstance(observation, dict) or observation.get('traceId') != trace_id:
				raise ValueError(f'Invalid observation returned for Langfuse trace {trace_id}')
			observations.append(observation)

		meta = payload.get('meta') or {}
		cursor = meta.get('cursor') if isinstance(meta, dict) else None
		if not cursor:
			return observations
		if cursor in seen_cursors:
			raise ValueError(f'Langfuse repeated a pagination cursor for trace {trace_id}')
		seen_cursors.add(cursor)
		params['cursor'] = cursor


def fetch_trace_observations(
	trace_id: str,
	base_url: str,
	public_key: str,
	secret_key: str,
) -> list[dict[str, Any]]:
	previous_snapshot: str | None = None
	for attempt in range(TRACE_FETCH_ATTEMPTS):
		observations = _fetch_trace_observations_once(trace_id, base_url, public_key, secret_key)
		observations.sort(key=lambda item: str(item['id']))
		snapshot = json.dumps(observations, sort_keys=True, ensure_ascii=False)
		if observations and snapshot == previous_snapshot:
			return observations
		previous_snapshot = snapshot
		if attempt + 1 < TRACE_FETCH_ATTEMPTS:
			sleep(1)
	raise RuntimeError(
		f'Langfuse observations for trace {trace_id} did not become available and stable'
	)


def export_langfuse_traces(
	traces: list[tuple[str, str, str]],
	output_file: Path,
	base_url: str,
	public_key: str,
	secret_key: str,
) -> int:
	output_file.parent.mkdir(parents=True, exist_ok=True)
	record_count = 0
	with output_file.open('a', encoding='utf-8', newline='\n') as output:
		for work_id, trace_id, experiment_run_id in traces:
			record = {
				'experiment_run_id': experiment_run_id,
				'work_id': work_id,
				'trace_id': trace_id,
				'observations': fetch_trace_observations(
					trace_id, base_url, public_key, secret_key
				),
			}
			output.write(json.dumps(record, ensure_ascii=False) + '\n')
			output.flush()
			record_count += 1
	return record_count


def run_experiment(
	system: str,
	input_file: Path,
	output_file: Path,
	base_url: str,
	provider: str,
	timeout: float,
	work_ids: set[str] | None = None,
	delay_seconds: float = 2.0,
	trace_output_file: Path | None = None,
	opencode_model: str | None = None,
	iteration: int = 1,
	iteration_index: int | None = None,
) -> tuple[int, int]:
	if system not in ENDPOINTS:
		raise ValueError(f'Unsupported system {system!r}; choose baseline or agent')
	if isinstance(iteration, bool) or not isinstance(iteration, int) or iteration < 1:
		raise ValueError('Iteration must be a positive integer')
	if iteration_index is not None and (
		isinstance(iteration_index, bool)
		or not isinstance(iteration_index, int)
		or iteration_index < 1
	):
		raise ValueError('Iteration index must be a positive integer')
	if system == 'agent' and provider not in {'google', 'openai', 'anthropic', 'opencode'}:
		raise ValueError(
			'The LangChain agent supports only the google, openai, anthropic, and opencode providers'
		)
	if opencode_model is not None:
		if provider != 'opencode':
			raise ValueError('--opencode-model can only be used with --provider opencode')
		if opencode_model not in OPENCODE_MODELS:
			raise ValueError(f'Unsupported OpenCode model {opencode_model!r}')
	if not math.isfinite(delay_seconds) or delay_seconds < 0:
		raise ValueError('Request delay must be a non-negative number of seconds')
	langfuse_config = langfuse_export_config()
	if trace_output_file is not None and langfuse_config is None:
		raise ValueError('Langfuse trace export requires both Langfuse API keys')

	rows = load_test_data(input_file)
	if work_ids:
		available_ids = {row['work_id'] for row in rows}
		unknown_ids = work_ids - available_ids
		if unknown_ids:
			raise ValueError(
				f'Unknown work_id values in {input_file}: {", ".join(sorted(unknown_ids))}'
			)
		rows = [row for row in rows if row['work_id'] in work_ids]
	completed_ids = load_completed_ids(output_file)
	endpoint = f'{base_url.rstrip("/")}{ENDPOINTS[system]}'
	output_file.parent.mkdir(parents=True, exist_ok=True)
	trace_file = trace_output_file or output_file.with_name(f'{output_file.stem}.traces.jsonl')
	trace_requests: dict[str, tuple[str, str, str]] = {}
	if langfuse_config is not None:
		exported_trace_ids = load_exported_trace_ids(trace_file)
		trace_requests.update(
			(trace_id, (work_id, trace_id, run_id))
			for work_id, trace_id, run_id in load_saved_trace_requests(output_file)
			if trace_id not in exported_trace_ids
		)
	response_count = 0
	failed_count = 0
	missing_trace_ids: list[str] = []
	iteration_numbers = (
		(iteration_index,)
		if iteration_index is not None
		else range(1, iteration + 1)
	)

	with output_file.open('a', encoding='utf-8', newline='\n') as output:
		for current_iteration in iteration_numbers:
			pending_rows = (
				[row for row in rows if row['work_id'] not in completed_ids]
				if current_iteration == 1
				else rows
			)
			experiment_run_id = uuid4().hex
			if langfuse_config is not None and pending_rows:
				print(f'Langfuse experiment run ID: {experiment_run_id}')

			for request_index, row in enumerate(pending_rows):
				if request_index and delay_seconds:
					print(f'Waiting {delay_seconds:g}s before the next request')
					sleep(delay_seconds)
				request_body = {'provider': provider, 'book_metadata': row}
				if opencode_model is not None:
					request_body['opencode_model'] = opencode_model
				headers = {
					'X-Experiment-Run-ID': experiment_run_id,
					'X-Experiment-Work-ID': row['work_id'],
					'X-Experiment-System': system,
					'X-Experiment-Iteration': str(current_iteration),
				}
				try:
					response = requests.post(
						endpoint,
						json=request_body,
						headers=headers,
						timeout=timeout,
					)
					response.raise_for_status()
					payload: Any = response.json()
				except requests.RequestException as error:
					print(f'Request failed for {row["work_id"]}: {error}')
					failed_count += 1
					continue

				if not isinstance(payload, dict):
					raise ValueError(f'Expected an object response for {row["work_id"]}')
				book = payload.get('book')
				if not isinstance(book, dict) or book.get('work_id') != row['work_id']:
					raise ValueError(f'Response work_id does not match input {row["work_id"]}')
				result = payload.get('result')
				if not isinstance(result, dict):
					raise ValueError(f"Expected a 'result' object in response for {row['work_id']}")
				label = result.get('label')
				if isinstance(label, bool) or not isinstance(label, int) or label not in CLASS_LABELS:
					raise ValueError(f'Expected a class label (0, 1, or 2) for {row["work_id"]}')

				trace_id = getattr(response, 'headers', {}).get('X-Langfuse-Trace-ID')
				metrics = payload.get('metrics')
				budget_exhausted = (
					isinstance(metrics, dict) and metrics.get('budget_exhausted') is True
				)
				record = {
					'work_id': row['work_id'],
					'label': label,
					'valid': not budget_exhausted,
					'provider': provider,
					'experiment_run_id': experiment_run_id,
					'iteration': current_iteration,
					'response': payload,
				}
				if trace_id:
					record['trace_id'] = trace_id
					if langfuse_config is not None:
						trace_requests[trace_id] = (
							row['work_id'],
							trace_id,
							experiment_run_id,
						)
				output.write(json.dumps(record, ensure_ascii=False) + '\n')
				output.flush()
				if langfuse_config is not None and not trace_id:
					missing_trace_ids.append(row['work_id'])
				response_count += 1
				print(
					f'Completed {row["work_id"]}: label={label}, iteration={current_iteration}'
				)

	print(f'Wrote {response_count} responses to {output_file}')
	print(f'{len(completed_ids)} previously completed; {failed_count} requests failed')
	if langfuse_config is not None and trace_requests:
		base_url, public_key, secret_key = langfuse_config
		trace_count = export_langfuse_traces(
			list(trace_requests.values()),
			trace_file,
			base_url,
			public_key,
			secret_key,
		)
		print(f'Exported {trace_count} Langfuse traces to {trace_file}')
	if missing_trace_ids:
		raise RuntimeError(
			'Langfuse credentials are set but the API response did not include trace IDs for: '
			+ ', '.join(missing_trace_ids)
		)
	return response_count, failed_count


def main(default_system: str = 'baseline') -> None:
	parser = argparse.ArgumentParser(description='Run a baseline or LangChain agent experiment.')
	parser.add_argument('--system', choices=ENDPOINTS, default=default_system)
	parser.add_argument('--input', type=Path, default=DEFAULT_INPUT_FILE)
	parser.add_argument('--output', type=Path)
	parser.add_argument(
		'--work-id',
		action='append',
		dest='work_ids',
		help='Run only the specified work_id. Repeat to select multiple cases.',
	)
	parser.add_argument(
		'--base-url',
		default=os.getenv('BOOK_VERIFY_API_BASE_URL', 'http://127.0.0.1:8000'),
		help='Base URL of the running FastAPI application.',
	)
	parser.add_argument(
		'--provider',
		default=os.getenv('BOOK_VERIFY_FOUNDATION_PROVIDER', 'anthropic'),
		choices=('openai', 'anthropic', 'google', 'opencode'),
		help='Provider for the run; the agent supports google, openai, anthropic, and opencode.',
	)
	parser.add_argument(
		'--opencode-model',
		choices=OPENCODE_MODELS,
		help='OpenCode model ID to send with each request; only valid with --provider opencode.',
	)
	iteration_arguments = parser.add_mutually_exclusive_group()
	iteration_arguments.add_argument(
		'--iteration',
		type=int,
		default=1,
		help='Run iterations 1 through this number (default: 1).',
	)
	iteration_arguments.add_argument(
		'--iteration-index',
		type=int,
		help='Run exactly this 1-based iteration; useful for retrying one recorded attempt.',
	)
	parser.add_argument(
		'--timeout',
		type=float,
		default=float(os.getenv('BOOK_VERIFY_TIMEOUT_SECONDS', '300')),
		help='Per-request timeout in seconds.',
	)
	parser.add_argument(
		'--trace-output',
		type=Path,
		help='Local Langfuse observations JSONL path (default: <output>.traces.jsonl).',
	)
	parser.add_argument(
		'--request-delay-seconds',
		type=float,
		default=float(os.getenv('BOOK_VERIFY_REQUEST_DELAY_SECONDS', '2')),
		help='Pause between requests (default 2 seconds).',
	)
	args = parser.parse_args()
	output_file = args.output or DEFAULT_OUTPUT_DIR / f'{args.system}.jsonl'
	run_experiment(
		args.system,
		args.input,
		output_file,
		args.base_url,
		args.provider,
		args.timeout,
		set(args.work_ids) if args.work_ids else None,
		args.request_delay_seconds,
		args.trace_output,
		args.opencode_model,
		args.iteration,
		args.iteration_index,
	)


if __name__ == '__main__':
	main()
