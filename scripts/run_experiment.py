import argparse
import json
import math
import os
from pathlib import Path
from time import sleep
from typing import Any

import requests
from dotenv import load_dotenv

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
DEFAULT_INPUT_FILE = PROJECT_DIR / 'data' / 'test-cases' / 'test_data.jsonl'
DEFAULT_OUTPUT_DIR = PROJECT_DIR / 'data' / 'experiments'
ENDPOINTS = {
	'baseline': '/api/v1/foundation/book/verify',
	'agent': '/api/v1/agent/book/verify',
}
CLASS_LABELS = {0, 1, 2}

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
			if work_id in work_ids:
				raise ValueError(f'{output_file} contains duplicate work_id {work_id!r}')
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


def run_experiment(
	system: str,
	input_file: Path,
	output_file: Path,
	base_url: str,
	provider: str,
	timeout: float,
	work_ids: set[str] | None = None,
	delay_seconds: float = 2.0,
) -> tuple[int, int]:
	if system not in ENDPOINTS:
		raise ValueError(f'Unsupported system {system!r}; choose baseline or agent')
	if system == 'agent' and provider != 'google':
		raise ValueError('The LangChain agent currently supports only the google provider')
	if not math.isfinite(delay_seconds) or delay_seconds < 0:
		raise ValueError('Request delay must be a non-negative number of seconds')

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
	pending_rows = [row for row in rows if row['work_id'] not in completed_ids]
	endpoint = f'{base_url.rstrip("/")}{ENDPOINTS[system]}'
	output_file.parent.mkdir(parents=True, exist_ok=True)
	response_count = 0
	failed_count = 0

	with output_file.open('a', encoding='utf-8', newline='\n') as output:
		for request_index, row in enumerate(pending_rows):
			if request_index and delay_seconds:
				print(f'Waiting {delay_seconds:g}s before the next request')
				sleep(delay_seconds)
			request_body = {'provider': provider, 'book_metadata': row}
			try:
				response = requests.post(endpoint, json=request_body, timeout=timeout)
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

			metrics = payload.get('metrics')
			budget_exhausted = isinstance(metrics, dict) and metrics.get('budget_exhausted') is True
			record = {
				'work_id': row['work_id'],
				'label': label,
				'valid': not budget_exhausted,
				'response': payload,
			}
			output.write(json.dumps(record, ensure_ascii=False) + '\n')
			output.flush()
			response_count += 1
			print(f'Completed {row["work_id"]}: label={label}')

	print(f'Wrote {response_count} responses to {output_file}')
	print(f'{len(completed_ids)} previously completed; {failed_count} requests failed')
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
		default=os.getenv('BOOK_VERIFY_FOUNDATION_PROVIDER', 'google'),
		choices=('openai', 'anthropic', 'google'),
		help='Provider for the foundation model; the agent requires google.',
	)
	parser.add_argument(
		'--timeout',
		type=float,
		default=float(os.getenv('BOOK_VERIFY_TIMEOUT_SECONDS', '300')),
		help='Per-request timeout in seconds.',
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
	)


if __name__ == '__main__':
	main()
