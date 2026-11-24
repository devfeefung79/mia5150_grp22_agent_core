# TODO: update
import csv
import json
import os
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
TRIAL_RUN_DATA_FILE = SCRIPT_DIR / 'trial_run_data.jsonl'
TRIAL_RUN_RESPONSE_FILE = SCRIPT_DIR / 'trial_run_response.csv'
TRIAL_RUN_FULL_RESPONSE_FILE = SCRIPT_DIR / 'trial_run_response.jsonl'

load_dotenv(PROJECT_DIR / '.env')


def load_processed_work_ids(response_file: Path) -> set[str]:
	if not response_file.exists() or response_file.stat().st_size == 0:
		return set()

	with response_file.open(encoding='utf-8-sig', newline='') as csv_file:
		reader = csv.DictReader(csv_file)
		if not reader.fieldnames or 'work_id' not in reader.fieldnames:
			raise ValueError(f"Expected a 'work_id' column in {response_file}")
		return {
			row['work_id'].strip()
			for row in reader
			if row.get('work_id') and row['work_id'].strip()
		}


def get_book_verify_response(book_metadata: dict[str, Any]) -> Any:
	url = os.getenv('BOOK_VERIFY_FOUNDATION_API')
	if not url:
		raise RuntimeError('BOOK_VERIFY_FOUNDATION_API is not set')

	read_timeout_value = os.getenv('BOOK_VERIFY_FOUNDATION_READ_TIMEOUT_SECONDS', '120')
	try:
		read_timeout = int(read_timeout_value)
	except ValueError as error:
		raise RuntimeError(
			'BOOK_VERIFY_FOUNDATION_READ_TIMEOUT_SECONDS must be a positive integer'
		) from error
	if read_timeout <= 0:
		raise RuntimeError('BOOK_VERIFY_FOUNDATION_READ_TIMEOUT_SECONDS must be a positive integer')

	provider = os.getenv('BOOK_VERIFY_FOUNDATION_PROVIDER')
	if provider not in {'openai', 'anthropic', 'google'}:
		raise RuntimeError(
			'BOOK_VERIFY_FOUNDATION_PROVIDER must be one of: openai, anthropic, google'
		)

	request_body = {
		'provider': provider,
		'book_metadata': book_metadata,
	}

	response = requests.post(url, json=request_body, timeout=(10, read_timeout))
	try:
		response.raise_for_status()
	except requests.HTTPError:
		print('Request payload:')
		print(json.dumps(request_body, ensure_ascii=False, indent=2))
		raise
	return response.json()


def main() -> None:
	response_count = 0
	skipped_count = 0
	processed_work_ids = load_processed_work_ids(TRIAL_RUN_RESPONSE_FILE)
	with (
		TRIAL_RUN_DATA_FILE.open(encoding='utf-8') as input_file,
		TRIAL_RUN_RESPONSE_FILE.open('a', encoding='utf-8', newline='') as output_file,
		TRIAL_RUN_FULL_RESPONSE_FILE.open(
			'a', encoding='utf-8', newline='\n'
		) as full_response_file,
	):
		writer = csv.writer(output_file)
		if output_file.tell() == 0:
			writer.writerow(['work_id', 'label'])

		for line_number, line in enumerate(input_file, start=1):
			if not line.strip():
				continue

			book_metadata = json.loads(line)
			if not isinstance(book_metadata, dict):
				raise ValueError(
					f'Expected a JSON object on line {line_number} of {TRIAL_RUN_DATA_FILE}'
				)

			work_id = book_metadata.get('work_id')
			if not isinstance(work_id, str) or not work_id.strip():
				raise ValueError(f"Expected a non-empty 'work_id' on input line {line_number}")
			work_id = work_id.strip()
			if work_id in processed_work_ids:
				print(
					f'Skipping input line {line_number}: '
					f'{work_id} is already in {TRIAL_RUN_RESPONSE_FILE}'
				)
				skipped_count += 1
				continue

			try:
				foundation_response = get_book_verify_response(book_metadata)
			except requests.RequestException as error:
				print(f'Request failed for input line {line_number}: {error}')
				continue

			full_response_file.write(json.dumps(foundation_response, ensure_ascii=False) + '\n')
			if not isinstance(foundation_response, dict):
				raise ValueError(f'Expected an object response for input line {line_number}')

			book = foundation_response.get('book')
			result = foundation_response.get('result')
			if not isinstance(book, dict) or 'work_id' not in book:
				raise ValueError(
					f"Expected 'book.work_id' in API response for input line {line_number}"
				)
			if not isinstance(result, dict) or 'label' not in result:
				raise ValueError(
					f"Expected 'result.label' in API response for input line {line_number}"
				)

			writer.writerow([book['work_id'], result['label']])
			processed_work_ids.add(work_id)
			response_count += 1

	print(f'Wrote {response_count} responses to {TRIAL_RUN_RESPONSE_FILE}')
	print(f'Skipped {skipped_count} already-processed work IDs')
	print(f'Wrote full responses to {TRIAL_RUN_FULL_RESPONSE_FILE}')


if __name__ == '__main__':
	main()
