# TODO: remove or update
import json
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
DATA_FILE_PATH = PROJECT_DIR / 'data' / 'output'
OUTPUT_FILE_PATH = SCRIPT_DIR / 'trial_run_data.jsonl'

# 0 - Legitimate work
PRESELECTED_NEGATIVE = [
	'OL42552057W',
	'OL46020992W',
	'OL45633434W',
	'OL45923156W',
	'OL46001030W',
	'OL45627478W',
	'OL45920324W',
	'OL45157865W',
]

# 1 - Illegitimate work
PRESELECTED_POSITIVE = [
	'OL37940910W',
	'OL42406985W',
	'OL42405299W',
	'OL42410572W',
	'OL44574647W',
	'OL42441981W',
	'OL42417257W',
	'OL42438986W',
]

# 2 - Unknown
PRESELECTED_UNKNOWN = [
	'OL44591210W',
	'OL44610687W',
	'OL44600448W',
	'OL42559250W',
]

PRESELECTED_WORK_IDS = set(PRESELECTED_NEGATIVE + PRESELECTED_POSITIVE + PRESELECTED_UNKNOWN)

rows = []
for file_path in sorted(DATA_FILE_PATH.iterdir()):
	if file_path.suffix.lower() != '.json' or file_path.stem not in PRESELECTED_WORK_IDS:
		continue

	with file_path.open(encoding='utf-8') as json_file:
		row = json.load(json_file)

	if not isinstance(row, dict):
		raise ValueError(f'Expected a JSON object in {file_path}')

	rows.append(row)

with OUTPUT_FILE_PATH.open('w', encoding='utf-8', newline='\n') as jsonl_file:
	for row in rows:
		row_without_source_dumps = {
			key: value for key, value in row.items() if key != 'source_dumps'
		}
		jsonl_file.write(json.dumps(row_without_source_dumps, ensure_ascii=False) + '\n')

print(f'Wrote {len(rows)} rows to {OUTPUT_FILE_PATH}')
