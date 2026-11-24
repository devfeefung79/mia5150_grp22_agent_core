# TODO: update
import json
import math
import statistics
from pathlib import Path
from typing import Any

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
GROUND_TRUTH_FILE = SCRIPT_DIR / 'ground_truth.csv'
BASELINE_RESULT_FILE = SCRIPT_DIR / 'trial_run_response.csv'
FULL_RESPONSE_FILE = SCRIPT_DIR / 'trial_run_response.jsonl'
EVALUATION_REPORT_FILE = SCRIPT_DIR / 'baseline_evaluation_report.txt'
CLASS_LABELS = [0, 1, 2]
TOKEN_FIELDS = (
	'prompt_tokens',
	'completion_tokens',
	'total_tokens',
	'thoughts_tokens',
)
TIMING_FIELDS = ('time_to_first_output_ms', 'time_to_completion_ms')


def load_csv_to_dataframe(file_path: Path) -> pd.DataFrame:
	dataframe = pd.read_csv(file_path, encoding='utf-8-sig')
	required_columns = {'work_id', 'label'}
	missing_columns = required_columns - set(dataframe.columns)
	if missing_columns:
		raise ValueError(
			f'{file_path} is missing required columns: {", ".join(sorted(missing_columns))}'
		)

	dataframe = dataframe[['work_id', 'label']].copy()
	if dataframe['work_id'].isna().any():
		raise ValueError(f'{file_path} contains an empty work_id')
	dataframe['work_id'] = dataframe['work_id'].astype(str).str.strip()
	if dataframe['work_id'].eq('').any():
		raise ValueError(f'{file_path} contains an empty work_id')
	if dataframe['work_id'].duplicated().any():
		duplicates = dataframe.loc[dataframe['work_id'].duplicated(keep=False), 'work_id'].unique()
		raise ValueError(f'{file_path} contains duplicate work_id values: {", ".join(duplicates)}')

	numeric_labels = pd.to_numeric(dataframe['label'], errors='raise')
	if not numeric_labels.isin(CLASS_LABELS).all():
		raise ValueError(
			f'{file_path} labels must be class IDs: {", ".join(map(str, CLASS_LABELS))}'
		)
	dataframe['label'] = numeric_labels.astype(int)
	return dataframe


def compute_classification_metrics(actual: pd.Series, predicted: pd.Series) -> list[str]:
	confusion = pd.crosstab(actual, predicted).reindex(
		index=CLASS_LABELS, columns=CLASS_LABELS, fill_value=0
	)
	report_lines = ['Per-class metrics:']
	f1_scores = []
	for label in CLASS_LABELS:
		true_positives = int(confusion.loc[label, label])
		predicted_count = int(confusion[label].sum())
		actual_count = int(confusion.loc[label].sum())
		precision = true_positives / predicted_count if predicted_count else 0.0
		recall = true_positives / actual_count if actual_count else 0.0
		f1_score = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
		f1_scores.append(f1_score)
		report_lines.append(
			f'  Class {label}: precision={precision:.4f}, '
			f'recall={recall:.4f}, F1-score={f1_score:.4f}'
		)

	report_lines.extend(
		[
			'',
			f'Macro-F1: {sum(f1_scores) / len(CLASS_LABELS):.4f}',
			'',
			'Confusion matrix (rows=actual, columns=predicted):',
			confusion.to_string(),
		]
	)
	return report_lines


def extract_usage_and_timing_metrics(
	jsonl_file: Path,
) -> tuple[int, dict[str, list[int | float]]]:
	fields = TOKEN_FIELDS + TIMING_FIELDS
	values: dict[str, list[int | float]] = {field: [] for field in fields}
	response_count = 0

	with jsonl_file.open(encoding='utf-8') as input_file:
		for line_number, line in enumerate(input_file, start=1):
			if not line.strip():
				continue
			try:
				response: Any = json.loads(line)
			except json.JSONDecodeError as error:
				raise ValueError(
					f'Invalid JSON in {jsonl_file} on line {line_number}: {error}'
				) from error
			if not isinstance(response, dict):
				raise ValueError(f'Expected a JSON object in {jsonl_file} on line {line_number}')

			response_count += 1
			for container_name, metric_fields in (
				('usage', TOKEN_FIELDS),
				('metrics', TIMING_FIELDS),
			):
				container = response.get(container_name)
				if container is None:
					continue
				if not isinstance(container, dict):
					raise ValueError(
						f"Expected '{container_name}' to be an object or null "
						f'in {jsonl_file} on line {line_number}'
					)

				for field in metric_fields:
					value = container.get(field)
					if value is None:
						continue
					if (
						isinstance(value, bool)
						or not isinstance(value, (int, float))
						or not math.isfinite(value)
					):
						raise ValueError(
							f"Expected '{container_name}.{field}' to be a finite "
							f'number or null in {jsonl_file} on line {line_number}'
						)
					values[field].append(value)

	return response_count, values


def format_usage_and_timing_metrics(
	response_count: int, values: dict[str, list[int | float]]
) -> list[str]:
	report_lines = [
		'Token usage and timing metrics:',
		f'  Responses in JSONL: {response_count}',
	]

	for field in TOKEN_FIELDS:
		field_values = values[field]
		if field_values:
			report_lines.append(
				f'  {field}: total={sum(field_values):g}, '
				f'average={statistics.mean(field_values):.2f} '
				f'(n={len(field_values)})'
			)
		else:
			report_lines.append(f'  {field}: no values')

	for field in TIMING_FIELDS:
		field_values = values[field]
		if field_values:
			report_lines.append(
				f'  {field}: average={statistics.mean(field_values):.2f} ms, '
				f'median={statistics.median(field_values):.2f} ms, '
				f'min={min(field_values):.2f} ms, '
				f'max={max(field_values):.2f} ms '
				f'(n={len(field_values)})'
			)
		else:
			report_lines.append(f'  {field}: no values')

	return report_lines


def main() -> None:
	ground_truth = load_csv_to_dataframe(GROUND_TRUTH_FILE).rename(columns={'label': 'actual'})
	baseline_result = load_csv_to_dataframe(BASELINE_RESULT_FILE).rename(
		columns={'label': 'predicted'}
	)

	comparison = ground_truth.merge(baseline_result, on='work_id', how='outer', indicator=True)
	matched = comparison.loc[comparison['_merge'] == 'both']
	missing_predictions = int((comparison['_merge'] == 'left_only').sum())
	unknown_predictions = int((comparison['_merge'] == 'right_only').sum())
	if matched.empty:
		raise ValueError('No work_id values match between the CSV files')

	report_lines = [
		f'Matched records: {len(matched)}',
		f'Ground-truth records without predictions: {missing_predictions}',
		f'Predictions without ground truth: {unknown_predictions}',
		'',
	]
	report_lines.extend(compute_classification_metrics(matched['actual'], matched['predicted']))
	report_lines.append('')
	response_count, usage_and_timing = extract_usage_and_timing_metrics(FULL_RESPONSE_FILE)
	report_lines.extend(format_usage_and_timing_metrics(response_count, usage_and_timing))

	report = '\n'.join(report_lines)
	EVALUATION_REPORT_FILE.write_text(report + '\n', encoding='utf-8')
	print(report)
	print(f'\nSaved evaluation report to {EVALUATION_REPORT_FILE}')


if __name__ == '__main__':
	main()
