import argparse
import csv
import json
import math
import re
import statistics
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
GROUND_TRUTH_FILE = PROJECT_DIR / 'data' / 'test_ground_truth.csv'
RESULTS_DIR = PROJECT_DIR / 'data' / 'experiments'
CLASS_LABELS = (0, 1, 2)
TOOL_FAILURE_THRESHOLD = 0.05


def load_csv(file_path: Path) -> dict[str, int]:
	with file_path.open(encoding='utf-8-sig', newline='') as file:
		reader = csv.DictReader(file)
		if not reader.fieldnames or not {'work_id', 'label'}.issubset(reader.fieldnames):
			raise ValueError(f"{file_path} must contain 'work_id' and 'label' columns")
		records = {}
		for line_number, row in enumerate(reader, start=2):
			work_id = (row.get('work_id') or '').strip()
			if not work_id:
				raise ValueError(f'{file_path} contains an empty work_id on line {line_number}')
			if work_id in records:
				raise ValueError(f'{file_path} contains duplicate work_id {work_id!r}')
			try:
				label = int(row['label'])
			except (TypeError, ValueError) as error:
				raise ValueError(
					f'{file_path} contains an invalid label on line {line_number}'
				) from error
			if label not in CLASS_LABELS:
				raise ValueError(
					f'{file_path} labels must be class IDs: {", ".join(map(str, CLASS_LABELS))}'
				)
			records[work_id] = label
	return records


def load_results(file_path: Path) -> dict[str, dict[str, Any]]:
	records = {}
	with file_path.open(encoding='utf-8') as file:
		for line_number, line in enumerate(file, start=1):
			if not line.strip():
				continue
			try:
				record: Any = json.loads(line)
			except json.JSONDecodeError as error:
				raise ValueError(f'Invalid JSON in {file_path} on line {line_number}') from error
			if not isinstance(record, dict):
				raise ValueError(f'Expected an object in {file_path} on line {line_number}')
			work_id = record.get('work_id')
			label = record.get('label')
			if not isinstance(work_id, str) or not work_id.strip():
				raise ValueError(f"Expected a non-empty 'work_id' on line {line_number}")
			if work_id in records:
				raise ValueError(f'{file_path} contains duplicate work_id {work_id!r}')
			if isinstance(label, bool) or not isinstance(label, int) or label not in CLASS_LABELS:
				raise ValueError(f'Invalid class label in {file_path} on line {line_number}')
			if not isinstance(record.get('valid'), bool):
				raise ValueError(f"Expected a boolean 'valid' field on line {line_number}")
			records[work_id] = record
	return records


def classification_metrics(actual: list[int], predicted: list[int]) -> list[str]:
	return _classification_metrics(actual, predicted, [True] * len(actual))


def _classification_metrics(
	actual: list[int], predicted: list[int], valid: list[bool]
) -> list[str]:
	if not (len(actual) == len(predicted) == len(valid)):
		raise ValueError('Actual labels, predictions, and validity flags must have equal lengths')
	confusion = {
		actual_label: {
			predicted_label: sum(
				1
				for actual_value, predicted_value, is_valid in zip(
					actual, predicted, valid, strict=True
				)
				if is_valid and actual_value == actual_label and predicted_value == predicted_label
			)
			for predicted_label in CLASS_LABELS
		}
		for actual_label in CLASS_LABELS
	}
	f1_scores = []
	valid_count = sum(valid)
	lines = ['Per-class metrics:']
	for label in CLASS_LABELS:
		true_positives = confusion[label][label]
		predicted_count = sum(confusion[actual_label][label] for actual_label in CLASS_LABELS)
		actual_count = sum(actual_value == label for actual_value in actual)
		precision = true_positives / predicted_count if predicted_count else 0.0
		recall = true_positives / actual_count if actual_count else 0.0
		f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
		f1_scores.append(f1)
		lines.append(
			f'  Class {label}: precision={precision:.4f}, recall={recall:.4f}, F1-score={f1:.4f}'
		)

	lines.extend(
		[
			f'Accuracy: {sum(confusion[label][label] for label in CLASS_LABELS) / len(actual):.4f}',
			f'Macro-F1: {statistics.mean(f1_scores):.4f}',
			'',
			'Confusion matrix (rows=actual, columns=predicted):',
			'       ' + ' '.join(f'{label:>6}' for label in CLASS_LABELS),
		]
	)
	lines.extend(
		f'{actual_label:>6} '
		+ ' '.join(
			f'{confusion[actual_label][predicted_label]:>6}' for predicted_label in CLASS_LABELS
		)
		for actual_label in CLASS_LABELS
	)
	if valid_count == 0:
		lines.insert(1, 'No valid responses contributed predictions.')
	return lines


def _contains_embedded_error(value: Any) -> bool:
	"""Detect error text in tool output, including error objects encoded as JSON strings."""
	if isinstance(value, dict):
		if any(
			key.casefold() in {'error', 'errors', 'exception'} and item
			for key, item in value.items()
		):
			return True
		return any(_contains_embedded_error(item) for item in value.values())
	if isinstance(value, list):
		return any(_contains_embedded_error(item) for item in value)
	if isinstance(value, str):
		try:
			decoded = json.loads(value)
		except json.JSONDecodeError:
			return bool(
				re.search(r'\b(?:error|exception|failed|failure|timeout)\b', value, re.IGNORECASE)
			)
		return _contains_embedded_error(decoded)
	return False


def tool_failure_diagnostics(
	records: dict[str, dict[str, Any]],
) -> tuple[list[str], bool]:
	"""Report tool output errors and whether any enabled tool exceeds the error threshold."""
	by_tool: dict[str, dict[str, int]] = {}
	failed_searches = 0
	for record in records.values():
		response = record.get('response')
		if not isinstance(response, dict):
			continue
		metrics = response.get('metrics')
		metrics = metrics if isinstance(metrics, dict) else {}
		run_config = response.get('run_config')
		run_config = run_config if isinstance(run_config, dict) else {}
		enabled = metrics.get('enabled_tools') or run_config.get('tools') or []
		enabled_tools = set(enabled) if isinstance(enabled, list) else set()
		trace = response.get('tool_trace')
		for call in trace if isinstance(trace, list) else []:
			if not isinstance(call, dict) or not isinstance(call.get('name'), str):
				continue
			name = call['name']
			if enabled_tools and name not in enabled_tools:
				continue
			if not enabled_tools and not name.startswith('search_'):
				continue
			tool = by_tool.setdefault(name, {'calls': 0, 'embedded_errors': 0})
			tool['calls'] += 1
			has_output_error = _contains_embedded_error(call.get('output'))
			tool['embedded_errors'] += int(has_output_error)
			if name.startswith('search_') and (call.get('ok') is False or has_output_error):
				failed_searches += 1

	lines = [
		'Tool-failure diagnostics:',
		f'  failed searches (failed status or embedded output error): {failed_searches}',
	]
	confounded = False
	if not by_tool:
		lines.append('  tool calls: none recorded')
	for name, counts in sorted(by_tool.items()):
		error_rate = counts['embedded_errors'] / counts['calls']
		confounded = confounded or error_rate > TOOL_FAILURE_THRESHOLD
		lines.append(
			f'  {name}: calls={counts["calls"]}, embedded errors={counts["embedded_errors"]}, '
			f'error rate={error_rate:.3f}'
		)
	lines.append(f'  tool_failure_confounded: {confounded}')
	return lines, confounded


def response_metrics(records: dict[str, dict[str, Any]]) -> list[str]:
	fields: dict[str, list[int | float]] = {
		'input_tokens': [],
		'output_tokens': [],
		'total_tokens': [],
		'thoughts_tokens': [],
		'time_to_first_output_ms': [],
		'time_to_completion_ms': [],
		'mcp_startup_ms': [],
		'llm_calls': [],
		'tool_calls': [],
	}
	budget_exhausted_count = 0
	for record in records.values():
		response = record.get('response')
		if not isinstance(response, dict):
			continue
		usage = response.get('usage')
		metrics = response.get('metrics')
		if not isinstance(usage, dict):
			usage = {}
		if not isinstance(metrics, dict):
			metrics = {}
		aliases = {
			'input_tokens': ('input_tokens', 'prompt_tokens'),
			'output_tokens': ('output_tokens', 'completion_tokens'),
			'total_tokens': ('total_tokens',),
			'thoughts_tokens': ('thoughts_tokens',),
			'time_to_first_output_ms': ('time_to_first_output_ms',),
			'time_to_completion_ms': ('time_to_completion_ms',),
			'mcp_startup_ms': ('mcp_startup_ms',),
			'llm_calls': ('llm_calls',),
			'tool_calls': ('tool_calls',),
		}
		for field, candidates in aliases.items():
			source = (
				metrics
				if field
				in {
					'time_to_first_output_ms',
					'time_to_completion_ms',
					'mcp_startup_ms',
					'llm_calls',
					'tool_calls',
				}
				else usage
			)
			for candidate in candidates:
				value = source.get(candidate)
				if (
					isinstance(value, (int, float))
					and not isinstance(value, bool)
					and math.isfinite(value)
				):
					fields[field].append(value)
					break
		if metrics.get('budget_exhausted') is True:
			budget_exhausted_count += 1

	lines = ['Usage and timing across completed responses:']
	for field, values in fields.items():
		if values:
			lines.append(
				f'  {field}: total={sum(values):g}, average={statistics.mean(values):.2f} '
				f'(n={len(values)})'
			)
		else:
			lines.append(f'  {field}: no values')
	lines.append(f'  budget_exhausted: {budget_exhausted_count}')
	return lines


def evaluate_experiment(
	system: str,
	ground_truth_file: Path,
	results_file: Path,
	report_file: Path,
) -> str:
	ground_truth = load_csv(ground_truth_file)
	predictions = load_results(results_file)
	providers = set()
	for record in predictions.values():
		provider = record.get('provider')
		providers.add(
			provider.strip() if isinstance(provider, str) and provider.strip() else 'unknown'
		)
	provider_label = ', '.join(sorted(providers)) if providers else 'unknown'
	matched_ids = sorted(ground_truth.keys() & predictions.keys())
	valid_ids = [work_id for work_id in matched_ids if predictions[work_id]['valid']]
	missing_predictions = ground_truth.keys() - predictions.keys()
	unknown_predictions = predictions.keys() - ground_truth.keys()
	invalid_completions = [work_id for work_id in matched_ids if not predictions[work_id]['valid']]
	tool_lines, tool_failure_confounded = tool_failure_diagnostics(predictions)

	lines = [
		f'Experiment: {system}',
		f'Provider: {provider_label}',
		f'Ground-truth records: {len(ground_truth)}',
		f'Completed responses: {len(predictions)}',
		f'Valid matched predictions: {len(valid_ids)}',
		f'Ground-truth records without predictions: {len(missing_predictions)}',
		f'Predictions without ground truth: {len(unknown_predictions)}',
		f'Invalid matched completions: {len(invalid_completions)}',
		*tool_lines,
	]
	if tool_failure_confounded:
		lines.append(
			'WARNING: This run is tool-failure-confounded and should be excluded from headline '
			'comparisons.'
		)
	if valid_ids:
		lines.append('')
		lines.extend(
			classification_metrics(
				[ground_truth[work_id] for work_id in valid_ids],
				[predictions[work_id]['label'] for work_id in valid_ids],
			)
		)
	else:
		lines.extend(['', 'Classification metrics unavailable: no valid matched predictions.'])
	if matched_ids:
		lines.extend(
			[
				'',
				'Classification metrics (invalid completions counted as wrong):',
				*_classification_metrics(
					[ground_truth[work_id] for work_id in matched_ids],
					[predictions[work_id]['label'] for work_id in matched_ids],
					[predictions[work_id]['valid'] for work_id in matched_ids],
				),
			]
		)
	lines.extend(['', *response_metrics(predictions)])
	report = '\n'.join(lines)
	report_file.parent.mkdir(parents=True, exist_ok=True)
	report_file.write_text(report + '\n', encoding='utf-8')
	print(report)
	print(f'\nSaved evaluation report to {report_file}')
	return report


def main(default_system: str = 'all') -> None:
	parser = argparse.ArgumentParser(
		description='Evaluate baseline and/or agent experiment results.'
	)
	parser.add_argument('--system', choices=('baseline', 'agent', 'all'), default=default_system)
	parser.add_argument('--ground-truth', type=Path, default=GROUND_TRUTH_FILE)
	parser.add_argument('--results', type=Path, help='Override the selected system result file.')
	parser.add_argument('--report', type=Path, help='Override the selected system report file.')
	args = parser.parse_args()

	systems = ('baseline', 'agent') if args.system == 'all' else (args.system,)
	if args.results and len(systems) != 1:
		parser.error('--results can only be used with --system baseline or --system agent')
	if args.report and len(systems) != 1:
		parser.error('--report can only be used with --system baseline or --system agent')
	for system in systems:
		results_file = args.results or RESULTS_DIR / f'{system}.jsonl'
		report_file = args.report or RESULTS_DIR / f'{system}_report.txt'
		evaluate_experiment(system, args.ground_truth, results_file, report_file)


if __name__ == '__main__':
	main()
