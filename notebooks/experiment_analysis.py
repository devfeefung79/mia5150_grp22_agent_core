"""Shared loaders and metrics for the GLM and Claude experiment notebooks."""

import json
from pathlib import Path
from typing import Any

import pandas as pd

MODEL_DIRS = {'glm': 'glm', 'claude': 'claude-haiku'}
RESULT_FILES = {
	('full', 'baseline'): 'full/baseline.jsonl',
	('full', 'agent_all'): 'full/agent_all.jsonl',
	('full', 'agent_web'): 'full/agent_web.jsonl',
	('simplified', 'baseline'): 'simplified/baseline.jsonl',
	('simplified', 'agent_all'): 'simplified/agent_all.jsonl',
	('simplified', 'agent_web'): 'simplified/agent_web.jsonl',
}
CONFIG_LABELS = {
	('full', 'baseline'): 'Full / baseline',
	('full', 'agent_all'): 'Full / agent (all tools)',
	('simplified', 'baseline'): 'Simplified / baseline',
	('simplified', 'agent_all'): 'Simplified / agent (all tools)',
	('full', 'agent_web'): 'Full / agent: web',
	('simplified', 'agent_web'): 'Simplified / agent: web',
}
CONFIG_ORDER = list(CONFIG_LABELS)
LABEL_NAMES = {0: 'Likely legitimate', 1: 'Likely illegitimate', 2: 'Unknown'}
LABELS = tuple(LABEL_NAMES)


def find_project_dir(start: Path | None = None) -> Path:
	start = start or Path.cwd()
	for candidate in (start, *start.parents):
		if (candidate / 'data' / 'experiments').is_dir():
			return candidate
	raise FileNotFoundError('Could not locate the repository data/experiments directory.')


def read_jsonl(path: Path) -> list[dict[str, Any]]:
	rows = []
	with path.open(encoding='utf-8') as file:
		for line_number, line in enumerate(file, start=1):
			if not line.strip():
				continue
			try:
				row = json.loads(line)
			except json.JSONDecodeError as error:
				raise ValueError(f'Invalid JSON in {path} on line {line_number}') from error
			if not isinstance(row, dict):
				raise TypeError(f'Expected a JSON object in {path} on line {line_number}')
			rows.append(row)
	if not rows:
		raise ValueError(f'No result records found in {path}')
	return rows


def _number(*values: Any) -> float | int | None:
	for value in values:
		if isinstance(value, (int, float)) and not isinstance(value, bool):
			return value
	return None


def _contains_error(value: Any) -> bool:
	if isinstance(value, dict):
		if value.get('error'):
			return True
		return any(_contains_error(item) for item in value.values())
	if isinstance(value, list):
		return any(_contains_error(item) for item in value)
	if isinstance(value, str):
		if 'search failed' in value.casefold():
			return True
		try:
			decoded = json.loads(value)
		except json.JSONDecodeError:
			return False
		return _contains_error(decoded)
	return False


def load_model_results(
	model: str, split: str = 'dev', project_dir: Path | None = None
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
	if model not in MODEL_DIRS:
		raise ValueError(f'Unsupported model key {model!r}; choose one of {tuple(MODEL_DIRS)}')
	project_dir = project_dir or find_project_dir()
	model_dir = project_dir / 'data' / 'experiments' / MODEL_DIRS[model] / split
	truth_path = project_dir / 'data' / f'{split}_ground_truth.csv'
	if not truth_path.is_file():
		raise FileNotFoundError(f'Ground-truth file not found: {truth_path}')

	truth = pd.read_csv(truth_path)
	if not {'work_id', 'label'}.issubset(truth.columns):
		raise ValueError(f'{truth_path} must contain work_id and label columns')
	if truth['work_id'].duplicated().any():
		raise ValueError(f'{truth_path} contains duplicate work_id values')
	if not truth['label'].isin(LABELS).all():
		raise ValueError(f'{truth_path} contains labels outside {LABELS}')

	result_rows = []
	tool_rows = []
	for (input_set, system), relative_path in RESULT_FILES.items():
		path = model_dir / relative_path
		if not path.is_file():
			raise FileNotFoundError(f'Missing expected result file: {path}')
		raw_rows = read_jsonl(path)
		seen = set()
		for row in raw_rows:
			work_id = row.get('work_id')
			iteration = row.get('iteration', 1)
			if not isinstance(work_id, str) or not work_id:
				raise ValueError(f'Invalid work_id in {path}')
			if isinstance(iteration, bool) or not isinstance(iteration, int) or iteration < 1:
				raise ValueError(f'Invalid iteration for {work_id} in {path}')
			identity = (work_id, iteration)
			if identity in seen:
				raise ValueError(f'Duplicate work_id/iteration {identity} in {path}')
			seen.add(identity)

			response = row.get('response')
			if not isinstance(response, dict):
				raise TypeError(f'Missing response object for {identity} in {path}')
			result = response.get('result')
			if not isinstance(result, dict):
				raise TypeError(f'Missing result object for {identity} in {path}')
			predicted = row.get('label')
			valid = row.get('valid')
			if isinstance(predicted, bool) or predicted not in LABELS:
				raise ValueError(f'Invalid label for {identity} in {path}')
			if not isinstance(valid, bool):
				raise TypeError(f'Invalid valid flag for {identity} in {path}')

			metrics = response.get('metrics')
			metrics = metrics if isinstance(metrics, dict) else {}
			usage = response.get('usage')
			usage = usage if isinstance(usage, dict) else {}
			run_config = response.get('run_config')
			run_config = run_config if isinstance(run_config, dict) else {}
			enabled = metrics.get('enabled_tools') or run_config.get('tools') or []
			enabled = set(enabled) if isinstance(enabled, list) else set()
			trace = response.get('tool_trace')
			trace = trace if isinstance(trace, list) else []
			calls = [
				call
				for call in trace
				if isinstance(call, dict)
				and isinstance(call.get('name'), str)
				and (call['name'] in enabled if enabled else call['name'].startswith('search_'))
			]
			for call in calls:
				tool_rows.append(
					{
						'model_key': model,
						'input_set': input_set,
						'system': system,
						'work_id': work_id,
						'iteration': iteration,
						'tool': call['name'],
						'status_failed': call.get('ok') is False,
						'output_error': _contains_error(call.get('output')),
					}
				)

			input_tokens = _number(
				metrics.get('input_tokens'), usage.get('input_tokens'), usage.get('prompt_tokens')
			)
			output_tokens = _number(
				metrics.get('output_tokens'),
				usage.get('output_tokens'),
				usage.get('completion_tokens'),
			)
			total_tokens = _number(
				metrics.get('total_tokens'),
				usage.get('total_tokens'),
				(
					input_tokens + output_tokens
					if input_tokens is not None and output_tokens is not None
					else None
				),
			)
			latency_ms = _number(
				metrics.get('time_to_completion_ms'),
				response.get('metrics', {}).get('time_to_completion_ms')
				if isinstance(response.get('metrics'), dict)
				else None,
			)
			result_rows.append(
				{
					'model_key': model,
					'input_set': input_set,
					'system': system,
					'work_id': work_id,
					'iteration': iteration,
					'predicted_label': predicted,
					'valid': valid,
					'provider': row.get('provider', run_config.get('provider', 'unknown')),
					'model': run_config.get('model', 'unknown'),
					'latency_seconds': latency_ms / 1000 if latency_ms is not None else None,
					'input_tokens': input_tokens,
					'output_tokens': output_tokens,
					'total_tokens': total_tokens,
					'tool_calls': len(calls),
					'budget_exhausted': metrics.get('budget_exhausted') is True,
					'confidence': result.get('confidence_score'),
				}
			)

	results = pd.DataFrame(result_rows).merge(
		truth.rename(columns={'label': 'true_label'}),
		on='work_id',
		how='left',
		validate='many_to_one',
	)
	if results['true_label'].isna().any():
		unknown = sorted(results.loc[results['true_label'].isna(), 'work_id'].unique())
		raise ValueError(f'Result work_ids absent from {truth_path}: {unknown}')
	results['correct'] = results['predicted_label'].eq(results['true_label']) & results['valid']
	expected_ids = set(truth['work_id'])
	coverage = results.groupby(['input_set', 'system', 'iteration'])['work_id'].agg(set)
	incomplete = {
		key: sorted(expected_ids - ids) for key, ids in coverage.items() if ids != expected_ids
	}
	if incomplete:
		raise ValueError(f'Incomplete result configurations: {incomplete}')
	return results, pd.DataFrame(tool_rows), truth


def _macro_f1(actual: pd.Series, predicted: pd.Series) -> float:
	scores = []
	for label in LABELS:
		true_positive = int(((actual == label) & (predicted == label)).sum())
		predicted_count = int((predicted == label).sum())
		actual_count = int((actual == label).sum())
		precision = true_positive / predicted_count if predicted_count else 0.0
		recall = true_positive / actual_count if actual_count else 0.0
		scores.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
	return sum(scores) / len(scores)


def summarize_results(results: pd.DataFrame) -> pd.DataFrame:
	rows = []
	group_cols = ['model_key', 'input_set', 'system', 'iteration']
	for key, group in results.groupby(group_cols, sort=True):
		valid = group[group['valid']]
		rows.append(
			{
				**dict(zip(group_cols, key, strict=True)),
				'records': len(group),
				'valid_records': len(valid),
				'valid_rate': group['valid'].mean(),
				'accuracy': valid['correct'].mean() if len(valid) else float('nan'),
				'macro_f1': (
					_macro_f1(valid['true_label'], valid['predicted_label'])
					if len(valid)
					else float('nan')
				),
				'median_latency_seconds': group['latency_seconds'].median(),
				'median_total_tokens': group['total_tokens'].median(),
				'mean_tool_calls': group['tool_calls'].mean(),
				'total_tool_calls': int(group['tool_calls'].sum()),
				'budget_exhausted': int(group['budget_exhausted'].sum()),
			}
		)
	return pd.DataFrame(rows)


def summarize_iterations(summary: pd.DataFrame) -> pd.DataFrame:
	grouped = summary.groupby(['input_set', 'system'], as_index=False).agg(
		iterations=('iteration', 'nunique'),
		accuracy_mean=('accuracy', 'mean'),
		accuracy_min=('accuracy', 'min'),
		accuracy_max=('accuracy', 'max'),
		macro_f1_mean=('macro_f1', 'mean'),
		macro_f1_min=('macro_f1', 'min'),
		macro_f1_max=('macro_f1', 'max'),
		valid_rate_mean=('valid_rate', 'mean'),
		median_latency_seconds=('median_latency_seconds', 'mean'),
		median_total_tokens=('median_total_tokens', 'mean'),
		mean_tool_calls=('mean_tool_calls', 'mean'),
	)
	grouped['configuration'] = [
		CONFIG_LABELS[(input_set, system)]
		for input_set, system in zip(grouped['input_set'], grouped['system'], strict=True)
	]
	order = {key: index for index, key in enumerate(CONFIG_ORDER)}
	grouped['_order'] = [
		order[(input_set, system)]
		for input_set, system in zip(grouped['input_set'], grouped['system'], strict=True)
	]
	return grouped.sort_values('_order').drop(columns='_order').reset_index(drop=True)


def per_class_metrics(results: pd.DataFrame) -> pd.DataFrame:
	valid = results[results['valid']]
	rows = []
	group_cols = ['model_key', 'input_set', 'system', 'iteration']
	for key, group in valid.groupby(group_cols, sort=True):
		for label, name in LABEL_NAMES.items():
			true_positive = int(
				((group['true_label'] == label) & (group['predicted_label'] == label)).sum()
			)
			predicted_count = int((group['predicted_label'] == label).sum())
			support = int((group['true_label'] == label).sum())
			precision = true_positive / predicted_count if predicted_count else 0.0
			recall = true_positive / support if support else 0.0
			f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
			rows.append(
				{
					**dict(zip(group_cols, key, strict=True)),
					'label': label,
					'class': name,
					'support': support,
					'precision': precision,
					'recall': recall,
					'f1': f1,
				}
			)
	return pd.DataFrame(rows)


def iteration_stability(results: pd.DataFrame) -> pd.DataFrame:
	rows = []
	group_cols = ['model_key', 'input_set', 'system', 'work_id']
	for key, group in results.groupby(group_cols, sort=True):
		valid = group[group['valid']].sort_values('iteration')
		labels = valid['predicted_label'].astype(int).tolist()
		majority = int(valid['predicted_label'].mode().min()) if labels else None
		rows.append(
			{
				**dict(zip(group_cols, key, strict=True)),
				'true_label': int(group['true_label'].iloc[0]),
				'valid_iterations': len(valid),
				'iteration_labels': ','.join(map(str, labels)),
				'unique_labels': len(set(labels)),
				'stable_across_valid_iterations': len(set(labels)) == 1 if labels else None,
				'majority_label': majority,
				'majority_correct': (
					majority == int(group['true_label'].iloc[0]) if majority is not None else None
				),
			}
		)
	return pd.DataFrame(rows)


def summarize_tools(tool_calls: pd.DataFrame) -> pd.DataFrame:
	columns = [
		'model_key',
		'input_set',
		'system',
		'iteration',
		'tool',
		'calls',
		'failed_status',
		'output_errors',
		'output_error_rate',
	]
	if tool_calls.empty:
		return pd.DataFrame(columns=columns)
	grouped = tool_calls.groupby(
		['model_key', 'input_set', 'system', 'iteration', 'tool'], as_index=False
	).agg(
		calls=('tool', 'size'),
		failed_status=('status_failed', 'sum'),
		output_errors=('output_error', 'sum'),
	)
	grouped['output_error_rate'] = grouped['output_errors'] / grouped['calls']
	return grouped[columns]


def compare_models(glm: pd.DataFrame, claude: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
	keys = ['input_set', 'system', 'work_id', 'iteration']
	glm = (
		glm.drop(columns='model_key')
		.add_prefix('glm_')
		.rename(columns={f'glm_{key}': key for key in keys})
	)
	claude = (
		claude.drop(columns='model_key')
		.add_prefix('claude_')
		.rename(columns={f'claude_{key}': key for key in keys})
	)
	paired = glm.merge(
		claude,
		on=keys,
		how='outer',
		indicator=True,
		validate='one_to_one',
	)
	if not paired['_merge'].eq('both').all():
		unmatched = paired.loc[paired['_merge'] != 'both', keys + ['_merge']]
		raise ValueError(
			f'Model result rows are not fully paired:\n{unmatched.to_string(index=False)}'
		)
	paired = paired.drop(columns='_merge')
	if not paired['glm_true_label'].eq(paired['claude_true_label']).all():
		raise ValueError('The models do not have matching ground-truth labels for paired cases')
	paired['prediction_agrees'] = paired['glm_predicted_label'].eq(paired['claude_predicted_label'])
	paired['glm_only_correct'] = paired['glm_correct'] & ~paired['claude_correct']
	paired['claude_only_correct'] = paired['claude_correct'] & ~paired['glm_correct']

	summary_rows = []
	group_cols = ['input_set', 'system', 'iteration']
	for key, group in paired.groupby(group_cols, sort=True):
		glm_valid = group[group['glm_valid']]
		claude_valid = group[group['claude_valid']]
		common_valid = group[group['glm_valid'] & group['claude_valid']]
		summary_rows.append(
			{
				**dict(zip(group_cols, key, strict=True)),
				'paired_cases': len(group),
				'prediction_agreement': group['prediction_agrees'].mean(),
				'glm_valid_rate': group['glm_valid'].mean(),
				'claude_valid_rate': group['claude_valid'].mean(),
				'glm_accuracy': (
					glm_valid['glm_correct'].mean() if len(glm_valid) else float('nan')
				),
				'claude_accuracy': (
					claude_valid['claude_correct'].mean() if len(claude_valid) else float('nan')
				),
				'common_valid_cases': len(common_valid),
				'glm_paired_accuracy': (
					common_valid['glm_correct'].mean() if len(common_valid) else float('nan')
				),
				'claude_paired_accuracy': (
					common_valid['claude_correct'].mean() if len(common_valid) else float('nan')
				),
				'glm_paired_macro_f1': (
					_macro_f1(common_valid['glm_true_label'], common_valid['glm_predicted_label'])
					if len(common_valid)
					else float('nan')
				),
				'claude_paired_macro_f1': (
					_macro_f1(
						common_valid['claude_true_label'], common_valid['claude_predicted_label']
					)
					if len(common_valid)
					else float('nan')
				),
				'accuracy_delta_claude_minus_glm': (
					common_valid['claude_correct'].mean() - common_valid['glm_correct'].mean()
					if len(common_valid)
					else float('nan')
				),
				'glm_only_correct': int(group['glm_only_correct'].sum()),
				'claude_only_correct': int(group['claude_only_correct'].sum()),
				'both_correct': int((group['glm_correct'] & group['claude_correct']).sum()),
				'both_incorrect_or_invalid': int(
					(~group['glm_correct'] & ~group['claude_correct']).sum()
				),
				'glm_median_latency_seconds': group['glm_latency_seconds'].median(),
				'claude_median_latency_seconds': group['claude_latency_seconds'].median(),
				'glm_median_tokens': group['glm_total_tokens'].median(),
				'claude_median_tokens': group['claude_total_tokens'].median(),
				'glm_mean_tool_calls': group['glm_tool_calls'].mean(),
				'claude_mean_tool_calls': group['claude_tool_calls'].mean(),
			}
		)
	return paired, pd.DataFrame(summary_rows)
