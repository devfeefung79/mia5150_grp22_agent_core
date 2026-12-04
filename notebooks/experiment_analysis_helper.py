"""Shared loaders and metrics for the GLM, Claude, and Gemini analysis notebooks."""

import hashlib
import json
import re
import warnings
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import beta, binomtest

MODEL_DIRS = {
	'glm': 'glm',
	'claude': 'claude-haiku',
	'gemini': 'gemini',
}
RESULT_FILES = {
	(split, system): f'{split}/{system}.jsonl'
	for split in ('full', 'simplified')
	for system in ('baseline', 'agent_all', 'agent_web')
}

GEMINI_RESULT_FILES = {
	('full', 'baseline'): 'full/baseline/rep1.jsonl',
	('full', 'agent_all'): 'full/agent_all/pilot3.jsonl',
	('simplified', 'baseline'): 'simplified/baseline/rep1.jsonl',
	('simplified', 'agent_all'): 'simplified/agent_all/pilot3.jsonl',
}

OPTIONAL_RESULT_FILES_BY_MODEL = {
	('full', 'agent_none'): 'full/agent_none.jsonl',
	('full', 'agent_web_ol'): 'full/agent_web_ol.jsonl',
	('full', 'agent_web_bookstores'): 'full/agent_web_bookstores.jsonl',
	('simplified', 'agent_none'): 'simplified/agent_none.jsonl',
	('simplified', 'agent_web_ol'): 'simplified/agent_web_ol.jsonl',
	('simplified', 'agent_web_bookstores'): 'simplified/agent_web_bookstores.jsonl',
}
OPTIONAL_RESULT_FILES = {
	'glm': OPTIONAL_RESULT_FILES_BY_MODEL,
	'claude': OPTIONAL_RESULT_FILES_BY_MODEL,
	'gemini': {
		('full', 'agent_none'): 'full/agent_none/rep1.jsonl',
		('full', 'agent_web'): 'full/agent_web/rep1.jsonl',
		('full', 'agent_web_ol'): 'full/agent_web_ol/rep1.jsonl',
		('full', 'agent_web_bookstores'): 'full/agent_web_bookstores/rep1.jsonl',
		('simplified', 'agent_none'): 'simplified/agent_none/rep1.jsonl',
		('simplified', 'agent_web'): 'simplified/agent_web/rep1.jsonl',
		('simplified', 'agent_web_ol'): 'simplified/agent_web_ol/rep1.jsonl',
		('simplified', 'agent_web_bookstores'): 'simplified/agent_web_bookstores/rep1.jsonl',
	},
}
MODEL_RESULT_FILES = {
	'glm': RESULT_FILES,
	'claude': RESULT_FILES,
	'gemini': GEMINI_RESULT_FILES,
}
CONFIG_LABELS = {
	('full', 'baseline'): 'Full / baseline',
	('full', 'agent_all'): 'Full / agent (all tools)',
	('simplified', 'baseline'): 'Simplified / baseline',
	('simplified', 'agent_all'): 'Simplified / agent (all tools)',
	('full', 'agent_web'): 'Full / agent: web',
	('simplified', 'agent_web'): 'Simplified / agent: web',
	('full', 'agent_none'): 'Full / agent: no tools',
	('full', 'agent_web_ol'): 'Full / agent: web + Open Library',
	('full', 'agent_web_bookstores'): 'Full / agent: web + bookstores',
	('simplified', 'agent_none'): 'Simplified / agent: no tools',
	('simplified', 'agent_web_ol'): 'Simplified / agent: web + Open Library',
	('simplified', 'agent_web_bookstores'): 'Simplified / agent: web + bookstores',
}
CONFIG_ORDER = list(CONFIG_LABELS)
LABEL_NAMES = {0: 'Likely legitimate', 1: 'Likely illegitimate', 2: 'Unknown'}
LABELS = tuple(LABEL_NAMES)
SELECTION_SPLIT = 'dev'
FINAL_SPLIT = 'test'
TOOL_FAILURE_THRESHOLD = 0.05


def assert_selection_on_dev(split: str) -> None:
	"""Reject model selection or ranking when the active split is not development data."""
	if split != SELECTION_SPLIT:
		raise ValueError(
			f'Model selection is restricted to {SELECTION_SPLIT!r}; '
			f'got {split!r}. Test-split ablations are exploratory/secondary.'
		)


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
		if any(
			key.casefold() in {'error', 'errors', 'exception'} and item
			for key, item in value.items()
		):
			return True
		return any(_contains_error(item) for item in value.values())
	if isinstance(value, list):
		return any(_contains_error(item) for item in value)
	if isinstance(value, str):
		try:
			decoded = json.loads(value)
		except json.JSONDecodeError:
			return bool(
				re.search(r'\b(?:error|exception|failed|failure|timeout)\b', value, re.IGNORECASE)
			)
		return _contains_error(decoded)
	return False


def load_model_results(
	model: str,
	split: str = 'dev',
	project_dir: Path | None = None,
	require_complete: bool = True,
	skip_missing: bool = False,
	include_optional: bool = False,
	result_paths: dict[tuple[str, str], Path] | None = None,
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
	result_files = dict(MODEL_RESULT_FILES[model])
	if include_optional:
		result_files.update(OPTIONAL_RESULT_FILES[model])
	if result_paths is not None:
		result_files = dict(result_paths)
	for (input_set, system), relative_path in result_files.items():
		path = (
			Path(relative_path)
			if result_paths is not None
			else model_dir / relative_path
		)
		if not path.is_file():
			if skip_missing:
				continue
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
					'max_steps': run_config.get('max_steps'),
					'temperature': run_config.get('temperature'),
					'prompt_version': run_config.get('prompt_version'),
					'enabled_tools': sorted(enabled),
					'git_commit': run_config.get('git_commit'),
					'latency_seconds': latency_ms / 1000 if latency_ms is not None else None,
					'input_tokens': input_tokens,
					'output_tokens': output_tokens,
					'total_tokens': total_tokens,
					'tool_calls': len(calls),
					'failed_searches': sum(
						call['name'].startswith('search_')
						and (call.get('ok') is False or _contains_error(call.get('output')))
						for call in calls
					),
					'budget_exhausted': metrics.get('budget_exhausted') is True,
					'confidence': result.get('confidence_score'),
				}
			)

	result_columns = [
		'model_key',
		'input_set',
		'system',
		'work_id',
		'iteration',
		'predicted_label',
		'valid',
		'provider',
		'model',
		'max_steps',
		'temperature',
		'prompt_version',
		'enabled_tools',
		'git_commit',
		'latency_seconds',
		'input_tokens',
		'output_tokens',
		'total_tokens',
		'tool_calls',
		'failed_searches',
		'budget_exhausted',
		'confidence',
	]
	results = pd.DataFrame(result_rows, columns=result_columns).merge(
		truth.rename(columns={'label': 'true_label'}),
		on='work_id',
		how='left',
		validate='many_to_one',
	)
	if results['true_label'].isna().any():
		unknown = sorted(results.loc[results['true_label'].isna(), 'work_id'].unique())
		raise ValueError(f'Result work_ids absent from {truth_path}: {unknown}')
	if results.empty:
		results['correct'] = pd.Series(dtype=bool)
		results['tool_failure_confounded'] = pd.Series(dtype=bool)
	else:
		results['correct'] = results['predicted_label'].eq(results['true_label']) & results['valid']
		quality = run_quality_diagnostics(results, pd.DataFrame(tool_rows))
		flag_columns = ['model_key', 'input_set', 'system', 'iteration', 'tool_failure_confounded']
		results = results.merge(
			quality[flag_columns],
			on=flag_columns[:-1],
			how='left',
			validate='many_to_one',
		)
		results['tool_failure_confounded'] = (
			results['tool_failure_confounded'].fillna(False).astype(bool)
		)
	expected_ids = set(truth['work_id'])
	coverage = results.groupby(['input_set', 'system', 'iteration'])['work_id'].agg(set)
	incomplete = {
		key: sorted(expected_ids - ids) for key, ids in coverage.items() if ids != expected_ids
	}
	if incomplete and require_complete:
		raise ValueError(f'Incomplete result configurations: {incomplete}')
	results.attrs['split'] = split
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


def _normalize_results_schema(results: pd.DataFrame) -> pd.DataFrame:
	"""Normalize the project and compact analysis-column spellings without renaming inputs."""
	aliases = {
		'work_id': ('workid',),
		'input_set': ('inputset',),
		'true_label': ('truelabel',),
		'predicted_label': ('predictedlabel',),
		'tool_calls': ('toolcalls',),
		'failed_searches': ('failedsearches',),
		'latency_seconds': ('completionseconds', 'completion_seconds'),
		'total_tokens': ('totaltokens',),
		'budget_exhausted': ('budgetexhausted',),
		'model_key': ('model',),
	}
	normalized = results.copy()
	lower_names = {str(column).casefold(): column for column in normalized.columns}
	for canonical, alternatives in aliases.items():
		if canonical not in normalized:
			match = next((lower_names[name] for name in alternatives if name in lower_names), None)
			if match is not None:
				normalized[canonical] = normalized[match]
	required = {
		'work_id',
		'input_set',
		'system',
		'iteration',
		'true_label',
		'predicted_label',
		'valid',
	}
	missing = required.difference(normalized.columns)
	if missing:
		raise ValueError(f'Results are missing required columns: {sorted(missing)}')
	if normalized[list(required)].isna().any().any():
		raise ValueError('Results contain missing values in required columns')
	if 'correct' not in normalized:
		normalized['correct'] = normalized['valid'] & normalized['predicted_label'].eq(
			normalized['true_label']
		)
	return normalized


def _prompt_version(project_dir: Path) -> str:
	"""Return a stable hash of files that define the shared book-classification prompts."""
	paths = [
		project_dir / 'app' / 'prompts' / name for name in ('book.py', 'agent.py', 'codebook.py')
	]
	digest = hashlib.sha256()
	for path in paths:
		if not path.is_file():
			raise FileNotFoundError(f'Prompt source file not found: {path}')
		digest.update(path.name.encode('utf-8'))
		digest.update(path.read_bytes())
	return f'sha256:{digest.hexdigest()}'


def frozen_config_hash(config_path: Path) -> str | None:
	"""Return a SHA-256 identifier for the frozen configuration, if it exists."""
	if not config_path.is_file():
		return None
	return hashlib.sha256(config_path.read_bytes()).hexdigest()


def ground_truth_case_count(split: str, project_dir: Path | None = None) -> int:
	"""Return a split's case count through the shared results/ground-truth loader."""
	_, _, truth = load_model_results(
		'glm',
		split,
		project_dir,
		require_complete=False,
		skip_missing=True,
	)
	return len(truth)


def additional_iteration_commands(
	model_key: str,
	input_set: str,
	system: str,
	split: str,
	existing_iterations: int,
) -> list[dict[str, Any]]:
	"""List, but never execute, CLI commands and run settings for missing repetitions."""
	providers = {'claude': 'anthropic', 'glm': 'opencode', 'gemini': 'google'}
	models = {
		'claude': 'claude-haiku-5-5',
		'glm': 'glm-5.3-flash',
		'gemini': 'gemini-3.5-flash-lite',
	}
	tools = {
		'baseline': [],
		'agent_none': [],
		'agent_no_tools': [],
		'agent_all': ['search_open_library', 'search_web', 'search_bookstores'],
		'agent_web': ['search_web'],
		'agent_web_ol': ['search_web', 'search_open_library'],
		'agent_web_bookstores': ['search_web', 'search_bookstores'],
	}
	if model_key not in providers or input_set not in {'full', 'simplified'} or system not in tools:
		raise ValueError('Unsupported model, input set, or system for iteration commands')
	if split not in {'dev', 'test'}:
		raise ValueError("split must be 'dev' or 'test'")
	if existing_iterations < 0:
		raise ValueError('existing_iterations cannot be negative')
	missing_iterations = max(3 - existing_iterations, 0)
	if missing_iterations == 0:
		return []
	model_dir = MODEL_DIRS[model_key]
	input_path = f'data/{input_set}_data_sets/{split}_set.jsonl'
	system_arg = 'baseline' if system == 'baseline' else 'agent'
	output_path = (
		f'data/experiments/{model_dir}/{split}/{input_set}/'
		f'{system}_additional_{existing_iterations + 1}.jsonl'
	)
	command = [
		'python',
		'scripts/run_experiment.py',
		'--system',
		system_arg,
		'--provider',
		providers[model_key],
		'--input',
		input_path,
		'--output',
		output_path,
		'--iteration',
		str(missing_iterations),
	]
	if model_key == 'glm':
		command.extend(['--opencode-model', models[model_key]])
	return [
		{
			'model_key': model_key,
			'model': models[model_key],
			'input_set': input_set,
			'system': system,
			'split': split,
			'additional_iterations': missing_iterations,
			'tool_set': tools[system],
			'command': ' '.join(command),
			'config_note': (
				'Configure the API service with the listed tool set, step limit, and temperature '
				'before running; this helper does not execute calls.'
			),
		}
	]


def _candidate_records(
	candidates: pd.DataFrame | Iterable[dict[str, Any] | tuple],
) -> list[dict[str, Any]]:
	"""Convert candidate rows or tuples into standard model/input/system specifications."""
	if isinstance(candidates, pd.DataFrame):
		records = candidates.to_dict('records')
	else:
		records = []
		for candidate in candidates:
			if isinstance(candidate, dict):
				records.append(dict(candidate))
			elif isinstance(candidate, tuple) and len(candidate) == 3:
				records.append(
					dict(zip(('model_key', 'input_set', 'system'), candidate, strict=True))
				)
			else:
				raise TypeError(
					'Candidates must be dictionaries or 3-item model/input/system tuples'
				)
	if not records:
		raise ValueError('At least one candidate setting is required')
	for record in records:
		for target, aliases in (
			('model_key', ('model',)),
			('input_set', ('inputset',)),
		):
			if target not in record:
				for alias in aliases:
					if alias in record:
						record[target] = record[alias]
						break
		missing = {'model_key', 'input_set', 'system'}.difference(record)
		if missing:
			raise ValueError(f'Candidate is missing setting fields: {sorted(missing)}')
	return records


def _majority_prediction(group: pd.DataFrame) -> int | None:
	"""Return the modal valid label, breaking ties in favor of the smaller class ID."""
	valid = group.loc[group['valid'], 'predicted_label']
	if valid.empty:
		return None
	return int(valid.mode().min())


def select_setting(
	results_dev: pd.DataFrame,
	candidates: pd.DataFrame | Iterable[dict[str, Any] | tuple],
	primary: str = 'macro_f1',
	*,
	baseline_system: str = 'baseline',
	output_dir: Path | None = None,
	frozen_config_path: Path | None = None,
) -> pd.DataFrame:
	"""Select a guarded setting from dev runs using a one-standard-error complexity rule.

	Candidates need at least three iterations; under-replicated entries are warned and
	excluded from selection. All candidates remain in the returned and saved table.
	"""
	if primary not in {'macro_f1', 'accuracy'}:
		raise ValueError("primary must be 'macro_f1' or 'accuracy'")
	data = _normalize_results_schema(results_dev)
	split = results_dev.attrs.get('split')
	if split is None and 'split' in data:
		split = data['split'].dropna().unique().tolist()
		if len(split) != 1:
			raise ValueError('Selection data must identify exactly one split')
		split = split[0]
	if split is not None:
		assert_selection_on_dev(str(split))
	else:
		warnings.warn(
			'Selection data has no split metadata; caller must verify it is development-only.',
			UserWarning,
			stacklevel=2,
		)
	specifications = _candidate_records(candidates)
	project_dir = find_project_dir()
	rows = []
	case_change_rows = []
	for specification in specifications:
		model_key = specification['model_key']
		input_set = specification['input_set']
		system = specification['system']
		candidate = data.loc[
			data['model_key'].eq(model_key)
			& data['input_set'].eq(input_set)
			& data['system'].eq(system)
		].copy()
		if candidate.empty:
			rows.append(
				{
					'model_key': model_key,
					'input_set': input_set,
					'system': system,
					'status': 'excluded',
					'exclusion_reason': 'no matching development results',
					'selected': False,
				}
			)
			continue

		iteration_metrics = []
		for iteration, group in candidate.groupby('iteration', sort=True):
			valid = group.loc[group['valid']]
			iteration_metrics.append(
				{
					'iteration': iteration,
					'macro_f1': _macro_f1(valid['true_label'], valid['predicted_label'])
					if not valid.empty
					else np.nan,
					'accuracy': valid['correct'].mean()
					if 'correct' in valid and not valid.empty
					else (
						valid['predicted_label'].eq(valid['true_label']).mean()
						if not valid.empty
						else np.nan
					),
				}
			)
		iteration_frame = pd.DataFrame(iteration_metrics)
		iterations = int(iteration_frame['iteration'].nunique())
		primary_mean = float(iteration_frame[primary].mean())
		primary_sd = float(iteration_frame[primary].std(ddof=1))
		primary_se = primary_sd / np.sqrt(iterations) if iterations > 1 else np.nan
		valid_rate = float(candidate['valid'].mean())
		failed_searches = (
			int(candidate['failed_searches'].sum()) if 'failed_searches' in candidate else 0
		)
		mean_tool_calls = (
			float(candidate['tool_calls'].mean()) if 'tool_calls' in candidate else 0.0
		)
		median_tokens = (
			float(candidate['total_tokens'].median()) if 'total_tokens' in candidate else np.nan
		)
		median_latency = (
			float(candidate['latency_seconds'].median())
			if 'latency_seconds' in candidate
			else np.nan
		)
		enabled_tool_sets = (
			candidate['enabled_tools'].dropna().tolist() if 'enabled_tools' in candidate else []
		)
		tool_count = len(
			{
				tool
				for values in enabled_tool_sets
				if isinstance(values, (list, tuple, set))
				for tool in values
			}
		)
		case_id = '::'.join(map(str, (model_key, input_set, system)))
		stability_values = []
		for work_id, case_group in candidate.groupby('work_id', sort=True):
			labels = case_group.loc[case_group['valid'], 'predicted_label']
			if labels.nunique() == 1 and len(labels) >= 2:
				stability_values.append(True)
			elif len(labels) >= 2:
				stability_values.append(False)
		stability_rate = float(np.mean(stability_values)) if stability_values else np.nan

		baseline = data.loc[
			data['model_key'].eq(model_key)
			& data['input_set'].eq(input_set)
			& data['system'].eq(baseline_system)
		].copy()
		candidate_misses = np.nan
		baseline_misses = np.nan
		change_counts = {'fixed': 0, 'unchanged': 0, 'broke': 0}
		if not baseline.empty:
			shared_iterations = sorted(set(candidate['iteration']) & set(baseline['iteration']))
			candidate_shared = candidate.loc[candidate['iteration'].isin(shared_iterations)]
			baseline_shared = baseline.loc[baseline['iteration'].isin(shared_iterations)]
			paired = candidate_shared.merge(
				baseline_shared,
				on=['work_id', 'iteration'],
				how='inner',
				suffixes=('_candidate', '_baseline'),
				validate='one_to_one',
			)
			if (
				not paired.empty
				and not paired['true_label_candidate'].eq(paired['true_label_baseline']).all()
			):
				raise ValueError(f'Candidate and baseline labels differ for {case_id}')
			if shared_iterations:
				paired['candidate_miss'] = (
					paired['true_label_candidate'].isin((1, 2))
					& paired['predicted_label_candidate'].eq(0)
					& paired['valid_candidate']
				)
				paired['baseline_miss'] = (
					paired['true_label_baseline'].isin((1, 2))
					& paired['predicted_label_baseline'].eq(0)
					& paired['valid_baseline']
				)
				candidate_misses = float(paired.groupby('iteration')['candidate_miss'].sum().mean())
				baseline_misses = float(paired.groupby('iteration')['baseline_miss'].sum().mean())
				majority_rows = []
				for work_id in sorted(set(candidate['work_id']) & set(baseline['work_id'])):
					candidate_label = _majority_prediction(
						candidate.loc[candidate['work_id'].eq(work_id)]
					)
					baseline_label = _majority_prediction(
						baseline.loc[baseline['work_id'].eq(work_id)]
					)
					actual = int(
						candidate.loc[candidate['work_id'].eq(work_id), 'true_label'].iloc[0]
					)
					candidate_correct = (
						candidate_label == actual if candidate_label is not None else False
					)
					baseline_correct = (
						baseline_label == actual if baseline_label is not None else False
					)
					change = (
						'fixed'
						if candidate_correct and not baseline_correct
						else 'broke'
						if baseline_correct and not candidate_correct
						else 'unchanged'
					)
					change_counts[change] += 1
					case_change_rows.append(
						{
							'candidate': case_id,
							'work_id': work_id,
							'baseline_majority_label': baseline_label,
							'candidate_majority_label': candidate_label,
							'change': change,
						}
					)
					majority_rows.append(change)

		reasons = []
		if iterations < 3:
			warnings.warn(
				f'{case_id} has {iterations} iteration(s); at least 3 are required for setting selection.',
				UserWarning,
				stacklevel=2,
			)
			reasons.append('fewer than 3 iterations')
		if valid_rate < 0.95:
			reasons.append('valid-completion rate below 0.95')
		if failed_searches != 0:
			reasons.append('one or more failed searches')
		if pd.isna(baseline_misses):
			reasons.append('matching baseline unavailable')
		elif candidate_misses > baseline_misses:
			reasons.append('missed-illegitimate count exceeds baseline')
		rows.append(
			{
				'candidate': case_id,
				'model_key': model_key,
				'input_set': input_set,
				'system': system,
				'iterations': iterations,
				'macro_f1_mean': float(iteration_frame['macro_f1'].mean()),
				'macro_f1_sd': float(iteration_frame['macro_f1'].std(ddof=1)),
				'macro_f1_se': float(iteration_frame['macro_f1'].std(ddof=1) / np.sqrt(iterations))
				if iterations > 1
				else np.nan,
				'accuracy_mean': float(iteration_frame['accuracy'].mean()),
				'accuracy_sd': float(iteration_frame['accuracy'].std(ddof=1)),
				'accuracy_se': float(iteration_frame['accuracy'].std(ddof=1) / np.sqrt(iterations))
				if iterations > 1
				else np.nan,
				'primary_metric': primary,
				'primary_mean': primary_mean,
				'primary_sd': primary_sd,
				'standard_error': primary_se,
				'valid_completion_rate': valid_rate,
				'failed_searches': failed_searches,
				'missed_illegitimate_count': candidate_misses,
				'baseline_missed_illegitimate_count': baseline_misses,
				'mean_tool_calls': mean_tool_calls,
				'tool_count': tool_count,
				'median_tokens': median_tokens,
				'median_latency_seconds': median_latency,
				'per_case_stability_rate': stability_rate,
				'fixed_cases': change_counts['fixed'],
				'unchanged_cases': change_counts['unchanged'],
				'broke_cases': change_counts['broke'],
				'status': 'excluded' if reasons else 'eligible',
				'exclusion_reason': '; '.join(reasons),
				'selected': False,
				'_candidate_order': len(rows),
			}
		)

	selection = pd.DataFrame(rows)
	eligible = selection.loc[selection['status'].eq('eligible')].copy()
	reason = 'No candidate passed the selection guardrails.'
	if not eligible.empty:
		best_index = eligible['primary_mean'].idxmax()
		best_mean = float(eligible.loc[best_index, 'primary_mean'])
		best_se = float(eligible.loc[best_index, 'standard_error'])
		cutoff = best_mean - best_se
		within_one_se = eligible.loc[eligible['primary_mean'] >= cutoff].copy()
		within_one_se = within_one_se.sort_values(
			['tool_count', 'median_tokens', 'primary_mean', '_candidate_order'],
			ascending=[True, True, False, True],
			na_position='last',
		)
		selected_index = within_one_se.index[0]
		selection.loc[selected_index, 'status'] = 'selected'
		selection.loc[selected_index, 'selected'] = True
		reason = (
			f'Selected {selection.loc[selected_index, "candidate"]} as the simplest candidate '
			f'within one standard error of best {primary} mean ({best_mean:.4f}; '
			f'one-SE threshold {cutoff:.4f}).'
		)
	selection['selection_reason'] = reason
	selection.attrs['case_changes'] = pd.DataFrame(case_change_rows)

	output_dir = output_dir or (project_dir / 'data' / 'experiments')
	output_dir.mkdir(parents=True, exist_ok=True)
	selection.to_csv(output_dir / 'dev_setting_selection.csv', index=False)
	pd.DataFrame(case_change_rows).to_csv(output_dir / 'dev_setting_case_changes.csv', index=False)
	config_path = frozen_config_path or (output_dir / 'frozen_config.json')
	selected_rows = selection.loc[selection['selected']]
	if selected_rows.empty:
		frozen = {
			'model': None,
			'inputset': None,
			'tool_set': None,
			'prompt_version': None,
			'step_limit': None,
			'temperature': None,
			'selection_split': SELECTION_SPLIT,
			'final_split': FINAL_SPLIT,
			'selected_candidate': None,
			'selection_reason': reason,
		}
	else:
		chosen = selected_rows.iloc[0]
		source = data.loc[
			data['model_key'].eq(chosen['model_key'])
			& data['input_set'].eq(chosen['input_set'])
			& data['system'].eq(chosen['system'])
		]
		tools = source['enabled_tools'].dropna().tolist() if 'enabled_tools' in source else []
		tool_set = sorted(
			{tool for values in tools if isinstance(values, (list, tuple, set)) for tool in values}
		)
		max_steps = (
			source['max_steps'].dropna().mode().iloc[0]
			if 'max_steps' in source and source['max_steps'].notna().any()
			else None
		)
		temperature = (
			source['temperature'].dropna().mode().iloc[0]
			if 'temperature' in source and source['temperature'].notna().any()
			else None
		)
		prompt_versions = (
			source['prompt_version'].dropna().unique().tolist()
			if 'prompt_version' in source
			else []
		)
		prompt_version = (
			str(prompt_versions[0]) if len(prompt_versions) == 1 else _prompt_version(project_dir)
		)
		final_config = {
			'model': str(source['model'].dropna().iloc[0])
			if 'model' in source and source['model'].notna().any()
			else str(chosen['model_key']),
			'inputset': str(chosen['input_set']),
			'tool_set': tool_set,
			'prompt_version': prompt_version,
			'step_limit': int(max_steps) if max_steps is not None else None,
			'temperature': float(temperature) if temperature is not None else None,
		}
		frozen = {
			**final_config,
			'selection_split': SELECTION_SPLIT,
			'final_split': FINAL_SPLIT,
			'selected_candidate': str(chosen['candidate']),
			'selection_reason': reason,
		}
	config_path.parent.mkdir(parents=True, exist_ok=True)
	config_path.write_text(json.dumps(frozen, indent=2) + '\n', encoding='utf-8')
	return selection.drop(columns=['_candidate_order'], errors='ignore')


def _holm_adjust(p_values: list[float]) -> list[float]:
	"""Apply Holm's step-down correction while preserving input order."""
	if not p_values:
		return []
	order = np.argsort(p_values)
	adjusted = np.empty(len(p_values), dtype=float)
	running_max = 0.0
	for rank, index in enumerate(order):
		running_max = max(running_max, (len(p_values) - rank) * p_values[index])
		adjusted[index] = min(running_max, 1.0)
	return adjusted.tolist()


def _bootstrap_row_indices(group: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
	"""Sample iterations and then cases within each selected iteration."""
	iteration_groups = [
		np.asarray(indices, dtype=int)
		for _, indices in group.groupby('iteration', sort=True).indices.items()
	]
	selected_groups = (
		rng.integers(0, len(iteration_groups), size=len(iteration_groups))
		if len(iteration_groups) > 1
		else np.zeros(1, dtype=int)
	)
	sampled = []
	for group_index in selected_groups:
		indices = iteration_groups[int(group_index)]
		sampled.append(rng.choice(indices, size=len(indices), replace=True))
	return np.concatenate(sampled)


def _paired_system_score(pairs: pd.DataFrame, system: str, metric: str, score_mode: str) -> float:
	"""Compute one system's score from paired rows using the requested validity rule."""
	valid = pairs[f'valid_{system}'].astype(bool)
	if score_mode == 'valid_only':
		pairs = pairs.loc[pairs['valid_baseline'] & pairs['valid_agent']]
		valid = pairs[f'valid_{system}'].astype(bool)
	elif score_mode != 'invalid_counted_wrong':
		raise ValueError("score_mode must be 'valid_only' or 'invalid_counted_wrong'")
	if pairs.empty:
		return np.nan
	actual = pairs[f'true_label_{system}']
	predicted = pairs[f'predicted_label_{system}']
	if metric == 'accuracy':
		correct = pairs[f'correct_{system}'].astype(bool) & valid
		return float(correct.mean())
	if metric == 'macro_f1':
		if score_mode == 'invalid_counted_wrong':
			group = pd.DataFrame(
				{
					'true_label': actual,
					'predicted_label': predicted,
					'valid': valid,
				}
			)
			return _macro_f1_invalid_wrong(group)
		return _macro_f1(actual, predicted)
	if metric == 'macro_f1_without_unknown':
		known = actual.isin((0, 1))
		actual = actual.loc[known]
		predicted = predicted.loc[known]
		scores = []
		for label in (0, 1):
			tp = int(((actual == label) & (predicted == label)).sum())
			predicted_count = int((predicted == label).sum())
			actual_count = int((actual == label).sum())
			precision = tp / predicted_count if predicted_count else 0.0
			recall = tp / actual_count if actual_count else 0.0
			scores.append(
				2 * precision * recall / (precision + recall) if precision + recall else 0.0
			)
		return float(np.mean(scores)) if scores else np.nan
	raise ValueError(f'Unsupported paired metric {metric!r}')


def _paired_bootstrap_ci(
	pairs: pd.DataFrame,
	agent_system: str,
	reference_system: str,
	metric: str,
	score_mode: str,
	n_resamples: int,
	seed: int,
) -> tuple[float, float]:
	"""Bootstrap a paired score difference by cases and, when repeated, iterations."""
	usable = pairs
	if score_mode == 'valid_only':
		usable = pairs.loc[pairs['valid_baseline'] & pairs['valid_agent']]
	if usable.empty:
		return np.nan, np.nan
	rng = np.random.default_rng(seed)
	deltas = np.empty(n_resamples, dtype=float)
	for index in range(n_resamples):
		sample = usable.iloc[_bootstrap_row_indices(usable, rng)]
		deltas[index] = _paired_system_score(
			sample, agent_system, metric, score_mode
		) - _paired_system_score(sample, reference_system, metric, score_mode)
	finite_deltas = deltas[np.isfinite(deltas)]
	if finite_deltas.size == 0:
		return np.nan, np.nan
	return tuple(np.quantile(finite_deltas, [0.025, 0.975]).tolist())


def _majority_predictions(group: pd.DataFrame, side: str) -> pd.DataFrame:
	"""Reduce repeated predictions to one deterministic, valid-majority prediction per case."""
	rows = []
	for work_id, case in group.groupby('work_id', sort=True):
		valid_predictions = case.loc[case[f'valid_{side}'], f'predicted_label_{side}']
		prediction = int(valid_predictions.mode().min()) if not valid_predictions.empty else None
		rows.append(
			{
				'work_id': work_id,
				'true_label': int(case[f'true_label_{side}'].iloc[0]),
				'predicted_label': prediction,
				'valid': prediction is not None,
			}
		)
	return pd.DataFrame(rows)


def _exact_interval(successes: int, total: int, confidence: float = 0.95) -> tuple[float, float]:
	"""Return a two-sided Clopper-Pearson interval for a binomial proportion."""
	if total <= 0:
		return np.nan, np.nan
	alpha = 1 - confidence
	lower = 0.0 if successes == 0 else float(beta.ppf(alpha / 2, successes, total - successes + 1))
	upper = (
		1.0
		if successes == total
		else float(beta.ppf(1 - alpha / 2, successes + 1, total - successes))
	)
	return lower, upper


def _binary_rollup(majority: pd.DataFrame, invalid_counted_wrong: bool) -> dict[str, float | int]:
	"""Summarize legitimate-pass versus illegitimate/unknown-flag behavior with exact CIs."""
	data = majority.copy()
	invalid = ~data['valid']
	if invalid_counted_wrong:
		data.loc[invalid & data['true_label'].eq(0), 'predicted_label'] = 1
		data.loc[invalid & data['true_label'].isin((1, 2)), 'predicted_label'] = 0
		data['valid'] = True
	else:
		data = data.loc[data['valid']]
	if data.empty:
		return {'cases': 0}
	actual_flag = data['true_label'].isin((1, 2))
	predicted_flag = data['predicted_label'].isin((1, 2))
	correct = actual_flag.eq(predicted_flag)
	flag_tp = int((actual_flag & predicted_flag).sum())
	flag_predicted = int(predicted_flag.sum())
	flag_support = int(actual_flag.sum())
	legitimate_support = int(data['true_label'].eq(0).sum())
	legitimate_false_alarms = int((data['true_label'].eq(0) & predicted_flag).sum())
	illegitimate_misses = int((actual_flag & ~predicted_flag).sum())
	metrics = {
		'binary_cases': len(data),
		'binary_accuracy': float(correct.mean()),
		'flag_precision': flag_tp / flag_predicted if flag_predicted else 0.0,
		'flag_recall': flag_tp / flag_support if flag_support else 0.0,
		'false_alarm_rate_legitimate': (
			legitimate_false_alarms / legitimate_support if legitimate_support else np.nan
		),
		'miss_rate_illegitimate_unknown': (
			illegitimate_misses / flag_support if flag_support else np.nan
		),
	}
	denominators = {
		'binary_accuracy': len(data),
		'flag_precision': flag_predicted,
		'flag_recall': flag_support,
		'false_alarm_rate_legitimate': legitimate_support,
		'miss_rate_illegitimate_unknown': flag_support,
	}
	numerators = {
		'binary_accuracy': int(correct.sum()),
		'flag_precision': flag_tp,
		'flag_recall': flag_tp,
		'false_alarm_rate_legitimate': legitimate_false_alarms,
		'miss_rate_illegitimate_unknown': illegitimate_misses,
	}
	for metric, successes in numerators.items():
		lower, upper = _exact_interval(successes, denominators[metric])
		metrics[f'{metric}_ci_lower'] = lower
		metrics[f'{metric}_ci_upper'] = upper
	return metrics


def paired_comparison_tables(
	results: pd.DataFrame,
	*,
	baseline_system: str = 'baseline',
	no_tools_systems: tuple[str, ...] = (
		'agent_none',
		'agent_no_tools',
		'agent: no tools',
		'agent no tools',
	),
	n_resamples: int = 10_000,
	seed: int = 20261201,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
	"""Build paired agent comparisons, per-class CIs, and exact binary-rollup intervals.

	The primary result is the valid-only Macro-F1 difference. Other metrics and
	invalid-as-wrong views are explicitly secondary or exploratory.
	"""
	if n_resamples < 1:
		raise ValueError('n_resamples must be positive')
	data = _normalize_results_schema(results)
	model_column = 'model_key' if 'model_key' in data else 'model'
	if model_column not in data:
		raise ValueError('Results need a model_key or model column for paired comparisons')
	if 'tool_failure_confounded' in data:
		data['tool_failure_confounded'] = data['tool_failure_confounded'].fillna(False).astype(bool)
	else:
		data['tool_failure_confounded'] = False
	no_tools = set(no_tools_systems)
	summary_rows = []
	class_rows = []
	binary_rows = []
	comparison_seed = 0
	for (model, input_set), model_group in data.groupby([model_column, 'input_set'], sort=True):
		systems = set(model_group['system'])
		agents = sorted(systems - {baseline_system} - no_tools)
		available_no_tools = sorted(systems & no_tools)
		for agent_system in agents:
			for reference_system in (
				baseline_system,
				*(available_no_tools or [no_tools_systems[0]]),
			):
				if reference_system == agent_system:
					continue
				comparison_seed += 1
				agent_all = model_group.loc[model_group['system'].eq(agent_system)]
				reference_all = model_group.loc[model_group['system'].eq(reference_system)]
				if agent_all.empty or reference_all.empty:
					summary_rows.append(
						{
							'model': model,
							'input_set': input_set,
							'agent_system': agent_system,
							'reference_system': reference_system,
							'status': 'not run',
							'primary_metric': 'delta Macro-F1',
							'analysis_role': 'PRIMARY comparison unavailable',
						}
					)
					continue
				flagged_iterations = set(
					agent_all.loc[agent_all['tool_failure_confounded'], 'iteration']
				) | set(reference_all.loc[reference_all['tool_failure_confounded'], 'iteration'])
				agent = agent_all.loc[~agent_all['iteration'].isin(flagged_iterations)]
				reference = reference_all.loc[~reference_all['iteration'].isin(flagged_iterations)]
				if agent.empty or reference.empty:
					summary_rows.append(
						{
							'model': model,
							'input_set': input_set,
							'agent_system': agent_system,
							'reference_system': reference_system,
							'status': 'excluded: tool-failure-confounded',
							'primary_metric': 'delta Macro-F1',
							'analysis_role': 'PRIMARY comparison excluded',
						}
					)
					continue
				keys = ['work_id', 'iteration']
				columns = keys + ['true_label', 'predicted_label', 'valid', 'correct']
				pairs = agent[columns].merge(
					reference[columns],
					on=keys,
					how='outer',
					indicator=True,
					validate='one_to_one',
					suffixes=('_agent', '_baseline'),
				)
				if not pairs['_merge'].eq('both').all():
					raise ValueError(
						f'Compared systems do not have the same work_id/iteration pairs: '
						f'{model}, {input_set}, {agent_system}, {reference_system}'
					)
				pairs = pairs.drop(columns='_merge').rename(
					columns={
						'true_label_baseline': f'true_label_{reference_system}',
						'predicted_label_baseline': f'predicted_label_{reference_system}',
						'valid_baseline': f'valid_{reference_system}',
						'correct_baseline': f'correct_{reference_system}',
					}
				)
				# Rename the merged default "baseline" side to the comparison-specific reference.
				pairs = pairs.rename(
					columns={
						'true_label_agent': f'true_label_{agent_system}',
						'predicted_label_agent': f'predicted_label_{agent_system}',
						'valid_agent': f'valid_{agent_system}',
						'correct_agent': f'correct_{agent_system}',
					}
				)
				# The shared scorer uses fixed side names; retain a clean paired view for it.
				pairs = pairs.rename(
					columns={
						f'true_label_{agent_system}': 'true_label_agent',
						f'predicted_label_{agent_system}': 'predicted_label_agent',
						f'valid_{agent_system}': 'valid_agent',
						f'correct_{agent_system}': 'correct_agent',
						f'true_label_{reference_system}': 'true_label_baseline',
						f'predicted_label_{reference_system}': 'predicted_label_baseline',
						f'valid_{reference_system}': 'valid_baseline',
						f'correct_{reference_system}': 'correct_baseline',
					}
				)
				if not pairs['true_label_agent'].eq(pairs['true_label_baseline']).all():
					raise ValueError('Compared systems have different ground-truth labels')
				row = {
					'model': model,
					'input_set': input_set,
					'agent_system': agent_system,
					'reference_system': reference_system,
					'status': 'included',
					'matched_case_iterations': len(pairs),
					'cases': pairs['work_id'].nunique(),
					'iterations': pairs['iteration'].nunique(),
					'primary_metric': 'delta Macro-F1',
					'analysis_role': 'PRIMARY: valid-only Macro-F1 delta; other columns SECONDARY/EXPLORATORY',
				}
				for score_mode, suffix in (
					('valid_only', 'valid_only'),
					('invalid_counted_wrong', 'invalid_counted_wrong'),
				):
					for metric, label in (
						('macro_f1', 'macro_f1'),
						('accuracy', 'accuracy'),
					):
						agent_score = _paired_system_score(pairs, 'agent', metric, score_mode)
						reference_score = _paired_system_score(
							pairs, 'baseline', metric, score_mode
						)
						low, high = _paired_bootstrap_ci(
							pairs,
							'agent',
							'baseline',
							metric,
							score_mode,
							n_resamples,
							seed + comparison_seed,
						)
						row[f'{label}_delta_{suffix}'] = agent_score - reference_score
						row[f'{label}_delta_{suffix}_ci_lower'] = low
						row[f'{label}_delta_{suffix}_ci_upper'] = high
				unknown_delta = _paired_system_score(
					pairs, 'agent', 'macro_f1_without_unknown', 'valid_only'
				) - _paired_system_score(
					pairs, 'baseline', 'macro_f1_without_unknown', 'valid_only'
				)
				unknown_low, unknown_high = _paired_bootstrap_ci(
					pairs,
					'agent',
					'baseline',
					'macro_f1_without_unknown',
					'valid_only',
					n_resamples,
					seed + comparison_seed,
				)
				row['delta_macro_f1_without_unknown'] = unknown_delta
				row['delta_macro_f1_without_unknown_ci_lower'] = unknown_low
				row['delta_macro_f1_without_unknown_ci_upper'] = unknown_high

				agent_majority = _majority_predictions(pairs, 'agent')
				reference_majority = _majority_predictions(pairs, 'baseline')
				majority = agent_majority.merge(
					reference_majority,
					on='work_id',
					suffixes=('_agent', '_baseline'),
					validate='one_to_one',
				)
				agent_correct = majority['valid_agent'] & majority['predicted_label_agent'].eq(
					majority['true_label_agent']
				)
				reference_correct = majority['valid_baseline'] & majority[
					'predicted_label_baseline'
				].eq(majority['true_label_baseline'])
				fixed = int((agent_correct & ~reference_correct).sum())
				broke = int((reference_correct & ~agent_correct).sum())
				unchanged = int(len(majority) - fixed - broke)
				p_value = (
					float(binomtest(fixed, fixed + broke, 0.5, alternative='two-sided').pvalue)
					if fixed + broke
					else 1.0
				)
				row.update(
					{
						'fixed': fixed,
						'unchanged': unchanged,
						'broke': broke,
						'exact_mcnemar_p': p_value,
						'exact_mcnemar_p_holm': np.nan,
						'exact_mcnemar_role': 'SECONDARY',
					}
				)

				for side, system_name in (
					('baseline', reference_system),
					('agent', agent_system),
				):
					for score_mode in ('valid_only', 'invalid_counted_wrong'):
						class_source = pairs
						if score_mode == 'valid_only':
							class_source = pairs.loc[pairs['valid_baseline'] & pairs['valid_agent']]
						for label, class_name in LABEL_NAMES.items():
							support = int(
								class_source.loc[
									class_source[f'true_label_{side}'].eq(label), 'work_id'
								].nunique()
							)
							if support < 10:
								warnings.warn(
									f'{model}/{input_set}/{system_name}: class {label} support is '
									f'{support} (<10); per-class estimates are unstable.',
									UserWarning,
									stacklevel=2,
								)
							values = {}
							for metric in ('precision', 'recall', 'f1'):
								metric_values = []
								rng = np.random.default_rng(seed + comparison_seed + label)
								for _ in range(n_resamples):
									sampled = (
										class_source.iloc[_bootstrap_row_indices(class_source, rng)]
										if not class_source.empty
										else class_source
									)
									actual = sampled[f'true_label_{side}']
									predicted = sampled[f'predicted_label_{side}']
									valid_mask = (
										sampled[f'valid_{side}']
										if score_mode == 'invalid_counted_wrong'
										else pd.Series(True, index=sampled.index)
									)
									tp = int(
										(valid_mask & actual.eq(label) & predicted.eq(label)).sum()
									)
									predicted_count = int((valid_mask & predicted.eq(label)).sum())
									actual_count = int(actual.eq(label).sum())
									precision = tp / predicted_count if predicted_count else 0.0
									recall = tp / actual_count if actual_count else 0.0
									f1 = (
										2 * precision * recall / (precision + recall)
										if precision + recall
										else 0.0
									)
									metric_values.append(
										{'precision': precision, 'recall': recall, 'f1': f1}[metric]
									)
								actual = class_source[f'true_label_{side}']
								predicted = class_source[f'predicted_label_{side}']
								valid_mask = (
									class_source[f'valid_{side}']
									if score_mode == 'invalid_counted_wrong'
									else pd.Series(True, index=class_source.index)
								)
								tp = int(
									(valid_mask & actual.eq(label) & predicted.eq(label)).sum()
								)
								predicted_count = int((valid_mask & predicted.eq(label)).sum())
								actual_count = int(actual.eq(label).sum())
								precision = tp / predicted_count if predicted_count else 0.0
								recall = tp / actual_count if actual_count else 0.0
								point_estimate = (
									precision
									if metric == 'precision'
									else recall
									if metric == 'recall'
									else 2 * precision * recall / (precision + recall)
									if precision + recall
									else 0.0
								)
								values[metric] = point_estimate
								values[f'{metric}_ci_lower'] = (
									float(np.quantile(metric_values, 0.025))
									if metric_values
									else np.nan
								)
								values[f'{metric}_ci_upper'] = (
									float(np.quantile(metric_values, 0.975))
									if metric_values
									else np.nan
								)
							class_rows.append(
								{
									'model': model,
									'input_set': input_set,
									'agent_system': agent_system,
									'reference_system': reference_system,
									'system': system_name,
									'score_mode': score_mode,
									'label': label,
									'class': class_name,
									'support': support,
									'support_warning': support < 10,
									**values,
									'analysis_role': 'SECONDARY',
								}
							)
				for side, system_name in (
					('baseline', reference_system),
					('agent', agent_system),
				):
					majority_system = reference_majority if side == 'baseline' else agent_majority
					for invalid_counted_wrong in (False, True):
						binary_rows.append(
							{
								'model': model,
								'input_set': input_set,
								'agent_system': agent_system,
								'reference_system': reference_system,
								'system': system_name,
								'score_mode': (
									'invalid_counted_wrong'
									if invalid_counted_wrong
									else 'valid_only'
								),
								**_binary_rollup(majority_system, invalid_counted_wrong),
								'analysis_role': 'SECONDARY',
							}
						)
				summary_rows.append(row)
	summary = pd.DataFrame(summary_rows)
	included_p = (
		summary.loc[summary['status'].eq('included'), 'exact_mcnemar_p'].tolist()
		if 'exact_mcnemar_p' in summary
		else []
	)
	included_holm = _holm_adjust(included_p)
	if included_holm:
		summary.loc[summary['status'].eq('included'), 'exact_mcnemar_p_holm'] = included_holm
	return summary, pd.DataFrame(class_rows), pd.DataFrame(binary_rows)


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
				'accuracy_invalid_wrong': group['correct'].sum() / len(group)
				if len(group)
				else float('nan'),
				'macro_f1': (
					_macro_f1(valid['true_label'], valid['predicted_label'])
					if len(valid)
					else float('nan')
				),
				'macro_f1_invalid_wrong': (
					_macro_f1_invalid_wrong(group) if len(group) else float('nan')
				),
				'tool_failure_confounded': bool(
					group['tool_failure_confounded'].any()
					if 'tool_failure_confounded' in group
					else False
				),
				'median_latency_seconds': group['latency_seconds'].median(),
				'median_total_tokens': group['total_tokens'].median(),
				'mean_tool_calls': group['tool_calls'].mean(),
				'total_tool_calls': int(group['tool_calls'].sum()),
				'budget_exhausted': int(group['budget_exhausted'].sum()),
			}
		)
	return pd.DataFrame(rows)


def _macro_f1_invalid_wrong(group: pd.DataFrame) -> float:
	"""Score valid predictions while counting invalid completions as false negatives."""
	scores = []
	valid = group['valid']
	for label in LABELS:
		true_positive = int(
			(valid & group['true_label'].eq(label) & group['predicted_label'].eq(label)).sum()
		)
		predicted_count = int((valid & group['predicted_label'].eq(label)).sum())
		actual_count = int(group['true_label'].eq(label).sum())
		precision = true_positive / predicted_count if predicted_count else 0.0
		recall = true_positive / actual_count if actual_count else 0.0
		scores.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
	return sum(scores) / len(scores)


def bootstrap_classification_scores(
	truth: np.ndarray,
	predicted: np.ndarray,
	valid: np.ndarray,
	sample_indices: np.ndarray,
) -> dict[tuple[str, str], np.ndarray]:
	"""Compute vectorized accuracy and macro-F1 bootstrap scores for both validity modes."""
	sampled_truth = truth[sample_indices]
	sampled_predicted = predicted[sample_indices]
	sampled_valid = valid[sample_indices]
	correct = sampled_valid & (sampled_predicted == sampled_truth)
	valid_counts = sampled_valid.sum(axis=1)
	accuracy_valid = np.divide(
		correct.sum(axis=1),
		valid_counts,
		out=np.full(len(valid_counts), np.nan, dtype=float),
		where=valid_counts > 0,
	)
	accuracy_invalid_wrong = correct.mean(axis=1)
	macro_valid_parts = []
	macro_invalid_parts = []
	for label in LABELS:
		true_positive = (correct & (sampled_truth == label)).sum(axis=1)
		predicted_count = (sampled_valid & (sampled_predicted == label)).sum(axis=1)
		valid_support = (sampled_valid & (sampled_truth == label)).sum(axis=1)
		total_support = (sampled_truth == label).sum(axis=1)
		macro_valid_parts.append(
			np.divide(
				2 * true_positive,
				predicted_count + valid_support,
				out=np.zeros(len(valid_counts), dtype=float),
				where=(predicted_count + valid_support) > 0,
			)
		)
		macro_invalid_parts.append(
			np.divide(
				2 * true_positive,
				predicted_count + total_support,
				out=np.zeros(len(valid_counts), dtype=float),
				where=(predicted_count + total_support) > 0,
			)
		)
	macro_valid = np.mean(macro_valid_parts, axis=0)
	macro_valid[valid_counts == 0] = np.nan
	return {
		('valid_only', 'macro_f1'): macro_valid,
		('valid_only', 'accuracy'): accuracy_valid,
		('invalid_counted_wrong', 'macro_f1'): np.mean(macro_invalid_parts, axis=0),
		('invalid_counted_wrong', 'accuracy'): accuracy_invalid_wrong,
	}


def run_quality_diagnostics(results: pd.DataFrame, tool_calls: pd.DataFrame) -> pd.DataFrame:
	"""Summarize validity, budget use, search failures, and embedded tool-output errors per run."""
	group_cols = ['model_key', 'input_set', 'system', 'iteration']
	required = set(group_cols + ['valid', 'budget_exhausted'])
	missing = required.difference(results.columns)
	if missing:
		raise ValueError(f'Results are missing required diagnostic columns: {sorted(missing)}')

	rows = []
	for key, group in results.groupby(group_cols, sort=True):
		rows.append(
			{
				**dict(zip(group_cols, key, strict=True)),
				'valid_rate': float(group['valid'].mean()),
				'budget_exhausted_count': int(group['budget_exhausted'].sum()),
				'failed_searches': 0,
				'tool_call_count': 0,
				'embedded_error_calls': 0,
				'embedded_error_rate': 0.0,
				'tool_failure_confounded': False,
			}
		)
	diagnostics = pd.DataFrame(rows)
	if diagnostics.empty or tool_calls.empty:
		return diagnostics
	tool_required = set(group_cols + ['tool', 'status_failed', 'output_error'])
	missing = tool_required.difference(tool_calls.columns)
	if missing:
		raise ValueError(f'Tool-call data is missing diagnostic columns: {sorted(missing)}')

	calls = tool_calls.copy()
	calls['search_failure'] = calls['tool'].astype(str).str.startswith('search_') & (
		calls['status_failed'].astype(bool) | calls['output_error'].astype(bool)
	)
	per_tool = calls.groupby(group_cols + ['tool'], as_index=False).agg(
		calls=('tool', 'size'),
		embedded_errors=('output_error', 'sum'),
		search_failures=('search_failure', 'sum'),
	)
	per_run = per_tool.groupby(group_cols, as_index=False).agg(
		tool_call_count=('calls', 'sum'),
		embedded_error_calls=('embedded_errors', 'sum'),
		failed_searches=('search_failures', 'sum'),
	)
	per_run['embedded_error_rate'] = per_run['embedded_error_calls'] / per_run['tool_call_count']
	confounded = (
		per_tool.assign(error_rate=per_tool['embedded_errors'] / per_tool['calls'])
		.groupby(group_cols)['error_rate']
		.apply(lambda rates: bool((rates > TOOL_FAILURE_THRESHOLD).any()))
		.rename('tool_failure_confounded')
		.reset_index()
	)
	diagnostics = (
		diagnostics.drop(
			columns=[
				'failed_searches',
				'tool_call_count',
				'embedded_error_calls',
				'embedded_error_rate',
				'tool_failure_confounded',
			]
		)
		.merge(per_run, on=group_cols, how='left', validate='one_to_one')
		.merge(confounded, on=group_cols, how='left', validate='one_to_one')
	)
	for column in ('failed_searches', 'tool_call_count', 'embedded_error_calls'):
		diagnostics[column] = diagnostics[column].fillna(0).astype(int)
	diagnostics['embedded_error_rate'] = diagnostics['embedded_error_rate'].fillna(0.0)
	diagnostics['tool_failure_confounded'] = (
		diagnostics['tool_failure_confounded'].fillna(False).astype(bool)
	)
	return diagnostics


def summarize_iterations(summary: pd.DataFrame) -> pd.DataFrame:
	grouped = summary.groupby(['input_set', 'system'], as_index=False).agg(
		iterations=('iteration', 'nunique'),
		accuracy_mean=('accuracy', 'mean'),
		accuracy_std=('accuracy', 'std'),
		accuracy_min=('accuracy', 'min'),
		accuracy_max=('accuracy', 'max'),
		macro_f1_mean=('macro_f1', 'mean'),
		macro_f1_std=('macro_f1', 'std'),
		macro_f1_min=('macro_f1', 'min'),
		macro_f1_max=('macro_f1', 'max'),
		valid_rate_mean=('valid_rate', 'mean'),
		valid_rate_std=('valid_rate', 'std'),
		valid_rate_min=('valid_rate', 'min'),
		valid_rate_max=('valid_rate', 'max'),
		median_latency_seconds=('median_latency_seconds', 'mean'),
		median_latency_seconds_std=('median_latency_seconds', 'std'),
		median_latency_seconds_min=('median_latency_seconds', 'min'),
		median_latency_seconds_max=('median_latency_seconds', 'max'),
		median_total_tokens=('median_total_tokens', 'mean'),
		median_total_tokens_std=('median_total_tokens', 'std'),
		median_total_tokens_min=('median_total_tokens', 'min'),
		median_total_tokens_max=('median_total_tokens', 'max'),
		mean_tool_calls=('mean_tool_calls', 'mean'),
		mean_tool_calls_std=('mean_tool_calls', 'std'),
		mean_tool_calls_min=('mean_tool_calls', 'min'),
		mean_tool_calls_max=('mean_tool_calls', 'max'),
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


def confusion_table(results: pd.DataFrame) -> pd.DataFrame:
	rows = []
	group_cols = ['model_key', 'input_set', 'system', 'iteration']
	for key, group in results.groupby(group_cols, sort=True):
		valid = group[group['valid']]
		matrix = pd.crosstab(valid['true_label'], valid['predicted_label']).reindex(
			index=LABELS, columns=LABELS, fill_value=0
		)
		input_set, system = key[1], key[2]
		for actual_label in LABELS:
			for predicted_label in LABELS:
				rows.append(
					{
						**dict(zip(group_cols, key, strict=True)),
						'configuration': CONFIG_LABELS[(input_set, system)],
						'true_label': actual_label,
						'predicted_label': predicted_label,
						'count': int(matrix.loc[actual_label, predicted_label]),
						'valid_results': len(valid),
						'invalid_results': len(group) - len(valid),
					}
				)
	return pd.DataFrame(rows)


def aggregate_confusion_table(confusions: pd.DataFrame) -> pd.DataFrame:
	group_cols = ['model_key', 'input_set', 'system', 'iteration', 'true_label']
	row_totals = confusions.groupby(group_cols)['count'].transform('sum')
	normalized = confusions.assign(
		row_percent=100 * confusions['count'].div(row_totals.where(row_totals.ne(0)))
	)
	aggregate_cols = [
		'model_key',
		'input_set',
		'system',
		'configuration',
		'true_label',
		'predicted_label',
	]
	return (
		normalized.groupby(aggregate_cols, as_index=False)
		.agg(
			mean_row_percent=('row_percent', 'mean'),
			std_row_percent=('row_percent', 'std'),
			iterations_with_support=('row_percent', 'count'),
			mean_count_per_iteration=('count', 'mean'),
		)
		.sort_values(['input_set', 'system', 'true_label', 'predicted_label'])
		.reset_index(drop=True)
	)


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
				'macro_f1_delta_claude_minus_glm': (
					_macro_f1(
						common_valid['claude_true_label'], common_valid['claude_predicted_label']
					)
					- _macro_f1(common_valid['glm_true_label'], common_valid['glm_predicted_label'])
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


def compare_model_pair(
	model_a_results: pd.DataFrame,
	model_b_results: pd.DataFrame,
	model_a: str,
	model_b: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
	keys = ['input_set', 'system', 'work_id', 'iteration']
	measure_columns = ['true_label', 'predicted_label', 'valid', 'correct']
	left = model_a_results[keys + measure_columns].rename(
		columns={column: f'model_a_{column}' for column in measure_columns}
	)
	right = model_b_results[keys + measure_columns].rename(
		columns={column: f'model_b_{column}' for column in measure_columns}
	)
	paired = left.merge(right, on=keys, how='inner', validate='one_to_one')
	if paired.empty:
		raise ValueError(f'No paired results found for {model_a} and {model_b}')
	if not paired['model_a_true_label'].eq(paired['model_b_true_label']).all():
		raise ValueError(f'{model_a} and {model_b} have different ground-truth labels')

	paired['true_label'] = paired['model_a_true_label']
	paired['prediction_agrees'] = paired['model_a_predicted_label'].eq(
		paired['model_b_predicted_label']
	)
	paired['model_a'] = model_a
	paired['model_b'] = model_b

	a_counts = model_a_results.groupby(['input_set', 'system', 'iteration']).size()
	b_counts = model_b_results.groupby(['input_set', 'system', 'iteration']).size()
	summary_rows = []
	for key, group in paired.groupby(['input_set', 'system', 'iteration'], sort=True):
		common_valid = group.loc[group['model_a_valid'] & group['model_b_valid']]
		a_accuracy = common_valid['model_a_correct'].mean() if len(common_valid) else float('nan')
		b_accuracy = common_valid['model_b_correct'].mean() if len(common_valid) else float('nan')
		a_macro_f1 = (
			_macro_f1(
				common_valid['model_a_true_label'],
				common_valid['model_a_predicted_label'],
			)
			if len(common_valid)
			else float('nan')
		)
		b_macro_f1 = (
			_macro_f1(
				common_valid['model_b_true_label'],
				common_valid['model_b_predicted_label'],
			)
			if len(common_valid)
			else float('nan')
		)
		summary_rows.append(
			{
				'model_a': model_a,
				'model_b': model_b,
				'input_set': key[0],
				'system': key[1],
				'iteration': key[2],
				'model_a_available_cases': int(a_counts.get(key, 0)),
				'model_b_available_cases': int(b_counts.get(key, 0)),
				'matched_cases': len(group),
				'common_valid_cases': len(common_valid),
				'model_a_valid_rate': group['model_a_valid'].mean(),
				'model_b_valid_rate': group['model_b_valid'].mean(),
				'model_a_paired_accuracy': a_accuracy,
				'model_b_paired_accuracy': b_accuracy,
				'accuracy_delta_b_minus_a': b_accuracy - a_accuracy,
				'model_a_paired_macro_f1': a_macro_f1,
				'model_b_paired_macro_f1': b_macro_f1,
				'macro_f1_delta_b_minus_a': b_macro_f1 - a_macro_f1,
				'prediction_agreement': (
					common_valid['prediction_agrees'].mean() if len(common_valid) else float('nan')
				),
			}
		)
	return paired, pd.DataFrame(summary_rows)
	return paired, pd.DataFrame(summary_rows)
