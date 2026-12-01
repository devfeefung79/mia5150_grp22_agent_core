"""Record the settings each classification ran with, so experiment results can be audited.

build_run_config() returns a RunConfig: the provider, model, git commit and whether the working
tree had uncommitted changes, plus the step budget and tool names for the agent. AgentService
and the foundation endpoint attach it to every response as `run_config`, and both endpoints
add it to the Langfuse trace metadata. Because
scripts/run_experiment.py saves whole responses, every JSONL row then shows which code and
model produced it, even when the API runs on another machine than the experiment runner.
"""

import subprocess
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path

from app.core.config import Settings
from app.schemas.run_config import RunConfig

PROJECT_DIR = Path(__file__).resolve().parents[2]
OPENAI_MAX_OUTPUT_TOKENS = 16_384


def _git(*args: str) -> str | None:
	try:
		completed = subprocess.run(
			['git', *args], cwd=PROJECT_DIR, capture_output=True, text=True, timeout=5, check=True
		)
	except (OSError, subprocess.SubprocessError):
		return None
	return completed.stdout.strip()


@lru_cache(maxsize=1)
def git_state() -> tuple[str | None, bool | None]:
	commit = _git('rev-parse', 'HEAD')
	status = _git('status', '--porcelain') if commit else None
	return commit or None, None if status is None else bool(status)


def build_run_config(
	settings: Settings,
	provider: str,
	tools: Sequence[str] | None = None,
	model_override: str | None = None,
) -> RunConfig:
	"""Settings a result was produced with, saved with each response and trace."""
	models = {
		'openai': settings.openai_model,
		'opencode': settings.opencode_model,
		'anthropic': settings.claude_model,
		'google': settings.gemini_model,
	}
	commit, dirty = git_state()
	model_config = {
		'max_tokens': settings.max_tokens,
		'top_k': None,
		'top_p': None,
		'temperature': None,
		'thinking_level': None,
	}
	if provider in {'openai', 'opencode'}:
		model_config.update(
			top_p=settings.top_p,
			temperature=settings.temperature,
		)
	if provider == 'openai':
		model_config['max_tokens'] = min(settings.max_tokens, OPENAI_MAX_OUTPUT_TOKENS)
	if provider in {'google', 'opencode'}:
		model_config['top_k'] = settings.top_k
	if provider == 'google':
		model_config.update(
			top_p=settings.top_p,
			temperature=settings.temperature,
		)
	if provider == 'google':
		model_config['thinking_level'] = settings.gemini_thinking_level
	return RunConfig(
		provider=provider,
		model=model_override if model_override is not None else models[provider],
		git_commit=commit,
		git_dirty=dirty,
		max_steps=settings.agent_max_steps if tools is not None else None,
		tools=list(tools) if tools is not None else None,
		**model_config,
	)
