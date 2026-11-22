"""The Gemini baseline and the agent use the same generation settings (no network)."""

import re
from pathlib import Path

import pytest

from app.core.config import Settings
from app.services.agent_service import AgentService
from app.services.google_ai_service import GoogleAIService


def make_settings(**overrides) -> Settings:
	values = {
		'OPENAI_API_KEY': 'test',
		'GEMINI_API_KEY': 'test',
		'CLAUDE_API_KEY': 'test',
		'GEMINI_MODEL': 'gemini-2.5-flash-lite',
		'GEMINI_THINKING_LEVEL': None,
		'GEMINI_TEMPERATURE': None,
	}
	return Settings(_env_file=None, **{**values, **overrides})


def test_defaults_leave_sampling_to_the_provider_in_both_systems() -> None:
	settings = make_settings()
	baseline = GoogleAIService(settings)._generation_config()
	agent_model = AgentService(settings, tools=[]).model

	assert 'thinking_level' not in baseline and 'temperature' not in baseline
	assert agent_model.reasoning_effort is None
	# LangChain would otherwise default to 0.7 on Gemini 2.5 models.
	assert agent_model.temperature is None
	assert baseline['max_output_tokens'] == agent_model.max_output_tokens == settings.max_tokens


@pytest.mark.parametrize(('level', 'temperature'), [('low', 0.0), ('high', 1.0)])
def test_both_systems_send_the_configured_values(level: str, temperature: float) -> None:
	settings = make_settings(GEMINI_THINKING_LEVEL=level, GEMINI_TEMPERATURE=temperature)
	baseline = GoogleAIService(settings)._generation_config()
	agent_model = AgentService(settings, tools=[]).model

	assert baseline['thinking_level'] == agent_model.reasoning_effort == level
	assert baseline['temperature'] == agent_model.temperature == temperature


def test_blank_optional_settings_keep_their_defaults() -> None:
	blank = make_settings(
		GEMINI_THINKING_LEVEL='',
		GEMINI_TEMPERATURE=' ',
		MCP_URL='',
		MAX_TOKENS='',
		AGENT_MAX_STEPS='',
	)
	defaults = make_settings()

	assert blank.gemini_thinking_level is None
	assert blank.gemini_temperature is None
	assert blank.mcp_url is None
	assert blank.max_tokens == defaults.max_tokens
	assert blank.agent_max_steps == defaults.agent_max_steps


def test_default_model_matches_env_example() -> None:
	env_example = (Path(__file__).resolve().parent.parent / '.env.example').read_text()
	expected = re.search(r'^GEMINI_MODEL=(\S+)', env_example, re.MULTILINE).group(1)
	assert Settings.model_fields['gemini_model'].default == expected
