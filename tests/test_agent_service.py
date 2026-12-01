"""Offline tests for the agent loop with a scripted fake model and a local fake tool."""

import asyncio
from itertools import count
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import ToolException, tool

from app.schemas.book import (
	CODEBOOK_CRITERIA,
	BookClassifierRequest,
	BookClassifierResult,
	Flag,
	LLMProviderEnum,
	OpenCodeModelEnum,
)
from app.schemas.book import BookClassifierResultEnum as Label
from app.services import agent_service
from app.services.agent_service import AgentService
from tests.fakes import (
	ScriptedToolModel,
	assessment,
	final_answer,
	make_request,
	make_settings,
	tool_call,
)


@tool
def lookup_author(name: str) -> dict:
	"""Look up an author's presence outside online bookstores."""
	return {'found': False}


def test_label_comes_directly_from_the_model() -> None:
	# All six flags are red but the model answers "unknown": no code maps flags to a label.
	model = ScriptedToolModel(
		messages=iter(
			[
				tool_call('lookup_author', {'name': 'Ravi Vale'}, 'call_1'),
				final_answer('call_2', flag='red', label=2, confidence=0.4),
			]
		)
	)
	service = AgentService(make_settings(), model=model, tools=[lookup_author])

	response = asyncio.run(service.verify_book(make_request()))

	assert response.result.label == Label.UNKNOWN
	assert response.result.confidence_score == 0.4
	assert response.result.publisher_credibility.flag == Flag.RED
	assert response.metrics.llm_calls == 2
	assert response.metrics.tool_calls == 1
	assert response.metrics.budget_exhausted is False
	assert [(call.name, call.ok) for call in response.tool_trace] == [('lookup_author', True)]
	assert response.metrics.mcp_startup_ms is None  # tools were passed in, no MCP server
	assert response.run_config.tools == ['lookup_author']


def test_tool_errors_are_recorded_in_the_trace() -> None:
	@tool
	def broken_lookup(name: str) -> dict:
		"""Look up an author (this one always fails)."""
		raise ToolException('service unavailable')

	broken_lookup.handle_tool_error = True
	model = ScriptedToolModel(
		messages=iter(
			[
				tool_call('broken_lookup', {'name': 'Ravi Vale'}, 'call_1'),
				final_answer('call_2', flag='neutral', label=2),
			]
		)
	)
	service = AgentService(make_settings(), model=model, tools=[broken_lookup])

	response = asyncio.run(service.verify_book(make_request()))

	assert [(call.name, call.ok) for call in response.tool_trace] == [('broken_lookup', False)]
	assert response.metrics.tool_calls == 1


def test_budget_exhaustion_returns_unknown_placeholder() -> None:
	endless_tool_calls = (
		tool_call('lookup_author', {'name': 'Ravi Vale'}, f'call_{i}') for i in count()
	)
	model = ScriptedToolModel(messages=endless_tool_calls)
	service = AgentService(make_settings(AGENT_MAX_STEPS=5), model=model, tools=[lookup_author])

	response = asyncio.run(service.verify_book(make_request()))

	assert response.metrics.budget_exhausted is True
	assert response.metrics.tool_calls >= 1
	# AGENT_MAX_STEPS=5 allows the first model call plus two tool round trips.
	assert response.metrics.llm_calls == 3
	assert response.result.label == Label.UNKNOWN
	assert response.result.confidence_score == 0
	assert all(
		getattr(response.result, criterion).flag == Flag.NEUTRAL for criterion in CODEBOOK_CRITERIA
	)


def test_answer_without_structured_output_is_an_error() -> None:
	model = ScriptedToolModel(messages=iter([AIMessage(content='I think it is legitimate.')]))
	service = AgentService(make_settings(), model=model, tools=[lookup_author])

	with pytest.raises(RuntimeError, match='without a structured assessment'):
		asyncio.run(service.verify_book(make_request()))


def test_openai_provider_uses_configured_chat_model(monkeypatch) -> None:
	model = ScriptedToolModel(messages=iter([final_answer('call_1', flag='neutral', label=2)]))
	model_options: dict = {}

	def create_openai_model(**kwargs):
		model_options.update(kwargs)
		return model

	monkeypatch.setattr(agent_service, 'ChatOpenAI', create_openai_model)
	settings = make_settings(OPENAI_MODEL='gpt-test')
	request = make_request().model_copy(update={'provider': LLMProviderEnum.OPENAI})

	response = asyncio.run(AgentService(settings, tools=[]).verify_book(request))

	assert model_options == {
		'model': 'gpt-test',
		'api_key': 'test',
		'max_tokens': 16_384,
		'temperature': settings.temperature,
		'top_p': settings.top_p,
	}
	assert response.run_config.provider == 'openai'
	assert response.run_config.model == 'gpt-test'


def test_anthropic_provider_uses_configured_chat_model_without_thinking(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	model = ScriptedToolModel(messages=iter([final_answer('call_1', flag='neutral', label=2)]))
	model_options: dict = {}

	def create_anthropic_model(**kwargs):
		model_options.update(kwargs)
		return model

	monkeypatch.setattr(agent_service, 'ChatAnthropic', create_anthropic_model)
	settings = make_settings(CLAUDE_API_MODEL='claude-haiku-test')
	request = make_request().model_copy(update={'provider': LLMProviderEnum.ANTHROPIC})

	response = asyncio.run(AgentService(settings, tools=[]).verify_book(request))

	assert model_options == {
		'model': 'claude-haiku-test',
		'api_key': 'test',
		'max_tokens': settings.max_tokens,
	}
	assert response.run_config.provider == 'anthropic'
	assert response.run_config.model == 'claude-haiku-test'
	assert response.run_config.temperature is None
	assert response.run_config.top_p is None
	assert response.run_config.top_k is None
	assert response.run_config.thinking_level is None


@pytest.mark.parametrize(
	('requested_model', 'expected_model'),
	[
		(OpenCodeModelEnum.QWEN_3_8_FLASH, 'qwen3.8-flash'),
		(OpenCodeModelEnum.GLM_5_3_FLASH, 'glm-5.3-flash'),
		(None, 'qwen3.8-flash'),
	],
)
def test_opencode_provider_uses_requested_or_configured_model(
	requested_model: OpenCodeModelEnum | None,
	expected_model: str,
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	model_options: dict = {}
	captured: dict = {}

	def create_opencode_model(**kwargs):
		model_options.update(kwargs)
		return object()

	def create_fake_agent(model, *, tools, response_format):
		async def astream(state, **kwargs):
			captured['prompt'] = state['messages'][0]['content']
			yield {
				'messages': [],
				'structured_response': BookClassifierResult.model_validate(assessment()),
			}

		return SimpleNamespace(astream=astream)

	monkeypatch.setattr(agent_service, 'ChatOpenAI', create_opencode_model)
	monkeypatch.setattr(agent_service, 'create_agent', create_fake_agent)
	request = BookClassifierRequest(
		provider=LLMProviderEnum.OPENCODE,
		opencode_model=requested_model,
		book_metadata=make_request().book_metadata,
	)
	settings = make_settings(OPENCODE_MODEL='qwen3.8-flash')

	response = asyncio.run(AgentService(settings, tools=[]).verify_book(request))

	assert model_options['model'] == expected_model
	assert model_options['api_key'] == 'test'
	assert model_options['base_url'] == 'https://opencode.ai/inference/go/openai/v1'
	assert model_options['temperature'] == settings.temperature
	assert model_options['top_p'] == settings.top_p
	assert model_options['extra_body'] == {'top_k': settings.top_k}
	assert model_options['default_headers']['User-Agent'] == 'mia5150-agent-core/1.0'
	assert model_options['default_headers']['x-opencode-session'].startswith('ses_')
	assert 'opencode_model' not in captured['prompt']
	assert response.run_config.provider == 'opencode'
	assert response.run_config.model == expected_model
