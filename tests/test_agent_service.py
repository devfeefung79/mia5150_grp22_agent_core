"""Offline tests for the agent loop: a scripted fake model replaces Gemini, so no API key or
network access is needed."""

import asyncio
from itertools import count

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import tool

from app.core.config import Settings
from app.schemas.audit import BookAudit
from app.schemas.book import BookClassifierRequest
from app.schemas.book import BookClassifierResultEnum as Label
from app.services.agent_service import AgentService


class ScriptedToolModel(GenericFakeChatModel):
	"""Fake chat model that returns scripted messages and accepts tool binding."""

	def bind_tools(self, tools, **kwargs):
		return self


@tool
def lookup_author(name: str) -> dict:
	"""Look up an author's presence outside online bookstores."""
	return {'found': False}


def make_settings(**overrides) -> Settings:
	values = {
		'OPENAI_API_KEY': 'test',
		'GEMINI_API_KEY': 'test',
		'CLAUDE_API_KEY': 'test',
		**overrides,
	}
	return Settings(_env_file=None, **values)


def make_request() -> BookClassifierRequest:
	return BookClassifierRequest.model_validate(
		{
			'provider': 'google',
			'book_metadata': {
				'work_id': 'OL46020992W',
				'title': 'USB-C for Agents',
				'authors': [{'author_id': 'OL16606816A', 'name': 'Ravi Vale'}],
				'publication_years': [2026],
				'first_publication_year': 2026,
			},
		}
	)


def tool_call(name: str, args: dict, call_id: str) -> AIMessage:
	return AIMessage(content='', tool_calls=[{'name': name, 'args': args, 'id': call_id}])


ALL_RED = {criterion: {'flag': 'red', 'evidence': 'test'} for criterion in BookAudit.model_fields}


def test_agent_returns_label_flags_and_metrics() -> None:
	model = ScriptedToolModel(
		messages=iter(
			[
				tool_call('lookup_author', {'name': 'Ravi Vale'}, 'call_1'),
				tool_call(BookAudit.__name__, ALL_RED, 'call_2'),
			]
		)
	)
	service = AgentService(make_settings(), model=model, tools=[lookup_author])

	response = asyncio.run(service.verify_book(make_request()))

	assert response.result.label == Label.ILLEGITIMATE
	assert response.result.audit is not None
	assert response.metrics.llm_calls == 2
	assert response.metrics.tool_calls == 1
	assert response.metrics.budget_exhausted is False
	assert [call.name for call in response.tool_trace] == ['lookup_author']


def test_agent_labels_unknown_when_step_budget_runs_out() -> None:
	endless_tool_calls = (
		tool_call('lookup_author', {'name': 'Ravi Vale'}, f'call_{i}') for i in count()
	)
	model = ScriptedToolModel(messages=endless_tool_calls)
	service = AgentService(make_settings(AGENT_MAX_STEPS=5), model=model, tools=[lookup_author])

	response = asyncio.run(service.verify_book(make_request()))

	assert response.result.label == Label.UNKNOWN
	assert response.result.audit is None
	assert response.metrics.budget_exhausted is True
	assert response.metrics.tool_calls >= 1
