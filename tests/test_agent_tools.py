"""AGENT_TOOLS chooses the agent's tools for ablations (fake model and tools, no network)."""

import asyncio

import pytest
from google.genai import models as genai_models
from langchain_core.tools import tool
from pydantic import Field, ValidationError

from app.prompts.agent import TOOLS_PARAGRAPH
from app.prompts.book import NO_TOOLS_PARAGRAPH, SYSTEM_PROMPT
from app.services import agent_service
from app.services.agent_service import AgentService
from tests.fakes import ScriptedToolModel, final_answer, make_request, make_settings


@tool
def search_open_library(title: str, author: str) -> dict:
	"""Search Open Library by title and author."""
	return {'found': True}


@tool
def search_web(query: str) -> dict:
	"""Search the public web."""
	return {'results': []}


BOTH = [search_open_library, search_web]


class RecordingModel(ScriptedToolModel):
	"""Scripted fake model that also keeps the first message of every call (the prompt)."""

	prompts: list[str] = Field(default_factory=list)

	def _generate(self, messages, stop=None, run_manager=None, **kwargs):
		self.prompts.append(messages[0].content)
		return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def answering_model() -> RecordingModel:
	return RecordingModel(messages=iter([final_answer('call_1', flag='neutral', label=2)]))


def capture_tools(monkeypatch) -> list:
	"""Record the tools each create_agent call receives, then build the agent as usual."""
	seen: list = []
	real_create_agent = agent_service.create_agent

	def recording_create_agent(model, tools, **kwargs):
		seen.append(sorted(t.name for t in tools))
		return real_create_agent(model, tools=tools, **kwargs)

	monkeypatch.setattr(agent_service, 'create_agent', recording_create_agent)
	return seen


@pytest.mark.parametrize(
	('value', 'stored', 'names'),
	[
		(None, None, None),
		('', None, None),
		(' Search_Web , search_open_library ,search_web', 'search_open_library,search_web', BOTH),
		('NONE', 'none', []),
	],
)
def test_agent_tools_setting_is_normalized(value, stored, names) -> None:
	settings = make_settings(AGENT_TOOLS=value)

	assert settings.agent_tools == stored
	expected = None if names is None else frozenset(t.name for t in names)
	assert settings.agent_tool_names == expected


def test_none_cannot_be_combined_with_tool_names() -> None:
	with pytest.raises(ValidationError, match="cannot combine 'none'"):
		make_settings(AGENT_TOOLS='none,search_web')


def test_unset_gives_the_agent_every_tool(monkeypatch) -> None:
	seen = capture_tools(monkeypatch)
	model = answering_model()
	service = AgentService(make_settings(), model=model, tools=BOTH)

	response = asyncio.run(service.verify_book(make_request()))

	assert seen == [['search_open_library', 'search_web']]
	assert response.metrics.enabled_tools == ['search_open_library', 'search_web']
	assert TOOLS_PARAGRAPH in model.prompts[0]


def test_only_the_selected_tools_reach_the_agent(monkeypatch) -> None:
	seen = capture_tools(monkeypatch)
	model = answering_model()
	service = AgentService(make_settings(AGENT_TOOLS='search_web'), model=model, tools=BOTH)

	response = asyncio.run(service.verify_book(make_request()))

	assert seen == [['search_web']]
	assert response.metrics.enabled_tools == ['search_web']
	assert TOOLS_PARAGRAPH in model.prompts[0]


def test_unknown_tool_name_fails_loudly() -> None:
	settings = make_settings(AGENT_TOOLS='search_web,serch_open_library')
	service = AgentService(settings, model=answering_model(), tools=BOTH)

	with pytest.raises(ValueError, match='serch_open_library'):
		asyncio.run(service.verify_book(make_request()))


def test_no_tools_skips_the_tool_server_and_uses_the_baseline_prompt(monkeypatch) -> None:
	class NoServer:
		def __init__(self, *args, **kwargs):
			raise AssertionError('AGENT_TOOLS=none must not start the MCP server')

	monkeypatch.setattr(agent_service, 'MCPClient', NoServer)
	seen = capture_tools(monkeypatch)
	model = answering_model()
	service = AgentService(make_settings(AGENT_TOOLS='none'), model=model)

	response = asyncio.run(service.verify_book(make_request()))

	assert seen == [[]]
	assert response.metrics.enabled_tools == []
	assert response.metrics.mcp_startup_ms is None
	assert response.tool_trace == []
	assert model.prompts[0].startswith(SYSTEM_PROMPT + '\n\nBook metadata: ')
	assert NO_TOOLS_PARAGRAPH in model.prompts[0]
	assert TOOLS_PARAGRAPH not in model.prompts[0]


def test_no_tools_request_builds_for_gemini(monkeypatch) -> None:
	"""The real Gemini request for the no-tools arm declares no tools and asks for JSON."""
	captured: dict = {}

	class ReachedHttp(Exception):
		pass

	async def stop_async(self, *args, **kwargs):
		captured.update(kwargs)
		raise ReachedHttp

	def stop_sync(self, *args, **kwargs):
		captured.update(kwargs)
		raise ReachedHttp

	for name in ('generate_content', 'generate_content_stream'):
		monkeypatch.setattr(genai_models.AsyncModels, name, stop_async)
		monkeypatch.setattr(genai_models.Models, name, stop_sync)
	settings = make_settings(GEMINI_MODEL='gemini-3.5-flash-lite', AGENT_TOOLS='none')

	with pytest.raises(ReachedHttp):
		asyncio.run(AgentService(settings, tools=BOTH).verify_book(make_request()))

	config = captured['config']
	assert not config.tools
	assert config.response_mime_type == 'application/json'
