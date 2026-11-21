"""Tests for the MCP layer. The stdio tests start the real server as a subprocess; no API key
or network access is needed because none of the invoked tools call an external API."""

import asyncio

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from app.core.config import Settings
from app.mcp.client import MCPClient, build_connection
from app.schemas.audit import BookAudit
from app.schemas.book import BookClassifierRequest
from app.schemas.book import BookClassifierResultEnum as Label
from app.services.agent_service import AgentService

EXPECTED_TOOLS = {
	'validate_isbn',
	'search_book_by_isbn',
	'search_open_library',
	'search_web',
	'read_webpage',
}
ALL_RED = {criterion: {'flag': 'red', 'evidence': 'test'} for criterion in BookAudit.model_fields}


class ScriptedToolModel(GenericFakeChatModel):
	"""Fake chat model that returns scripted messages and accepts tool binding."""

	def bind_tools(self, tools, **kwargs):
		return self


def tool_call(name: str, args: dict, call_id: str) -> AIMessage:
	return AIMessage(content='', tool_calls=[{'name': name, 'args': args, 'id': call_id}])


def test_build_connection_defaults_to_stdio() -> None:
	connection = build_connection()
	assert connection['transport'] == 'stdio'
	assert connection['args'] == ['-m', 'app.mcp.server']


def test_build_connection_uses_url_when_set() -> None:
	url = 'http://localhost:8001/mcp'
	assert build_connection(url) == {'transport': 'streamable_http', 'url': url}


def test_stdio_server_exposes_all_tools() -> None:
	tools = asyncio.run(MCPClient().get_tools())
	assert {tool.name for tool in tools} == EXPECTED_TOOLS


def test_agent_calls_tool_through_stdio_server() -> None:
	model = ScriptedToolModel(
		messages=iter(
			[
				tool_call('validate_isbn', {'isbn': '978-0-306-40615-7'}, 'call_1'),
				tool_call(BookAudit.__name__, ALL_RED, 'call_2'),
			]
		)
	)
	settings = Settings(_env_file=None, OPENAI_API_KEY='t', GEMINI_API_KEY='t', CLAUDE_API_KEY='t')
	request = BookClassifierRequest.model_validate(
		{'provider': 'google', 'book_metadata': {'work_id': 'OL1W', 'title': 'Test Book'}}
	)

	# No tools are injected, so the agent opens a stdio MCP session.
	response = asyncio.run(AgentService(settings, model=model).verify_book(request))

	assert response.result.label == Label.ILLEGITIMATE
	assert response.metrics.tool_calls == 1
	assert [call.name for call in response.tool_trace] == ['validate_isbn']
