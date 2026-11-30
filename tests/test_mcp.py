"""Tests for the MCP layer. The stdio tests start the real server as a subprocess; no API key
or network access is needed because none of the invoked tools call an external API."""

import asyncio

from app.mcp.client import MCPClient, build_connection
from app.schemas.book import BookClassifierResultEnum as Label
from app.services.agent_service import AgentService
from tests.fakes import ScriptedToolModel, final_answer, make_request, make_settings, tool_call

EXPECTED_TOOLS = {
	'search_open_library',
	'search_web',
	'search_bookstores',
}


def test_build_connection_defaults_to_stdio() -> None:
	connection = build_connection()
	assert connection['transport'] == 'stdio'
	assert connection['args'] == ['-m', 'app.mcp.server']


def test_build_connection_uses_url_when_set() -> None:
	url = 'http://localhost:8001/mcp'
	assert build_connection(url) == {'transport': 'streamable_http', 'url': url}


def test_stdio_server_exposes_only_search_tools() -> None:
	tools = asyncio.run(MCPClient().get_tools())
	assert {tool.name for tool in tools} == EXPECTED_TOOLS


def test_agent_calls_search_tool_through_stdio_server() -> None:
	model = ScriptedToolModel(
		messages=iter(
			[
				tool_call(
					'search_web',
					{'query': ''},
					'call_1',
				),
				final_answer('call_2', flag='red', label=1),
			]
		)
	)
	# No tools are injected, so the agent opens a stdio MCP session.
	response = asyncio.run(AgentService(make_settings(), model=model).verify_book(make_request()))

	assert response.result.label == Label.ILLEGITIMATE
	assert response.metrics.tool_calls == 1
	assert [(call.name, call.ok) for call in response.tool_trace] == [
		('search_web', True)
	]
	assert 'Query must be 1-350 characters.' in str(response.tool_trace[0].output)
	assert response.metrics.mcp_startup_ms > 0
