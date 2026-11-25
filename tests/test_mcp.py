"""Tests for the MCP layer. The stdio tests start the real server as a subprocess; no API key
or network access is needed because none of the invoked tools call an external API."""

import asyncio

from app.mcp.client import MCPClient, build_connection
from app.schemas.book import BookClassifierResultEnum as Label
from app.services.agent_service import AgentService
from tests.fakes import ScriptedToolModel, final_answer, make_request, make_settings, tool_call

EXPECTED_TOOLS = {
	'search_google_books_editions',
	'search_crossref_publication_metadata',
	'search_openalex_scholarly_works',
	'search_library_of_congress_digitized_books',
	'inspect_open_library_work_editions_and_check_isbn',
	'search_open_library',
	'search_web',
	'read_webpage',
}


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
				tool_call(
					'inspect_open_library_work_editions_and_check_isbn',
					{'isbn': '123'},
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
		('inspect_open_library_work_editions_and_check_isbn', True)
	]
	assert response.tool_trace[0].output
	assert response.metrics.mcp_startup_ms > 0
