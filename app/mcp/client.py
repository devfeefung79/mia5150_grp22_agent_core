import os
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools

from app.mcp.config import MCP_SERVER_MODULE, PROJECT_DIR

SERVER_NAME = 'book_tools'


def build_connection(mcp_url: str | None = None) -> dict:
	"""Describe how to reach the MCP server.

	By default the server is launched as a local subprocess over stdio, using the same Python
	interpreter and the repository root as working directory (so .env is found). Setting
	mcp_url connects to an already running streamable HTTP server instead.
	"""
	if mcp_url:
		return {'transport': 'streamable_http', 'url': mcp_url}
	return {
		'transport': 'stdio',
		'command': sys.executable,
		'args': ['-m', MCP_SERVER_MODULE],
		# The default stdio environment is minimal; pass everything so API keys reach the server.
		'env': dict(os.environ),
		'cwd': str(PROJECT_DIR),
	}


class MCPClient:
	def __init__(self, mcp_url: str | None = None):
		self._client = MultiServerMCPClient({SERVER_NAME: build_connection(mcp_url)})

	@asynccontextmanager
	async def session_tools(self) -> AsyncIterator[list[BaseTool]]:
		"""Open one MCP session and yield its tools; the server stays up until the block exits.

		Use this for a whole agent run, so a stdio server starts once per book rather than once
		per tool call.
		"""
		async with self._client.session(SERVER_NAME) as session:
			yield await load_mcp_tools(session)

	async def get_tools(self) -> list[BaseTool]:
		"""Return the server's tools. Each tool call then opens its own short-lived session."""
		return await self._client.get_tools()
