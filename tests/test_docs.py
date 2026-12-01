"""Checks that the docs name every tool the MCP server exposes, so adding a tool without
updating the experiment guide (the ablation arms depend on it) fails a test."""

import asyncio
from pathlib import Path

import pytest

from app.mcp.client import MCPClient

ROOT = Path(__file__).resolve().parents[1]
DOCS = ['README.md', 'docs/running-experiments.md', '.env.example']


@pytest.mark.parametrize('doc', DOCS)
def test_docs_name_every_mcp_tool(doc: str) -> None:
	names = {tool.name for tool in asyncio.run(MCPClient().get_tools())}
	text = (ROOT / doc).read_text(encoding='utf-8')
	missing = sorted(name for name in names if name not in text)
	assert not missing, f'{doc} does not mention the tools {missing}'
