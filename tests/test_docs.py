"""Checks that the docs name every tool the MCP server exposes, so adding a tool without
updating the experiment guide (the ablation arms depend on it) fails a test. Also checks that
the dataset and script paths named in the docs and in run_experiments.sh exist, so renaming a
folder without updating them fails a test."""

import asyncio
import re
from pathlib import Path

import pytest

from app.mcp.client import MCPClient

ROOT = Path(__file__).resolve().parents[1]
DOCS = ['README.md', 'docs/running-experiments.md', '.env.example']
PATH_DOCS = [
	'README.md',
	'docs/running-experiments.md',
	'docs/data_dictionary.md',
	'scripts/run_experiments.sh',
]
# Input data folders (current and retired names, so a stale name is caught), ground-truth files
# and scripts. Output folders under data/experiments are created by runs and are not checked.
PATH_PATTERN = re.compile(
	r'data[\\/](?:full_data_sets|simplified_data_sets|small_sets|test-cases)(?:[\\/][\w.\\/-]*)?'
	r'|data[\\/][\w-]+_ground_truth\.csv'
	r'|scripts[\\/][\w-]+\.(?:py|sh)'
)


@pytest.mark.parametrize('doc', DOCS)
def test_docs_name_every_mcp_tool(doc: str) -> None:
	names = {tool.name for tool in asyncio.run(MCPClient().get_tools())}
	text = (ROOT / doc).read_text(encoding='utf-8')
	missing = sorted(name for name in names if name not in text)
	assert not missing, f'{doc} does not mention the tools {missing}'


@pytest.mark.parametrize('doc', PATH_DOCS)
def test_docs_name_only_existing_paths(doc: str) -> None:
	text = (ROOT / doc).read_text(encoding='utf-8')
	named = {match.rstrip('.').replace('\\', '/') for match in PATH_PATTERN.findall(text)}
	missing = sorted(path for path in named if not (ROOT / path).exists())
	assert not missing, f'{doc} names paths that do not exist: {missing}'
