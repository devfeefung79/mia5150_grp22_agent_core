"""Build real Gemini requests through the agent without sending them.

The fake chat model in tests/fakes.py skips LangChain's schema conversion, so this test uses the
real ChatGoogleGenerativeAI and stops at the HTTP call. It catches schemas that Gemini's request
builder rejects before any network traffic.
"""

import asyncio

import pytest
from google.genai import models as genai_models
from langchain_core.tools import tool

from app.services.agent_service import AgentService
from tests.fakes import make_request, make_settings


class ReachedHttp(Exception):
	pass


@tool
def lookup_author(name: str) -> dict:
	"""Look up an author's presence outside online bookstores."""
	return {'found': False}


@pytest.mark.parametrize('model', ['gemini-2.5-flash-lite', 'gemini-3.5-flash-lite'])
def test_agent_request_builds_for_gemini(monkeypatch, model: str) -> None:
	captured: dict = {}

	async def stop_async(self, *args, **kwargs):
		captured.update(kwargs)
		raise ReachedHttp

	def stop_sync(self, *args, **kwargs):
		captured.update(kwargs)
		raise ReachedHttp

	for name in ('generate_content', 'generate_content_stream'):
		monkeypatch.setattr(genai_models.AsyncModels, name, stop_async)
		monkeypatch.setattr(genai_models.Models, name, stop_sync)

	service = AgentService(make_settings(GEMINI_MODEL=model), tools=[lookup_author])
	with pytest.raises(ReachedHttp):
		asyncio.run(service.verify_book(make_request()))

	declared = [
		declaration.name
		for tool_ in captured['config'].tools
		for declaration in tool_.function_declarations or []
	]
	assert 'lookup_author' in declared
