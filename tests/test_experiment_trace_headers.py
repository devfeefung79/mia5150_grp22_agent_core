import asyncio
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from fastapi import Response

from app.api.v1.endpoints import agent, foundation
from app.schemas.audit import AgentBookVerifyResponse, AgentMetrics
from app.schemas.book import BookClassifierResponse, BookClassifierResult, LLMProviderEnum
from tests.fakes import assessment, make_request, make_settings


def _trace_context(monkeypatch, endpoint):
	captured = {}
	trace = SimpleNamespace(trace_id='trace-1', update=lambda **kwargs: None)

	@contextmanager
	def fake_trace_operation(*args, **kwargs):
		captured.update(kwargs)
		yield trace

	monkeypatch.setattr(endpoint, 'trace_operation', fake_trace_operation)
	return captured


def test_foundation_response_returns_trace_id_for_experiment_export(monkeypatch) -> None:
	captured = _trace_context(monkeypatch, foundation)
	request = make_request()

	class FakeGoogleService:
		def classify_book(self, _request):
			return BookClassifierResponse(
				book=request.book_metadata,
				result=BookClassifierResult.model_validate(assessment()),
				usage=None,
			)

	monkeypatch.setattr(foundation, 'GoogleAIService', lambda _: FakeGoogleService())
	http_response = Response()

	foundation.classify_book(
		request,
		SimpleNamespace(
			headers={
				'X-Experiment-Run-ID': 'run-1',
				'X-Experiment-Work-ID': 'OL1',
				'X-Experiment-System': 'baseline',
			}
		),
		http_response,
		make_settings(),
	)

	assert http_response.headers['X-Langfuse-Trace-ID'] == 'trace-1'
	assert captured['experiment_run_id'] == 'run-1'
	assert captured['experiment_work_id'] == 'OL1'
	assert captured['experiment_system'] == 'baseline'


def test_foundation_reraises_service_error(monkeypatch) -> None:
	_trace_context(monkeypatch, foundation)
	error = RuntimeError('provider response detail')

	class FailingGoogleService:
		def classify_book(self, _request):
			raise error

	monkeypatch.setattr(foundation, 'GoogleAIService', lambda _: FailingGoogleService())

	with pytest.raises(RuntimeError) as raised:
		foundation.classify_book(
			make_request(),
			SimpleNamespace(headers={}),
			Response(),
			make_settings(),
		)

	assert raised.value is error


@pytest.mark.parametrize('provider', [LLMProviderEnum.GOOGLE, LLMProviderEnum.ANTHROPIC])
def test_agent_response_returns_trace_id_for_experiment_export(monkeypatch, provider) -> None:
	captured = _trace_context(monkeypatch, agent)
	request = make_request().model_copy(update={'provider': provider})

	class FakeAgentService:
		async def verify_book(self, _request):
			return AgentBookVerifyResponse(
				book=request.book_metadata,
				result=BookClassifierResult.model_validate(assessment()),
				metrics=AgentMetrics(llm_calls=1, tool_calls=0, time_to_completion_ms=0),
			)

	monkeypatch.setattr(agent, 'AgentService', lambda _: FakeAgentService())
	http_response = Response()

	asyncio.run(
		agent.verify_book(
			request,
			SimpleNamespace(
				headers={
					'X-Experiment-Run-ID': 'run-2',
					'X-Experiment-Work-ID': 'OL1',
					'X-Experiment-System': 'agent',
				}
			),
			http_response,
			make_settings(),
		)
	)

	assert http_response.headers['X-Langfuse-Trace-ID'] == 'trace-1'
	assert captured['experiment_run_id'] == 'run-2'
	assert captured['experiment_work_id'] == 'OL1'
	assert captured['experiment_system'] == 'agent'
	assert captured['provider'] == provider.value


def test_agent_reraises_service_error(monkeypatch) -> None:
	_trace_context(monkeypatch, agent)
	error = RuntimeError('provider response detail')

	class FailingAgentService:
		async def verify_book(self, _request):
			raise error

	monkeypatch.setattr(agent, 'AgentService', lambda _: FailingAgentService())

	with pytest.raises(RuntimeError) as raised:
		asyncio.run(
			agent.verify_book(
				make_request(),
				SimpleNamespace(headers={}),
				Response(),
				make_settings(),
			)
		)

	assert raised.value is error
