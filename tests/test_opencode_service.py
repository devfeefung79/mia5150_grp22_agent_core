import json
from types import SimpleNamespace

import pytest

from app.schemas.book import BookClassifierRequest, BookClassifierResult, OpenCodeModelEnum
from app.services import opencode_service
from tests.fakes import assessment, make_request, make_settings


class FakeCompletions:
	def __init__(self, content: str | None):
		self.content = content
		self.kwargs: dict = {}

	def parse(self, **kwargs):
		self.kwargs = kwargs
		message = SimpleNamespace(
			parsed=BookClassifierResult.model_validate(assessment()),
			content=self.content,
		)
		usage = SimpleNamespace(prompt_tokens=100, completion_tokens=50, total_tokens=150)
		return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)


def test_classify_book_uses_opencode_go_and_returns_shared_response(monkeypatch) -> None:
	completions = FakeCompletions(content=None)
	client_args: dict = {}

	def fake_openai(**kwargs):
		client_args.update(kwargs)
		return SimpleNamespace(chat=SimpleNamespace(completions=completions))

	monkeypatch.setattr(opencode_service, 'OpenAI', fake_openai)
	request = make_request().model_copy(update={'provider': 'opencode'})

	settings = make_settings()
	response = opencode_service.OpenCodeAIService(settings).classify_book(request)

	assert response.result.label == 1
	assert response.usage.prompt_tokens == 100
	assert response.metrics.time_to_completion_ms >= 0
	assert client_args['base_url'] == 'https://opencode.ai/inference/go/openai/v1'
	assert client_args['default_headers']['User-Agent'] == 'mia5150-agent-core/1.0'
	# The request names no model, so the service uses the configured default.
	assert completions.kwargs['model'] == settings.opencode_model
	assert completions.kwargs['temperature'] == settings.temperature
	assert completions.kwargs['top_p'] == settings.top_p
	assert completions.kwargs['extra_body'] == {'top_k': settings.top_k}
	assert completions.kwargs['response_format'] is BookClassifierResult
	assert completions.kwargs['extra_headers']['x-opencode-session'].startswith('ses_')
	assert 'Codebook' in completions.kwargs['messages'][0]['content']


@pytest.mark.parametrize(
	'model',
	[
		OpenCodeModelEnum.QWEN_3_8_FLASH,
		OpenCodeModelEnum.GLM_5_3_FLASH,
	],
)
def test_classify_book_uses_requested_model(model, monkeypatch) -> None:
	completions = FakeCompletions(content=None)
	monkeypatch.setattr(
		opencode_service,
		'OpenAI',
		lambda **kwargs: SimpleNamespace(chat=SimpleNamespace(completions=completions)),
	)
	request = BookClassifierRequest(
		provider='opencode',
		opencode_model=model,
		book_metadata=make_request().book_metadata,
	)

	opencode_service.OpenCodeAIService(make_settings()).classify_book(request)

	assert completions.kwargs['model'] == model.value
	assert 'opencode_model' not in completions.kwargs['messages'][1]['content']


def test_classify_book_validates_json_when_not_parsed(monkeypatch) -> None:
	completions = FakeCompletions(content=json.dumps(assessment(flag='green', label=0)))
	completions.parse = lambda **kwargs: SimpleNamespace(
		choices=[
			SimpleNamespace(message=SimpleNamespace(parsed=None, content=completions.content))
		],
		usage=None,
	)
	monkeypatch.setattr(
		opencode_service,
		'OpenAI',
		lambda **kwargs: SimpleNamespace(chat=SimpleNamespace(completions=completions)),
	)
	request = make_request().model_copy(update={'provider': 'opencode'})

	response = opencode_service.OpenCodeAIService(make_settings()).classify_book(request)

	assert response.result.label == 0
	assert response.usage is None


def test_classify_book_rejects_empty_response(monkeypatch) -> None:
	completions = FakeCompletions(content=None)
	completions.parse = lambda **kwargs: SimpleNamespace(
		choices=[SimpleNamespace(message=SimpleNamespace(parsed=None, content=None))],
		usage=None,
	)
	monkeypatch.setattr(
		opencode_service,
		'OpenAI',
		lambda **kwargs: SimpleNamespace(chat=SimpleNamespace(completions=completions)),
	)
	request = make_request().model_copy(update={'provider': 'opencode'})

	with pytest.raises(ValueError, match='no book classification content'):
		opencode_service.OpenCodeAIService(make_settings()).classify_book(request)
