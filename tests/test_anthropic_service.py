import json
from types import SimpleNamespace

import pytest

from app.schemas.book import BookClassifierRequest, BookClassifierResult
from app.services import anthropic_ai_service
from tests.fakes import assessment, make_settings


def test_anthropic_model_defaults_to_haiku_5_5(monkeypatch: pytest.MonkeyPatch) -> None:
	monkeypatch.delenv('CLAUDE_API_MODEL', raising=False)
	assert make_settings().claude_model == 'claude-haiku-5-5'


class FakeMessages:
	def __init__(self, content: str | None):
		self.content = content
		self.kwargs: dict = {}

	def create(self, **kwargs):
		self.kwargs = kwargs
		content = (
			[SimpleNamespace(type='text', text=self.content)] if self.content is not None else []
		)
		return SimpleNamespace(
			content=content,
			usage=SimpleNamespace(input_tokens=42, output_tokens=17),
		)


def test_anthropic_service_returns_shared_classification(monkeypatch: pytest.MonkeyPatch) -> None:
	messages = FakeMessages(json.dumps(assessment(flag='green', label=0, confidence=0.8)))
	monkeypatch.setattr(
		anthropic_ai_service,
		'Anthropic',
		lambda api_key: SimpleNamespace(messages=messages),
	)
	settings = make_settings(CLAUDE_API_MODEL='claude-test')
	request = BookClassifierRequest(
		provider='anthropic',
		book_metadata={'work_id': 'OL1', 'title': 'Example'},
	)

	response = anthropic_ai_service.AnthropicAIService(settings).classify_book(request)

	assert isinstance(response.result, BookClassifierResult)
	assert response.result.label == 0
	assert response.book == request.book_metadata
	assert response.usage.model_dump() == {'input_tokens': 42, 'output_tokens': 17}
	assert response.metrics is not None and response.metrics.time_to_completion_ms >= 0
	assert messages.kwargs['model'] == 'claude-test'
	assert messages.kwargs['system'] == settings.system_prompt
	assert messages.kwargs['messages'][0]['role'] == 'user'
	assert messages.kwargs['output_config']['format']['schema'] == (
		BookClassifierResult.model_json_schema()
	)


def test_anthropic_service_rejects_empty_text_response(monkeypatch: pytest.MonkeyPatch) -> None:
	messages = FakeMessages(None)
	monkeypatch.setattr(
		anthropic_ai_service,
		'Anthropic',
		lambda api_key: SimpleNamespace(messages=messages),
	)

	with pytest.raises(ValueError, match='Anthropic returned no book classification content'):
		anthropic_ai_service.AnthropicAIService(make_settings()).classify_book(
			BookClassifierRequest(provider='anthropic', book_metadata={'work_id': 'OL1'})
		)
