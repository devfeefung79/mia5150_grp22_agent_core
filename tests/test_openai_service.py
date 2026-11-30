from types import SimpleNamespace

import pytest

from app.schemas.book import BookClassifierResult
from app.services import open_ai_service
from tests.fakes import assessment, make_request, make_settings


def test_openai_model_defaults_to_gpt_4_1_mini(monkeypatch: pytest.MonkeyPatch) -> None:
	monkeypatch.delenv('OPENAI_MODEL', raising=False)

	assert make_settings().openai_model == 'gpt-4.1-mini'


def test_openai_service_returns_classification_response(monkeypatch: pytest.MonkeyPatch) -> None:
	captured = {}
	result = BookClassifierResult.model_validate(assessment(label=1))
	parsed_response = SimpleNamespace(
		output_parsed=result,
		usage=SimpleNamespace(input_tokens=12, output_tokens=8, total_tokens=20),
	)

	class FakeResponses:
		def parse(self, **kwargs):
			captured.update(kwargs)
			return parsed_response

	class FakeOpenAI:
		def __init__(self, *, api_key: str):
			assert api_key == 'test'
			self.responses = FakeResponses()

	monkeypatch.setattr(open_ai_service, 'OpenAI', FakeOpenAI)
	service = open_ai_service.OpenAIService(make_settings(OPENAI_MODEL='gpt-4o-mini'))

	response = service.classify_book(make_request())

	assert response.book == make_request().book_metadata
	assert response.result == result
	assert response.usage.model_dump() == {
		'prompt_tokens': 12,
		'completion_tokens': 8,
		'total_tokens': 20,
	}
	assert response.metrics is not None
	assert response.metrics.time_to_completion_ms >= 0
	assert captured['model'] == 'gpt-4o-mini'
	assert captured['max_output_tokens'] == 16_384
	assert 'max_tokens' not in captured
	assert 'top_k' not in captured
	assert captured['text_format'] is BookClassifierResult


def test_openai_service_respects_a_lower_configured_token_cap(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	captured = {}
	result = BookClassifierResult.model_validate(assessment())

	class FakeResponses:
		def parse(self, **kwargs):
			captured.update(kwargs)
			return SimpleNamespace(output_parsed=result, usage=None)

	class FakeOpenAI:
		def __init__(self, *, api_key: str):
			self.responses = FakeResponses()

	monkeypatch.setattr(open_ai_service, 'OpenAI', FakeOpenAI)
	service = open_ai_service.OpenAIService(make_settings(MAX_TOKENS=1200))

	service.classify_book(make_request())

	assert captured['max_output_tokens'] == 1200


def test_openai_service_rejects_empty_classification(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	class FakeResponses:
		def parse(self, **kwargs):
			return SimpleNamespace(output_parsed=None, usage=None)

	class FakeOpenAI:
		def __init__(self, *, api_key: str):
			self.responses = FakeResponses()

	monkeypatch.setattr(open_ai_service, 'OpenAI', FakeOpenAI)
	service = open_ai_service.OpenAIService(make_settings())

	with pytest.raises(ValueError, match='OpenAI returned no book classification content'):
		service.classify_book(make_request())
