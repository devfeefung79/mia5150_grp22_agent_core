"""The Gemini baseline returns the shared structured output (fake client, no network)."""

import json
from types import SimpleNamespace

from app.schemas.book import BookClassifierResult
from app.schemas.book import BookClassifierResultEnum as Label
from app.services import google_ai_service
from tests.fakes import assessment, make_request, make_settings


class FakeInteractions:
	def __init__(self, output: dict):
		self.output = output
		self.kwargs: dict = {}

	def create(self, **kwargs):
		self.kwargs = kwargs
		usage = SimpleNamespace(total_input_tokens=100, total_output_tokens=50, total_tokens=150)
		return iter(
			[
				SimpleNamespace(
					event_type='step.delta',
					delta=SimpleNamespace(type='text', text=json.dumps(self.output)),
				),
				SimpleNamespace(
					event_type='interaction.completed', interaction=SimpleNamespace(usage=usage)
				),
			]
		)


def test_baseline_returns_the_shared_structured_output(monkeypatch) -> None:
	interactions = FakeInteractions(assessment(flag='green', label=0, confidence=0.8))
	monkeypatch.setattr(
		google_ai_service.genai,
		'Client',
		lambda api_key: SimpleNamespace(interactions=interactions),
	)

	response = google_ai_service.GoogleAIService(make_settings()).classify_book(make_request())

	assert isinstance(response.result, BookClassifierResult)
	assert response.result.label == Label.LEGITIMATE
	assert interactions.kwargs['response_format'] == BookClassifierResult.model_json_schema()
	assert interactions.kwargs['api_version'] == 'v1beta'
	assert 'Codebook' in interactions.kwargs['input']
