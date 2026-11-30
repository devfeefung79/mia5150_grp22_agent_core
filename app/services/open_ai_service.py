import json
import logging
from time import perf_counter

from openai import OpenAI

from app.core.config import Settings
from app.core.observability import log_duration, trace_generation
from app.schemas.book import (
	BookClassifierMetrics,
	BookClassifierRequest,
	BookClassifierResponse,
	BookClassifierResult,
)
from app.schemas.openai import ChatCompletionUsage

OPENAI_MAX_OUTPUT_TOKENS = 16_384


class OpenAIService:
	def __init__(self, settings: Settings):
		self.client = OpenAI(api_key=settings.openai_api_key.get_secret_value())
		self.settings = settings

	def classify_book(self, request: BookClassifierRequest) -> BookClassifierResponse:
		book = request.book_metadata

		trace_input = {'system_prompt': self.settings.system_prompt, 'book': book}
		started_at = perf_counter()
		with trace_generation(
			self.settings, 'generate-classification', self.settings.openai_model, trace_input
		) as generation:
			with log_duration(
				logging.getLogger(__name__),
				'provider_call_completed',
				provider='openai',
				model=self.settings.openai_model,
			):
				response = self.client.responses.parse(
					model=self.settings.openai_model,
					input=[
						{
							'role': 'system',
							'content': [
								{'type': 'input_text', 'text': self.settings.system_prompt}
							],
						},
						{
							'role': 'user',
							'content': [
								{
									'type': 'input_text',
									'text': f'Book metadata: {json.dumps(book, ensure_ascii=True)}',
								}
							],
						},
					],
					max_output_tokens=min(self.settings.max_tokens, OPENAI_MAX_OUTPUT_TOKENS),
					top_p=self.settings.top_p,
					temperature=self.settings.temperature,
					text_format=BookClassifierResult,
				)
			result = getattr(response, 'output_parsed', None)
			if result is None:
				raise ValueError('OpenAI returned no book classification content.')
			usage = getattr(response, 'usage', None)
			usage_summary = (
				ChatCompletionUsage(
					prompt_tokens=usage.input_tokens,
					completion_tokens=usage.output_tokens,
					total_tokens=usage.total_tokens,
				)
				if usage is not None
				else None
			)
			if generation is not None:
				generation.update(
					output=result.model_dump(mode='json'),
					usage_details={
						'input_tokens': getattr(usage, 'input_tokens', 0),
						'output_tokens': getattr(usage, 'output_tokens', 0),
					},
				)

		return BookClassifierResponse(
			book=request.book_metadata,
			result=result,
			usage=usage_summary,
			metrics=BookClassifierMetrics(
				time_to_completion_ms=round((perf_counter() - started_at) * 1000, 2)
			),
		)
