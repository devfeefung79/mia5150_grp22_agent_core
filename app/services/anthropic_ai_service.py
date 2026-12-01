import json
import logging
from time import perf_counter

from anthropic import Anthropic, transform_schema

from app.core.config import Settings
from app.core.observability import log_duration, trace_generation
from app.schemas.anthropic_ai import AnthropicUsage
from app.schemas.book import (
	BookClassifierMetrics,
	BookClassifierRequest,
	BookClassifierResponse,
	BookClassifierResult,
)


class AnthropicAIService:
	def __init__(self, settings: Settings):
		self.client = Anthropic(api_key=settings.claude_api_key.get_secret_value())
		self.settings = settings

	def classify_book(self, request: BookClassifierRequest) -> BookClassifierResponse:
		book = request.model_dump(exclude={'provider'})
		trace_input = {'system_prompt': self.settings.system_prompt, 'book': book}
		started_at = perf_counter()
		with trace_generation(
			self.settings, 'generate-classification', self.settings.claude_model, trace_input
		) as generation:
			with (
				log_duration(
					logging.getLogger(__name__),
					'provider_call_completed',
					provider='anthropic',
					model=self.settings.claude_model,
				),
				self.client.messages.stream(
					model=self.settings.claude_model,
					messages=[
						{
							'role': 'user',
							'content': f'Book metadata: {json.dumps(book, ensure_ascii=True)}',
						},
					],
					system=self.settings.system_prompt,
					max_tokens=self.settings.max_tokens,
					# Omit thinking configuration to use Haiku 5.5's adaptive default.
					tool_choice={'type': 'none'},
					output_config={
						'format': {
							'type': 'json_schema',
							'schema': transform_schema(BookClassifierResult),
						}
					},
				) as stream,
			):
				message = stream.get_final_message()
			completed_at = perf_counter()
			output_text = ''.join(
				block.text for block in message.content if getattr(block, 'type', None) == 'text'
			)
			if not output_text:
				raise ValueError('Anthropic returned no book classification content.')
			result = BookClassifierResult.model_validate_json(output_text)
			usage = AnthropicUsage(
				input_tokens=message.usage.input_tokens,
				output_tokens=message.usage.output_tokens,
			)
			if generation is not None:
				generation.update(
					output=result.model_dump(mode='json'),
					usage_details={
						'input_tokens': usage.input_tokens,
						'output_tokens': usage.output_tokens,
					},
				)
		return BookClassifierResponse(
			book=request.book_metadata,
			result=result,
			usage=usage,
			metrics=BookClassifierMetrics(
				time_to_first_output_ms=None,
				time_to_completion_ms=round((completed_at - started_at) * 1000, 2),
			),
		)
