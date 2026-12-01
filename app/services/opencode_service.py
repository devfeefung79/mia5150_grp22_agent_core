import json
import logging
from importlib import import_module
from time import perf_counter
from uuid import uuid4

from app.core.config import Settings
from app.core.observability import log_duration, trace_generation
from app.schemas.book import (
	BookClassifierMetrics,
	BookClassifierRequest,
	BookClassifierResponse,
	BookClassifierResult,
)
from app.schemas.openai import ChatCompletionUsage

logger = logging.getLogger(__name__)
OpenAI = import_module('openai').OpenAI


class OpenCodeAIService:
	def __init__(self, settings: Settings):
		self.client = OpenAI(
			api_key=settings.opencode_api_key.get_secret_value(),
			base_url='https://opencode.ai/inference/go/openai/v1',
			default_headers={'User-Agent': 'mia5150-agent-core/1.0'},
		)
		self.settings = settings

	def classify_book(self, request: BookClassifierRequest) -> BookClassifierResponse:
		model = (
			request.opencode_model.value
			if request.opencode_model is not None
			else self.settings.opencode_model
		)
		book = request.model_dump(exclude={'provider', 'opencode_model'})
		trace_input = {'system_prompt': self.settings.system_prompt, 'book': book}
		started_at = perf_counter()

		with trace_generation(
			self.settings, 'generate-classification', model, trace_input
		) as generation:
			with log_duration(
				logger,
				'provider_call_completed',
				provider='opencode',
				model=model,
			):
				completion = self.client.chat.completions.parse(
					model=model,
					messages=[
						{'role': 'system', 'content': self.settings.system_prompt},
						{
							'role': 'user',
							'content': f'Book metadata: {json.dumps(book, ensure_ascii=True)}',
						},
					],
					max_tokens=self.settings.max_tokens,
					top_p=self.settings.top_p,
					# The OpenAI SDK does not expose top_k; extra_body forwards it to OpenCode.
					extra_body={'top_k': self.settings.top_k},
					temperature=self.settings.temperature,
					response_format=BookClassifierResult,
					extra_headers={'x-opencode-session': f'ses_{uuid4().hex}'},
				)
			elapsed_ms = round((perf_counter() - started_at) * 1000, 2)
			choices = completion.choices
			if not choices:
				raise ValueError('OpenCode returned no book classification choices.')

			result = choices[0].message.parsed
			if result is None:
				content = choices[0].message.content
				if not content:
					raise ValueError('OpenCode returned no book classification content.')
				result = BookClassifierResult.model_validate_json(content)

			meta = completion.usage
			usage = (
				ChatCompletionUsage(
					prompt_tokens=meta.prompt_tokens,
					completion_tokens=meta.completion_tokens,
					total_tokens=meta.total_tokens,
				)
				if meta is not None
				else None
			)
			if generation is not None:
				generation.update(
					output=result.model_dump(mode='json'),
					usage_details={
						'input_tokens': usage.prompt_tokens if usage is not None else 0,
						'output_tokens': usage.completion_tokens if usage is not None else 0,
					},
				)

		return BookClassifierResponse(
			book=request.book_metadata,
			result=result,
			usage=usage,
			metrics=BookClassifierMetrics(time_to_completion_ms=elapsed_ms),
		)
