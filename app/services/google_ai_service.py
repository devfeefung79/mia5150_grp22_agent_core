import json
import logging
from time import perf_counter

from google import genai
from google.genai.errors import APIError

from app.core.config import Settings
from app.core.observability import log_duration, trace_generation
from app.schemas.book import (
	BookClassifierMetrics,
	BookClassifierRequest,
	BookClassifierResponse,
	BookClassifierResult,
)
from app.schemas.google_ai import GoogleUsageMetadata

logger = logging.getLogger(__name__)


class GoogleAIService:
	def __init__(self, settings: Settings):
		self.client = genai.Client(api_key=settings.gemini_api_key.get_secret_value())
		self.settings = settings

	def classify_book(self, request: BookClassifierRequest) -> BookClassifierResponse:
		try:
			book = request.model_dump(exclude={'provider'})
			prompt = f'{self.settings.system_prompt}\n\nBook metadata: {json.dumps(book, ensure_ascii=True)}'
			started_at = perf_counter()
			first_output_at: float | None = None
			completed_at: float | None = None
			output_parts: list[str] = []
			meta = None
			with trace_generation(
				self.settings,
				'generate-classification',
				self.settings.gemini_model,
				{'system_prompt': self.settings.system_prompt, 'book': book},
			) as generation:
				with log_duration(
					logger,
					'provider_call_completed',
					provider='google',
					model=self.settings.gemini_model,
				):
					stream = self.client.interactions.create(
						# response_mime_type (needed with response_format) is only accepted on v1beta,
						# and newer google-genai releases default to v1.
						api_version='v1beta',
						model=f'models/{self.settings.gemini_model}',
						input=prompt,
						generation_config={
							'max_output_tokens': self.settings.max_tokens,
							'thinking_summaries': 'none',
							'tool_choice': 'none',
						},
						response_format=BookClassifierResult.model_json_schema(),
						response_mime_type='application/json',
						stream=True,
					)

					for event in stream:
						event_type = getattr(event, 'event_type', None)
						if event_type == 'error':
							raise RuntimeError('Gemini interaction stream returned an error event.')
						if event_type == 'step.delta':
							delta = getattr(event, 'delta', None)
							if getattr(delta, 'type', None) == 'text':
								if first_output_at is None:
									first_output_at = perf_counter()
								output_parts.append(delta.text)
						elif event_type == 'interaction.completed':
							completed_at = perf_counter()
							meta = getattr(getattr(event, 'interaction', None), 'usage', None)
				usage = GoogleUsageMetadata(
					prompt_tokens=getattr(meta, 'total_input_tokens', None),
					completion_tokens=getattr(meta, 'total_output_tokens', None),
					total_tokens=getattr(meta, 'total_tokens', None),
					thoughts_tokens=getattr(meta, 'total_thought_tokens', None),
					prompt_tokens_details=getattr(meta, 'input_tokens_by_modality', None),
					completion_tokens_details=getattr(meta, 'output_tokens_by_modality', None),
				)

				if completed_at is None:
					raise ValueError('Google AI interaction stream ended before completion.')
				output_text = ''.join(output_parts)
				if not output_text:
					raise ValueError('Google AI returned no book classification content.')
				result = BookClassifierResult.model_validate_json(output_text)
				if generation is not None:
					generation.update(
						output=result.model_dump(mode='json'),
						usage_details={
							'input_tokens': usage.prompt_tokens or 0,
							'output_tokens': usage.completion_tokens or 0,
						},
					)
				return BookClassifierResponse(
					book=request.book_metadata,
					result=result,
					usage=usage,
					metrics=BookClassifierMetrics(
						time_to_first_output_ms=(
							round((first_output_at - started_at) * 1000, 2)
							if first_output_at is not None
							else None
						),
						time_to_completion_ms=round((completed_at - started_at) * 1000, 2),
					),
				)
		except APIError as e:
			logger.error(
				'google_ai_api_error',
				extra={'provider': 'google', 'status_code': e.code},
			)
			raise RuntimeError(f'Gemini API error occurred (status {e.code}): {e.message}') from e
		except Exception as e:
			logger.error(
				'google_ai_unexpected_error',
				extra={'provider': 'google', 'error_type': type(e).__name__},
			)
			raise RuntimeError(f'An unexpected error occurred: {str(e)}') from e
