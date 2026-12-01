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
			generation_config = {
				'max_output_tokens': self.settings.max_tokens,
				'temperature': self.settings.temperature,
				'top_p': self.settings.top_p,
				'top_k': self.settings.top_k,
				'thinking_summaries': 'none',
				'tool_choice': 'none',
			}
			# Same thinking level as the agent (GEMINI_THINKING_LEVEL); unset leaves Gemini's default.
			if self.settings.gemini_thinking_level:
				generation_config['thinking_level'] = self.settings.gemini_thinking_level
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
					interaction = self.client.interactions.create(
						# response_mime_type (needed with response_format) is only accepted on v1beta,
						# and newer google-genai releases default to v1.
						api_version='v1beta',
						model=f'models/{self.settings.gemini_model}',
						input=prompt,
						generation_config=generation_config,
						response_format=BookClassifierResult.model_json_schema(),
						response_mime_type='application/json',
						stream=False,
					)
				completed_at = perf_counter()
				status = getattr(interaction, 'status', None)
				if status != 'completed':
					error_messages = []
					for error in getattr(interaction, 'errors', None) or []:
						if isinstance(error, dict):
							error_code = error.get('code')
							error_message = error.get('message')
						else:
							error_code = getattr(error, 'code', None)
							error_message = getattr(error, 'message', None)
						if error_code or error_message:
							error_messages.append(
								': '.join(
									part
									for part in (error_code, error_message)
									if isinstance(part, str) and part
								)
							)
					details = '; '.join(error_messages) or 'provider did not include error details'
					raise RuntimeError(
						f'Gemini interaction ended with status {status!r}: {details}'
					)
				meta = getattr(interaction, 'usage', None)
				usage = GoogleUsageMetadata(
					prompt_tokens=getattr(meta, 'total_input_tokens', None),
					completion_tokens=getattr(meta, 'total_output_tokens', None),
					total_tokens=getattr(meta, 'total_tokens', None),
					thoughts_tokens=getattr(meta, 'total_thought_tokens', None),
					prompt_tokens_details=getattr(meta, 'input_tokens_by_modality', None),
					completion_tokens_details=getattr(meta, 'output_tokens_by_modality', None),
				)

				output_text = getattr(interaction, 'output_text', None)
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
