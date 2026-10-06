import json
import logging

from google import genai
from google.genai.errors import APIError

from app.core.config import Settings
from app.core.observability import log_duration
from app.schemas.book import BookClassifierRequest, BookClassifierResponse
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
			with log_duration(
				logger,
				'provider_call_completed',
				provider='google',
				model=self.settings.gemini_model,
			):
				response = self.client.interactions.create(
					model=f'models/{self.settings.gemini_model}',
					input=prompt,
					generation_config={
						'max_output_tokens': self.settings.max_tokens,
						# 'thinking_level': 'low',
						'thinking_summaries': 'none',
						'tool_choice': 'none',
					},
					response_format=BookClassifierResponse.model_json_schema(),
					response_mime_type='application/json',
				)
			output_text = response.output_text

			meta = getattr(response, 'usage_metadata', None)

			usage = GoogleUsageMetadata(
				prompt_tokens=getattr(meta, 'prompt_token_count', None),
				completion_tokens=getattr(meta, 'candidates_token_count', None),
				total_tokens=getattr(meta, 'total_token_count', None),
				thoughts_tokens=getattr(meta, 'thoughts_token_count', None),
				prompt_tokens_details=getattr(meta, 'prompt_tokens_details', None),
				completion_tokens_details=getattr(meta, 'candidates_tokens_details', None),
			)

			if not output_text:
				raise ValueError('Google AI returned no book classification content.')
			classification = json.loads(output_text)
			classification['usage'] = usage
			return BookClassifierResponse.model_validate(classification)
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
