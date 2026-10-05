import json
import logging

from google import genai
from google.genai.errors import APIError

from app.core.config import Settings
from app.schemas.book import BookClassifierRequest, BookClassifierResponse

logger = logging.getLogger(__name__)


class GoogleAIService:
	def __init__(self, settings: Settings):
		self.client = genai.Client(api_key=settings.gemini_api_key.get_secret_value())
		self.settings = settings

	def classify_book(self, request: BookClassifierRequest) -> BookClassifierResponse:
		try:
			book = request.model_dump(exclude={'provider'})
			prompt = f'{self.settings.system_prompt}\n\nBook metadata: {json.dumps(book, ensure_ascii=True)}'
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
			logger.debug('Google AI raw response: %s', response)
			output_text = response.output_text
			if not output_text:
				raise ValueError('Google AI returned no book classification content.')
			logger.debug('Google AI response: %s', output_text)
			return BookClassifierResponse.model_validate_json(output_text)
		except APIError as e:
			logger.error(f'Google API error: {e}')
			raise RuntimeError(f'Gemini API error occurred (status {e.code}): {e.message}') from e
		except Exception as e:
			logger.error(f'Unexpected error: {e}')
			raise RuntimeError(f'An unexpected error occurred: {str(e)}') from e
