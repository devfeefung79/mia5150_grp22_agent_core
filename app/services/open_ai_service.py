import json
import logging

from openai import OpenAI

from app.core.config import Settings
from app.core.observability import log_duration
from app.schemas.book import BookClassifierRequest, BookClassifierResponse


class OpenAIService:
	def __init__(self, settings: Settings):
		self.client = OpenAI(api_key=settings.openai_api_key.get_secret_value())
		self.settings = settings

	def classify_book(self, request: BookClassifierRequest) -> BookClassifierResponse:
		book = request.model_dump(exclude={'provider'})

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
						'content': [{'type': 'input_text', 'text': self.settings.system_prompt}],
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
				max_tokens=self.settings.max_tokens,
				top_p=self.settings.top_p,
				top_k=self.settings.top_k,
				temperature=self.settings.temperature,
				tool_choice='none',
				text_format=BookClassifierResponse,
			)

		return response
