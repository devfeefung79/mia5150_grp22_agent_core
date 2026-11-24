import json
import logging

from anthropic import Anthropic

from app.core.config import Settings
from app.core.observability import log_duration, trace_generation
from app.schemas.book import BookClassifierRequest, BookClassifierResponse


class AnthropicAIService:
	def __init__(self, settings: Settings):
		self.client = Anthropic(api_key=settings.claude_api_key.get_secret_value())
		self.settings = settings

	def classify_book(self, request: BookClassifierRequest) -> BookClassifierResponse:
		book = request.model_dump(exclude={'provider'})
		trace_input = {'system_prompt': self.settings.system_prompt, 'book': book}
		with trace_generation(
			self.settings, 'generate-classification', self.settings.claude_model, trace_input
		) as generation:
			with log_duration(
				logging.getLogger(__name__),
				'provider_call_completed',
				provider='anthropic',
				model=self.settings.claude_model,
			):
				message = self.client.messages.create(
					model=self.settings.claude_model,
					messages=[
						{'role': 'system', 'content': self.settings.system_prompt},
						{
							'role': 'user',
							'content': f'Book metadata: {json.dumps(book, ensure_ascii=True)}',
						},
					],
					max_tokens=self.settings.max_tokens,
					thinking={'type': 'disabled'},
					tool_choice={'type': 'none'},
					output_config={
						'format': {
							'type': 'json_schema',
							'schema': BookClassifierResponse.model_json_schema(),
						}
					},
				)
			content = message.completion
			if not content:
				raise ValueError('Anthropic returned no book classification content.')
			response = BookClassifierResponse.model_validate_json(content)
			if generation is not None:
				generation.update(
					output=response.model_dump(mode='json'),
					usage_details={
						'input_tokens': message.usage.input_tokens,
						'output_tokens': message.usage.output_tokens,
					},
				)
		return response
