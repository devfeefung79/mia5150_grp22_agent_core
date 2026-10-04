import anthropic
from anthropic.types import Message, MessageParam


class AnthropicAIService:
	def __init__(self, api_key: str, model: str = 'claude-3-5-sonnet-20241022'):
		self.model = model
		self.client = self.initialize_client(api_key)

	def initialize_client(self, api_key: str):
		return anthropic.Anthropic(api_key=api_key)

	def generate_response(
		self,
		messages: list[MessageParam],
		*,
		model: str | None = None,
		max_tokens: int = 300,
		system: str | None = None,
		temperature: float | None = None,
		top_p: float | None = None,
		top_k: int | None = None,
		stop_sequences: list[str] | None = None,
	) -> Message:
		request_options: dict[str, object] = {}
		if system is not None:
			request_options['system'] = system
		if temperature is not None:
			request_options['temperature'] = temperature
		if top_p is not None:
			request_options['top_p'] = top_p
		if top_k is not None:
			request_options['top_k'] = top_k
		if stop_sequences is not None:
			request_options['stop_sequences'] = stop_sequences
		return self.client.messages.create(
			model=model or self.model,
			max_tokens=max_tokens,
			messages=messages,
			**request_options,
		)
