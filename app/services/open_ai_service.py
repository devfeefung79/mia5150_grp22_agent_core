from openai import OpenAI
from openai.types.chat import ChatCompletion, ChatCompletionMessageParam


class OpenAIService:
	def __init__(self, api_key: str):
		self.client = OpenAI(api_key=api_key)

	def generate_chat_completion(
		self,
		messages: list[ChatCompletionMessageParam],
		model: str,
		max_tokens: int,
		temperature: float | None = None,
		top_p: float | None = None,
	) -> ChatCompletion:
		request_options: dict[str, object] = {
			'model': model,
			'messages': messages,
			'max_tokens': max_tokens,
		}
		if temperature is not None:
			request_options['temperature'] = temperature
		if top_p is not None:
			request_options['top_p'] = top_p
		return self.client.chat.completions.create(
			**request_options,
		)
