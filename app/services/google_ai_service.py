from typing import Any

from google import genai
from google.genai import types


class GoogleAIService:
	def __init__(self, api_key: str, model: str = 'gemini-2.5-flash-lite'):
		self.client = genai.Client(api_key=api_key)
		self.model = model

	def generate_response(
		self,
		contents: str | list[dict[str, Any]],
		*,
		model: str | None = None,
		system_instruction: str | None = None,
		generation_config: dict[str, Any] | None = None,
	) -> types.GenerateContentResponse:
		config_values = dict(generation_config or {})
		if system_instruction is not None:
			config_values['system_instruction'] = system_instruction
		config = types.GenerateContentConfig(**config_values) if config_values else None
		return self.client.models.generate_content(
			model=model or self.model,
			contents=contents,
			config=config,
		)
