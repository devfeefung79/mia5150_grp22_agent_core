from typing import Literal

from pydantic import BaseModel, Field


class AnthropicMessage(BaseModel):
	role: Literal['user', 'assistant']
	content: str


class AnthropicRequest(BaseModel):
	model: str = Field(min_length=1)
	max_tokens: int = Field(gt=0)
	messages: list[AnthropicMessage] = Field(min_length=1)
	system: str | None = None
	temperature: float | None = Field(default=None, ge=0, le=1)
	top_p: float | None = Field(default=None, ge=0, le=1)
	top_k: int | None = Field(default=None, gt=0)
	stop_sequences: list[str] | None = None


class AnthropicTextBlock(BaseModel):
	type: Literal['text'] = 'text'
	text: str


class AnthropicUsage(BaseModel):
	input_tokens: int = Field(ge=0)
	output_tokens: int = Field(ge=0)


class AnthropicResponse(BaseModel):
	id: str
	type: Literal['message'] = 'message'
	role: Literal['assistant'] = 'assistant'
	content: list[AnthropicTextBlock]
	model: str
	stop_reason: str | None
	stop_sequence: str | None = None
	usage: AnthropicUsage
