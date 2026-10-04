from typing import Literal

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
	role: Literal['system', 'developer', 'user', 'assistant']
	content: str


class ChatCompletionRequest(BaseModel):
	model: str = Field(min_length=1)
	messages: list[ChatMessage] = Field(min_length=1)
	max_tokens: int | None = Field(default=None, gt=0)
	temperature: float | None = Field(default=None, ge=0, le=2)
	top_p: float | None = Field(default=None, gt=0, le=1)
	stream: bool = False


class ChatCompletionChoiceMessage(BaseModel):
	role: Literal['assistant'] = 'assistant'
	content: str | None


class ChatCompletionChoice(BaseModel):
	index: int = Field(ge=0)
	message: ChatCompletionChoiceMessage
	finish_reason: str | None


class ChatCompletionUsage(BaseModel):
	prompt_tokens: int = Field(ge=0)
	completion_tokens: int = Field(ge=0)
	total_tokens: int = Field(ge=0)


class ChatCompletionResponse(BaseModel):
	id: str
	object: Literal['chat.completion'] = 'chat.completion'
	created: int = Field(ge=0)
	model: str
	choices: list[ChatCompletionChoice]
	usage: ChatCompletionUsage | None = None
