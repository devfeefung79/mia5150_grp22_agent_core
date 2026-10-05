from enum import Enum, IntEnum

from pydantic import BaseModel, Field


class BookClassifierIsOriginalEnum(IntEnum):
	NO = 0
	YES = 1
	UNCERTAIN = 2


class LLMProviderEnum(str, Enum):
	OPENAI = 'openai'
	ANTHROPIC = 'anthropic'
	GOOGLE = 'google'


class BookMetadata(BaseModel):
	title: str = Field(min_length=1, max_length=1000)
	authors: str = Field(min_length=1, max_length=1000)
	isbn_10: str | None = Field(default=None, max_length=32)
	isbn_13: str | None = Field(default=None, max_length=32)
	publisher: str | None = Field(default=None, max_length=500)
	published_year: int | None = Field(default=None, ge=1)
	category: str | None = Field(default=None, max_length=500)
	description: str | None = Field(default=None, max_length=12000)


class BookClassifierRequest(BookMetadata):
	provider: LLMProviderEnum


class BookClassifierResponse(BookMetadata):
	is_original: BookClassifierIsOriginalEnum
	confidence_score: float = Field(ge=0, le=1)
	evidence: str | None = Field(default=None, max_length=12000)
