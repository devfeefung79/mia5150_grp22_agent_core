from enum import Enum, IntEnum

from pydantic import BaseModel, Field

from app.schemas.anthropic_ai import AnthropicUsage
from app.schemas.google_ai import GoogleUsageMetadata
from app.schemas.openai import ChatCompletionUsage


class BookClassifierResultEnum(IntEnum):
	LEGITIMATE = 0
	ILLEGITIMATE = 1
	UNKNOWN = 2


class LLMProviderEnum(str, Enum):
	OPENAI = 'openai'
	ANTHROPIC = 'anthropic'
	GOOGLE = 'google'


class BookAuthor(BaseModel):
	author_id: str
	name: str


class RelatedBook(BaseModel):
	work_id: str
	title: str
	publication_years: list[int]
	first_publication_year: int


class AuthorWorks(BaseModel):
	author_id: str
	name: str
	works: list[RelatedBook]


class PublisherAuthorCount(BaseModel):
	author_id: str
	author: str
	number_of_books: int


class PublisherAnalysis(BaseModel):
	publisher: str
	authors: list[PublisherAuthorCount]


class SourceDumps(BaseModel):
	authors: str
	works: str
	editions: str


class BookMetadata(BaseModel):
	work_id: str
	title: str
	authors: list[BookAuthor]
	genre_or_subjects: list[str] | None
	publication_years: list[int]
	first_publication_year: int
	publishing_houses: list[str] | None
	other_works_by_author: list[AuthorWorks] | None
	publisher_analysis: list[PublisherAnalysis] | None
	notes: list[str] | None
	source_dumps: SourceDumps | None


class BookClassifierRequest(BaseModel):
	provider: LLMProviderEnum
	book_metadata: BookMetadata


class BookClassifierResult(BaseModel):
	label: BookClassifierResultEnum
	confidence_score: float = Field(ge=0, le=1)
	evidence: str | None = Field(default=None, max_length=12000)


class BookClassifierResponse(BaseModel):
	book: BookMetadata
	result: BookClassifierResult
	usage: ChatCompletionUsage | GoogleUsageMetadata | AnthropicUsage | None
