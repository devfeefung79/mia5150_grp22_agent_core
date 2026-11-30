from enum import Enum, IntEnum

from pydantic import BaseModel, Field

from app.schemas.anthropic_ai import AnthropicUsage
from app.schemas.google_ai import GoogleUsageMetadata
from app.schemas.openai import ChatCompletionUsage
from app.schemas.run_config import RunConfig


class BookClassifierResultEnum(IntEnum):
	LEGITIMATE = 0
	ILLEGITIMATE = 1
	UNKNOWN = 2


class LLMProviderEnum(str, Enum):
	OPENAI = 'openai'
	ANTHROPIC = 'anthropic'
	GOOGLE = 'google'
	OPENCODE = 'opencode'


class OpenCodeModelEnum(str, Enum):
	DEEPSEEK_V4_1_FLASH = 'deepseek-v4.1-flash'
	QWEN_3_8_FLASH = 'qwen3.8-flash'
	GLM_5_3_FLASH = 'glm-5.3-flash'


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
	author: str | None = None
	number_of_books: int


class PublisherAnalysis(BaseModel):
	publisher: str
	authors: list[PublisherAuthorCount]


class SourceDumps(BaseModel):
	authors: str | None = None
	works: str | None = None
	editions: str | None = None


# class BookMetadata(BaseModel):
# 	work_id: str
# 	title: str
# 	authors: list[BookAuthor]
# 	genre_or_subjects: list[str] | None = None
# 	publication_years: list[int]
# 	first_publication_year: int
# 	publishing_houses: list[str] | None = None
# 	other_works_by_author: list[AuthorWorks] | None = None
# 	publisher_analysis: list[PublisherAnalysis] | None = None
# 	notes: list[str] | None = None
# 	source_dumps: SourceDumps | None = None


class BookClassifierRequest(BaseModel):
	provider: LLMProviderEnum
	book_metadata: dict[str, object]
	opencode_model: OpenCodeModelEnum | None = None


class Flag(str, Enum):
	RED = 'red'
	GREEN = 'green'
	NEUTRAL = 'neutral'


class CriterionAssessment(BaseModel):
	flag: Flag
	evidence: str = Field(
		description='Short justification naming the metadata field or outside source used, or '
		'saying that none was available.'
	)


# The six codebook criteria, in codebook order.
CODEBOOK_CRITERIA = (
	'publication_volume',
	'publishing_history',
	'subject_diversity',
	'publisher_credibility',
	'author_credibility',
	'independent_recognition',
)


class BookClassifierResult(BaseModel):
	"""Structured output shared by the baseline and the agent.

	Field order matters: the model assesses the six codebook criteria first, then explains its
	overall judgment, and only then commits to a label. The label comes directly from the model.
	"""

	publication_volume: CriterionAssessment
	publishing_history: CriterionAssessment
	subject_diversity: CriterionAssessment
	publisher_credibility: CriterionAssessment
	author_credibility: CriterionAssessment
	independent_recognition: CriterionAssessment
	rationale: str = Field(description='Overall judgment that weighs the six criteria together.')
	# A plain integer, not BookClassifierResultEnum: Gemini rejects integer enums in tool
	# schemas, which LangChain uses for structured output on older Gemini models.
	label: int = Field(
		ge=0, le=2, description='0 = likely legitimate, 1 = likely illegitimate, 2 = unknown.'
	)
	confidence_score: float = Field(
		ge=0, le=1, description='Confidence in the label, from 0 (none) to 1 (certain).'
	)


class BookClassifierMetrics(BaseModel):
	time_to_first_output_ms: float | None = Field(default=None, ge=0)
	time_to_completion_ms: float = Field(ge=0)


class BookClassifierResponse(BaseModel):
	book: dict[str, object]
	result: BookClassifierResult
	usage: ChatCompletionUsage | GoogleUsageMetadata | AnthropicUsage | None
	metrics: BookClassifierMetrics | None = None
	run_config: RunConfig | None = None
