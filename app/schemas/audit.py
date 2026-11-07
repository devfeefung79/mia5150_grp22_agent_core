from enum import Enum
from typing import Any

from pydantic import BaseModel, Field

from app.schemas.book import BookClassifierResultEnum, BookMetadata


class Flag(str, Enum):
	RED = 'red'
	GREEN = 'green'
	NEUTRAL = 'neutral'


class CriterionAssessment(BaseModel):
	flag: Flag
	evidence: str = Field(
		description='Short justification citing the metadata field, tool result or URL used.'
	)


class BookAudit(BaseModel):
	"""Flags for the six codebook criteria. The final label is derived from them in code."""

	publication_volume: CriterionAssessment
	publishing_history: CriterionAssessment
	subject_diversity: CriterionAssessment
	publisher_credibility: CriterionAssessment
	author_credibility: CriterionAssessment
	independent_recognition: CriterionAssessment


def label_from_audit(audit: BookAudit) -> BookClassifierResultEnum:
	"""Apply the codebook decision rule to the six flags.

	Only criteria 4-6 (publisher, author, independent recognition) decide the label. Volume,
	publishing history and subject diversity are context and never decide it on their own.
	Change the rule here if the team amends the codebook.
	"""
	publisher = audit.publisher_credibility.flag
	author = audit.author_credibility.flag
	recognition = audit.independent_recognition.flag

	if publisher == author == recognition == Flag.RED:
		return BookClassifierResultEnum.ILLEGITIMATE
	if publisher == author == Flag.GREEN and recognition != Flag.RED:
		return BookClassifierResultEnum.LEGITIMATE
	return BookClassifierResultEnum.UNKNOWN


class ToolCallRecord(BaseModel):
	name: str
	args: dict[str, Any] = Field(default_factory=dict)


class AgentMetrics(BaseModel):
	llm_calls: int = Field(ge=0)
	tool_calls: int = Field(ge=0)
	input_tokens: int | None = None
	output_tokens: int | None = None
	total_tokens: int | None = None
	time_to_completion_ms: float = Field(ge=0)
	budget_exhausted: bool = False


class AgentResult(BaseModel):
	label: BookClassifierResultEnum
	audit: BookAudit | None = None


class AgentBookVerifyResponse(BaseModel):
	book: BookMetadata
	result: AgentResult
	metrics: AgentMetrics
	tool_trace: list[ToolCallRecord] = Field(default_factory=list)
