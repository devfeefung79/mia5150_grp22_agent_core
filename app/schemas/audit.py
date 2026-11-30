from typing import Any

from pydantic import BaseModel, Field

from app.schemas.book import (
	CODEBOOK_CRITERIA,
	BookClassifierResult,
	BookClassifierResultEnum,
	CriterionAssessment,
	Flag,
)
from app.schemas.run_config import RunConfig


class ToolCallRecord(BaseModel):
	name: str
	args: dict[str, Any] = Field(default_factory=dict)
	output: Any | None = None
	# False when the tool returned an error; None when no result was recorded (for example, the
	# step budget ran out before the call finished).
	ok: bool | None = None


class AgentMetrics(BaseModel):
	llm_calls: int = Field(ge=0)
	tool_calls: int = Field(ge=0)
	input_tokens: int | None = None
	output_tokens: int | None = None
	total_tokens: int | None = None
	time_to_completion_ms: float = Field(ge=0)
	# Time to start the MCP tool server and load its tools. Kept out of time_to_completion_ms so
	# latency compares model and tool time only; None when tools were passed in directly.
	mcp_startup_ms: float | None = Field(default=None, ge=0)
	# True when the agent hit its step budget before producing an assessment. The result is
	# then a placeholder (label 2, all flags neutral), so evaluation can count these cases as
	# invalid completions instead of genuine "unknown" answers.
	budget_exhausted: bool = False
	# Tools the agent could call in this run (AGENT_TOOLS), so results from different tool
	# ablation arms can be told apart. Empty when the agent ran without tools.
	enabled_tools: list[str] = Field(default_factory=list)


class AgentBookVerifyResponse(BaseModel):
	book: dict[str, object]
	result: BookClassifierResult
	metrics: AgentMetrics
	tool_trace: list[ToolCallRecord] = Field(default_factory=list)
	run_config: RunConfig | None = None


def budget_exhausted_result() -> BookClassifierResult:
	"""Placeholder result for a run that hit its step budget before the model answered."""
	not_assessed = CriterionAssessment(
		flag=Flag.NEUTRAL, evidence='Not assessed: the agent ran out of steps.'
	)
	return BookClassifierResult(
		**{criterion: not_assessed for criterion in CODEBOOK_CRITERIA},
		rationale='The agent reached its step budget before producing an assessment.',
		label=BookClassifierResultEnum.UNKNOWN,
		confidence_score=0.0,
	)
