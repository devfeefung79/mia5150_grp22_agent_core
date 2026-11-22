import json
import logging
from collections.abc import Sequence
from time import perf_counter
from typing import Any

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import BaseTool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.errors import GraphRecursionError

from app.core.config import Settings
from app.core.observability import log_duration
from app.mcp.client import MCPClient
from app.prompts.agent import AGENT_SYSTEM_PROMPT
from app.schemas.audit import (
	AgentBookVerifyResponse,
	AgentMetrics,
	AgentResult,
	BookAudit,
	ToolCallRecord,
	label_from_audit,
)
from app.schemas.book import BookClassifierRequest, BookClassifierResultEnum

logger = logging.getLogger(__name__)

# When structured output falls back to tool calling, LangChain adds a tool named after the
# response schema. It is not a real tool, so it is left out of the tool metrics and trace.
STRUCTURED_OUTPUT_TOOL = BookAudit.__name__


class AgentService:
	"""ReAct-style agent: Gemini plus tools, returning the six codebook flags."""

	def __init__(
		self,
		settings: Settings,
		model: BaseChatModel | None = None,
		tools: Sequence[BaseTool] | None = None,
	):
		self.settings = settings
		self.model = model or ChatGoogleGenerativeAI(
			model=settings.gemini_model,
			google_api_key=settings.gemini_api_key.get_secret_value(),
			max_output_tokens=settings.max_tokens,
			# Same generation settings as the baseline. Passing temperature explicitly (even None)
			# stops LangChain from applying its own 0.7 default on older Gemini models.
			thinking_level=settings.gemini_thinking_level or None,
			temperature=settings.gemini_temperature,
		)
		self._tools = list(tools) if tools is not None else None

	async def verify_book(self, request: BookClassifierRequest) -> AgentBookVerifyResponse:
		if self._tools is not None:
			return await self._run(request, self._tools)
		# One MCP session per book, so a stdio server starts once rather than once per tool call.
		# MCP_URL, if set, points at an already running HTTP server instead.
		async with MCPClient(self.settings.mcp_url).session_tools() as tools:
			return await self._run(request, tools)

	async def _run(
		self, request: BookClassifierRequest, tools: list[BaseTool]
	) -> AgentBookVerifyResponse:
		agent = create_agent(
			self.model,
			tools=tools,
			system_prompt=AGENT_SYSTEM_PROMPT,
			response_format=BookAudit,
		)
		# Same input as the baseline (GoogleAIService), so tool access is the only difference.
		book = request.model_dump(exclude={'provider'})
		prompt = f'Book metadata: {json.dumps(book, ensure_ascii=True)}'

		state: dict[str, Any] = {}
		budget_exhausted = False
		started_at = perf_counter()
		with log_duration(
			logger,
			'agent_run_completed',
			provider='google',
			model=self.settings.gemini_model,
		):
			try:
				# stream_mode='values' yields the full state after every step, so the trace and
				# metrics survive even when the step budget runs out.
				async for state in agent.astream(
					{'messages': [{'role': 'user', 'content': prompt}]},
					config={'recursion_limit': self.settings.agent_max_steps},
					stream_mode='values',
				):
					pass
			except GraphRecursionError:
				budget_exhausted = True
		elapsed_ms = round((perf_counter() - started_at) * 1000, 2)

		audit = state.get('structured_response')
		if not isinstance(audit, BookAudit):
			audit = None
		# No audit (for example, the step budget ran out) means the evidence was insufficient.
		label = label_from_audit(audit) if audit else BookClassifierResultEnum.UNKNOWN
		trace, metrics = _summarize(state.get('messages', []), elapsed_ms, budget_exhausted)

		return AgentBookVerifyResponse(
			book=request.book_metadata,
			result=AgentResult(label=label, audit=audit),
			metrics=metrics,
			tool_trace=trace,
		)


def _summarize(
	messages: list[Any], elapsed_ms: float, budget_exhausted: bool
) -> tuple[list[ToolCallRecord], AgentMetrics]:
	ai_messages = [m for m in messages if isinstance(m, AIMessage)]
	trace = [
		ToolCallRecord(name=call['name'], args=call.get('args') or {})
		for message in ai_messages
		for call in message.tool_calls
		if call['name'] != STRUCTURED_OUTPUT_TOOL
	]
	tool_results = [
		m for m in messages if isinstance(m, ToolMessage) and m.name != STRUCTURED_OUTPUT_TOOL
	]
	usage = [m.usage_metadata for m in ai_messages if m.usage_metadata]

	def total(key: str) -> int | None:
		return sum(u.get(key, 0) for u in usage) if usage else None

	metrics = AgentMetrics(
		llm_calls=len(ai_messages),
		tool_calls=len(tool_results),
		input_tokens=total('input_tokens'),
		output_tokens=total('output_tokens'),
		total_tokens=total('total_tokens'),
		time_to_completion_ms=elapsed_ms,
		budget_exhausted=budget_exhausted,
	)
	return trace, metrics
