import json
import logging
from collections.abc import Sequence
from time import perf_counter
from typing import Any
from uuid import uuid4

from langchain.agents import create_agent
from langchain_anthropic import ChatAnthropic
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import BaseTool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from langgraph.errors import GraphRecursionError

from app.core.config import Settings
from app.core.observability import langfuse_callback, log_duration
from app.core.run_config import build_run_config
from app.mcp.client import MCPClient
from app.prompts.agent import AGENT_SYSTEM_PROMPT
from app.schemas.audit import (
	AgentBookVerifyResponse,
	AgentMetrics,
	ToolCallRecord,
	budget_exhausted_result,
)
from app.schemas.book import BookClassifierRequest, BookClassifierResult, LLMProviderEnum
from app.services.open_ai_service import OPENAI_MAX_OUTPUT_TOKENS

logger = logging.getLogger(__name__)

# When structured output falls back to tool calling, LangChain adds a tool named after the
# response schema. It is not a real tool, so it is left out of the tool metrics and trace.
STRUCTURED_OUTPUT_TOOL = BookClassifierResult.__name__


class AgentService:
	"""ReAct-style agent: a supported chat model plus MCP tools and structured book output."""

	def __init__(
		self,
		settings: Settings,
		model: BaseChatModel | None = None,
		tools: Sequence[BaseTool] | None = None,
	):
		self.settings = settings
		self.model = model
		self._tools = list(tools) if tools is not None else None

	async def verify_book(self, request: BookClassifierRequest) -> AgentBookVerifyResponse:
		model = self.model or self._create_model(request)
		wanted = self.settings.agent_tool_names
		if self._tools is not None:
			return await self._run(request, select_tools(self._tools, wanted), model)
		if wanted == frozenset():
			# AGENT_TOOLS=none: no tool server to start.
			return await self._run(request, [], model)
		# One MCP session per book, so a stdio server starts once rather than once per tool call.
		# MCP_URL, if set, points at an already running HTTP server instead.
		started_at = perf_counter()
		async with MCPClient(self.settings.mcp_url).session_tools() as tools:
			startup_ms = round((perf_counter() - started_at) * 1000, 2)
			response = await self._run(request, select_tools(tools, wanted), model)
		response.metrics.mcp_startup_ms = startup_ms
		return response

	def _create_model(self, request: BookClassifierRequest) -> BaseChatModel:
		provider = request.provider
		if provider == LLMProviderEnum.GOOGLE:
			return ChatGoogleGenerativeAI(
				model=self.settings.gemini_model,
				google_api_key=self.settings.gemini_api_key.get_secret_value(),
				max_output_tokens=self.settings.max_tokens,
				temperature=self.settings.temperature,
				top_p=self.settings.top_p,
				top_k=self.settings.top_k,
				# An empty GEMINI_THINKING_LEVEL in .env means the provider default.
				thinking_level=self.settings.gemini_thinking_level or None,
			)
		if provider == LLMProviderEnum.OPENAI:
			return ChatOpenAI(
				model=self.settings.openai_model,
				api_key=self.settings.openai_api_key.get_secret_value(),
				max_tokens=min(self.settings.max_tokens, OPENAI_MAX_OUTPUT_TOKENS),
				temperature=self.settings.temperature,
				top_p=self.settings.top_p,
			)
		if provider == LLMProviderEnum.ANTHROPIC:
			return ChatAnthropic(
				model=self.settings.claude_model,
				api_key=self.settings.claude_api_key.get_secret_value(),
				max_tokens=self.settings.max_tokens,
				# Omit thinking configuration to use Haiku 5.5's adaptive default.
			)
		if provider == LLMProviderEnum.OPENCODE:
			return ChatOpenAI(
				model=self._model_name(request),
				api_key=self.settings.opencode_api_key.get_secret_value(),
				base_url='https://opencode.ai/inference/go/openai/v1',
				max_tokens=self.settings.max_tokens,
				temperature=self.settings.temperature,
				top_p=self.settings.top_p,
				extra_body={'top_k': self.settings.top_k},
				default_headers={
					'User-Agent': 'mia5150-agent-core/1.0',
					'x-opencode-session': f'ses_{uuid4().hex}',
				},
			)
		raise ValueError(f'The agent does not support the {provider.value} provider.')

	def _model_name(self, request: BookClassifierRequest) -> str:
		if request.provider == LLMProviderEnum.OPENCODE:
			return (
				request.opencode_model.value
				if request.opencode_model is not None
				else self.settings.opencode_model
			)
		return {
			LLMProviderEnum.OPENAI: self.settings.openai_model,
			LLMProviderEnum.ANTHROPIC: self.settings.claude_model,
			LLMProviderEnum.GOOGLE: self.settings.gemini_model,
		}[request.provider]

	async def _run(
		self, request: BookClassifierRequest, tools: list[BaseTool], model: BaseChatModel
	) -> AgentBookVerifyResponse:
		agent = create_agent(model, tools=tools, response_format=BookClassifierResult)
		# Same prompt layout as the baseline (GoogleAIService): instructions and metadata in one
		# message, so tool access is the only difference between the two systems. Without tools
		# (AGENT_TOOLS=none) the agent gets the baseline's prompt, so that ablation arm differs
		# from the baseline only in how it calls the model.
		instructions = AGENT_SYSTEM_PROMPT if tools else self.settings.system_prompt
		book = request.model_dump(exclude={'provider', 'opencode_model'})
		prompt = f'{instructions}\n\nBook metadata: {json.dumps(book, ensure_ascii=True)}'

		state: dict[str, Any] = {}
		budget_exhausted = False
		started_at = perf_counter()
		callback = langfuse_callback(self.settings)
		callbacks = [callback] if callback is not None else []
		provider = request.provider.value
		model_name = self._model_name(request)
		with log_duration(
			logger,
			'agent_run_completed',
			provider=provider,
			model=model_name,
		):
			try:
				# stream_mode='values' yields the full state after every step, so the trace and
				# metrics survive even when the step budget runs out.
				async for state in agent.astream(
					{'messages': [{'role': 'user', 'content': prompt}]},
					config={
						'recursion_limit': self.settings.agent_max_steps,
						'callbacks': callbacks,
					},
					stream_mode='values',
				):
					pass
			except GraphRecursionError:
				budget_exhausted = True
		elapsed_ms = round((perf_counter() - started_at) * 1000, 2)

		result = state.get('structured_response')
		if not isinstance(result, BookClassifierResult):
			if not budget_exhausted:
				raise RuntimeError('The agent finished without a structured assessment.')
			result = budget_exhausted_result()
		trace, metrics = _summarize(state.get('messages', []), elapsed_ms, budget_exhausted)
		metrics.enabled_tools = sorted(tool.name for tool in tools)

		return AgentBookVerifyResponse(
			book=request.book_metadata,
			result=result,
			metrics=metrics,
			tool_trace=trace,
			run_config=build_run_config(
				self.settings,
				provider,
				[t.name for t in tools],
				model_override=model_name,
			),
		)


def select_tools(tools: Sequence[BaseTool], wanted: frozenset[str] | None) -> list[BaseTool]:
	"""Keep the tools named in AGENT_TOOLS (None keeps them all).

	An unknown name is an error rather than silently dropped, so a typo cannot turn an ablation
	arm into a different one.
	"""
	if wanted is None:
		return list(tools)
	available = {tool.name for tool in tools}
	unknown = sorted(wanted - available)
	if unknown:
		raise ValueError(
			f'AGENT_TOOLS names unknown tools {unknown}; available: {sorted(available)}'
		)
	return [tool for tool in tools if tool.name in wanted]


def _summarize(
	messages: list[Any], elapsed_ms: float, budget_exhausted: bool
) -> tuple[list[ToolCallRecord], AgentMetrics]:
	ai_messages = [m for m in messages if isinstance(m, AIMessage)]
	results = {m.tool_call_id: m for m in messages if isinstance(m, ToolMessage)}
	trace = [
		ToolCallRecord(
			name=call['name'],
			args=call.get('args') or {},
			ok=results[call['id']].status != 'error' if call.get('id') in results else None,
			output=results[call['id']].content if call.get('id') in results else None,
		)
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
