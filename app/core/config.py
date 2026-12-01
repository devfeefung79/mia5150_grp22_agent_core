from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.prompts.book import SYSTEM_PROMPT


class Settings(BaseSettings):
	model_config = SettingsConfigDict(
		env_file='.env',
		env_file_encoding='utf-8',
		extra='ignore',
	)

	# global
	app_name: str = 'Agent Core'

	# common settings
	# Output token cap shared by the baseline and the agent (env: MAX_TOKENS). The proposal's trial used 2,000; the structured output now holds six evidence notes plus a rationale, so the cap leaves room for it. Report the value used.
	max_tokens: int = Field(default=24000, gt=0)
	system_prompt: str = SYSTEM_PROMPT
	top_k: int = Field(default=10, gt=0)
	top_p: float = Field(default=0.9, gt=0, le=1)
	temperature: float = Field(default=0.2, ge=0, le=2)

	# LLM API keys and models
	openai_api_key: SecretStr = Field(alias='OPENAI_API_KEY')
	openai_model: str = Field(default='gpt-4.1-mini', min_length=1, alias='OPENAI_MODEL')
	opencode_api_key: SecretStr = Field(alias='OPENCODE_API_KEY')
	opencode_model: str = Field(default='qwen3.8-flash', min_length=1, alias='OPENCODE_MODEL')
	gemini_api_key: SecretStr = Field(alias='GEMINI_API_KEY')
	gemini_model: str = Field(default='gemini-3.5-flash-lite', min_length=1, alias='GEMINI_MODEL')
	claude_api_key: SecretStr = Field(alias='CLAUDE_API_KEY')
	claude_model: str = Field(default='claude-haiku-5-5', min_length=1, alias='CLAUDE_API_MODEL')

	# Gemini 3.5 Flash-Lite defaults to minimal, which Google warns can end multi-step tool use
	# early. So default here is set to medium.
	gemini_thinking_level: Literal['minimal', 'medium'] | None = Field(
		default='medium', alias='GEMINI_THINKING_LEVEL'
	)

	# agent settings
	# By default the agent starts the MCP server (app/mcp/server.py) as a stdio subprocess.
	# Set MCP_URL to use an already running streamable HTTP server instead.
	mcp_url: str | None = Field(default=None, alias='MCP_URL')
	# LangGraph recursion limit. Each tool round trip uses about 2 steps, so 20 allows roughly
	# 9 tool calls before the run stops and the book is labeled unknown.
	agent_max_steps: int = Field(default=20, gt=0, alias='AGENT_MAX_STEPS')
	# Tools the agent may call, as comma-separated MCP tool names, for tool ablations. Unset gives
	# the agent every tool the MCP server provides; 'none' runs it without tools and with the
	# baseline's prompt.
	agent_tools: str | None = Field(default=None, alias='AGENT_TOOLS')

	# Tavily web search
	tavily_api_key: SecretStr | None = Field(default=None, alias='TAVILY_API_KEY')

	# Langfuse tracing (disabled when either key is unset)
	langfuse_public_key: SecretStr | None = Field(default=None, alias='LANGFUSE_PUBLIC_KEY')
	langfuse_secret_key: SecretStr | None = Field(default=None, alias='LANGFUSE_SECRET_KEY')
	langfuse_base_url: str = Field(default='https://cloud.langfuse.com', alias='LANGFUSE_BASE_URL')

	@field_validator('gemini_thinking_level', mode='before')
	@classmethod
	def _normalize_thinking_level(cls, value: object) -> object:
		# Accept MEDIUM as well as medium, and treat an empty value as unset.
		if isinstance(value, str):
			value = value.strip().lower()
			return value or None
		return value

	@field_validator('agent_tools', mode='before')
	@classmethod
	def _normalize_agent_tools(cls, value: object) -> object:
		# ' Search_Web, search_open_library ' becomes 'search_open_library,search_web'; empty
		# means unset (every tool).
		if not isinstance(value, str):
			return value
		names = sorted({name.strip().lower() for name in value.split(',') if name.strip()})
		if 'none' in names and len(names) > 1:
			raise ValueError("AGENT_TOOLS cannot combine 'none' with tool names")
		return ','.join(names) or None

	@property
	def agent_tool_names(self) -> frozenset[str] | None:
		"""Tool names from AGENT_TOOLS: None means every tool, an empty set means no tools."""
		if self.agent_tools is None:
			return None
		if self.agent_tools == 'none':
			return frozenset()
		return frozenset(self.agent_tools.split(','))


@lru_cache
def get_settings() -> Settings:
	return Settings()
