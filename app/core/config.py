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
	max_tokens: int = 24000
	system_prompt: str = SYSTEM_PROMPT
	top_k: int = 10
	top_p: float = 0.9
	temperature: float = 0.2

	# LLM API keys and models
	openai_api_key: SecretStr = Field(alias='OPENAI_API_KEY')
	openai_model: str = Field(default='gpt-4o-mini', alias='OPENAI_MODEL')
	opencode_api_key: SecretStr = Field(alias='OPENCODE_API_KEY')
	gemini_api_key: SecretStr = Field(alias='GEMINI_API_KEY')
	gemini_model: str = Field(default='gemini-3.5-flash-lite', alias='GEMINI_MODEL')
	claude_api_key: SecretStr = Field(alias='CLAUDE_API_KEY')
	claude_model: str = Field(default='claude-haiku-4-5-20251001', alias='CLAUDE_API_MODEL')

	# Gemini 3.5 Flash-Lite defaults to minimal, which Google warns can end multi-step tool use
	# early. So default here is set to medium.
	gemini_thinking_level: Literal['minimal', 'low', 'medium', 'high'] | None = Field(
		default='medium', alias='GEMINI_THINKING_LEVEL'
	)

	# agent settings
	# By default the agent starts the MCP server (app/mcp/server.py) as a stdio subprocess.
	# Set MCP_URL to use an already running streamable HTTP server instead.
	mcp_url: str | None = Field(default=None, alias='MCP_URL')
	# LangGraph recursion limit. Each tool round trip uses about 2 steps, so 20 allows roughly
	# 9 tool calls before the run stops and the book is labeled unknown.
	agent_max_steps: int = Field(default=20, alias='AGENT_MAX_STEPS')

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


@lru_cache
def get_settings() -> Settings:
	return Settings()
