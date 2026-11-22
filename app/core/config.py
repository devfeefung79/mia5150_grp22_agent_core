from functools import lru_cache

from pydantic import Field, SecretStr, field_validator
from pydantic_core import PydanticUseDefault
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
	# Shared by the baseline and the agent. The proposal fixes the cap at 2,000 tokens; override
	# with MAX_TOKENS only if the team changes it for both systems.
	max_tokens: int = 2000
	system_prompt: str = SYSTEM_PROMPT
	# Sampling settings for the OpenAI service only. The Gemini baseline and agent use
	# GEMINI_TEMPERATURE below.
	top_k: int = 10
	top_p: float = 0.9
	temperature: float = 0.2

	# LLM API keys and models
	openai_api_key: SecretStr = Field(alias='OPENAI_API_KEY')
	openai_model: str = Field(default='gpt-4o-mini', alias='OPENAI_MODEL')
	gemini_api_key: SecretStr = Field(alias='GEMINI_API_KEY')
	# Same default as .env.example. Gemini 3 models combine tools with native structured output,
	# which is how the baseline gets its answer too.
	gemini_model: str = Field(default='gemini-3.5-flash-lite', alias='GEMINI_MODEL')
	claude_api_key: SecretStr = Field(alias='CLAUDE_API_KEY')
	claude_model: str = Field(default='claude-haiku-4-5-20251001', alias='CLAUDE_API_MODEL')

	# Gemini generation settings, applied identically to the baseline and the agent. Unset means
	# the provider default for both.
	gemini_thinking_level: str | None = Field(default=None, alias='GEMINI_THINKING_LEVEL')
	gemini_temperature: float | None = Field(default=None, ge=0, le=2, alias='GEMINI_TEMPERATURE')

	# agent settings
	# By default the agent starts the MCP server (app/mcp/server.py) as a stdio subprocess.
	# Set MCP_URL to use an already running streamable HTTP server instead.
	mcp_url: str | None = Field(default=None, alias='MCP_URL')
	# LangGraph recursion limit. Each tool round trip uses about 2 steps, so 20 allows roughly
	# 9 tool calls before the run stops and the book is labeled unknown.
	agent_max_steps: int = Field(default=20, alias='AGENT_MAX_STEPS')

	# Tavily web search
	tavily_api_key: SecretStr | None = Field(default=None, alias='TAVILY_API_KEY')

	@field_validator(
		'max_tokens',
		'gemini_thinking_level',
		'gemini_temperature',
		'mcp_url',
		'agent_max_steps',
		mode='before',
	)
	@classmethod
	def _blank_means_default(cls, value: object) -> object:
		# A line such as GEMINI_THINKING_LEVEL= in .env means "use the default", not "".
		if isinstance(value, str) and not value.strip():
			raise PydanticUseDefault
		return value


@lru_cache
def get_settings() -> Settings:
	return Settings()
