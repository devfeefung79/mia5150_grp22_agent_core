from functools import lru_cache

from pydantic import Field, SecretStr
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
	max_tokens: int = 24000
	system_prompt: str = SYSTEM_PROMPT
	top_k: int = 10
	top_p: float = 0.9
	temperature: float = 0.2

	# LLM API keys and models
	openai_api_key: SecretStr = Field(alias='OPENAI_API_KEY')
	openai_model: str = Field(default='gpt-4o-mini', alias='OPENAI_MODEL')
	gemini_api_key: SecretStr = Field(alias='GEMINI_API_KEY')
	gemini_model: str = Field(default='gemini-2.5-flash-lite', alias='GEMINI_MODEL')
	claude_api_key: SecretStr = Field(alias='CLAUDE_API_KEY')
	claude_model: str = Field(default='claude-haiku-4-5-20251001', alias='CLAUDE_API_MODEL')

	# Tavily web search
	tavily_api_key: SecretStr | None = Field(default=None, alias='TAVILY_API_KEY')


@lru_cache
def get_settings() -> Settings:
	return Settings()
