from functools import lru_cache

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
	model_config = SettingsConfigDict(
		env_file='.env',
		env_file_encoding='utf-8',
		extra='ignore',
	)

	app_name: str = 'Agent Core'
	openai_api_key: SecretStr = Field(alias='OPENAI_API_KEY')
	openai_model: str = Field(default='gpt-4o-mini', alias='OPENAI_MODEL')
	gemini_api_key: SecretStr = Field(alias='GEMINI_API_KEY')
	gemini_model: str = Field(default='gemini-2.5-flash-lite', alias='GEMINI_MODEL')
	claude_api_key: SecretStr = Field(alias='CLAUDE_API_KEY')
	claude_model: str = Field(default='claude-3.0', alias='CLAUDE_API_MODEL')


@lru_cache
def get_settings() -> Settings:
	return Settings()
