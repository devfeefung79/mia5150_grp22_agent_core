"""Shared test helpers: a scripted fake chat model replaces Gemini, so tests need no API key."""

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from app.core.config import Settings
from app.schemas.book import CODEBOOK_CRITERIA, BookClassifierRequest, BookClassifierResult


class ScriptedToolModel(GenericFakeChatModel):
	"""Fake chat model that returns scripted messages and accepts tool binding."""

	def bind_tools(self, tools, **kwargs):
		return self


def tool_call(name: str, args: dict, call_id: str) -> AIMessage:
	return AIMessage(content='', tool_calls=[{'name': name, 'args': args, 'id': call_id}])


def assessment(flag: str = 'red', label: int = 1, confidence: float = 0.9) -> dict:
	"""Structured output with the same flag for every criterion."""
	return {
		**{criterion: {'flag': flag, 'evidence': 'test'} for criterion in CODEBOOK_CRITERIA},
		'rationale': 'test',
		'label': label,
		'confidence_score': confidence,
	}


def final_answer(call_id: str, **kwargs) -> AIMessage:
	"""The model's final structured answer, delivered through LangChain's output tool."""
	return tool_call(BookClassifierResult.__name__, assessment(**kwargs), call_id)


def make_settings(**overrides) -> Settings:
	"""Settings that ignore .env and pin values a developer's shell might otherwise override."""
	values = {
		'OPENAI_API_KEY': 'test',
		'OPENCODE_API_KEY': 'test',
		'GEMINI_API_KEY': 'test',
		'CLAUDE_API_KEY': 'test',
		'GEMINI_THINKING_LEVEL': None,
		'MCP_URL': None,
		'AGENT_MAX_STEPS': 20,
	}
	return Settings(_env_file=None, **{**values, **overrides})


def make_request() -> BookClassifierRequest:
	return BookClassifierRequest.model_validate(
		{
			'provider': 'google',
			'book_metadata': {
				'work_id': 'OL46020992W',
				'title': 'USB-C for Agents',
				'author_name': 'Ravi Vale',
			},
		}
	)
