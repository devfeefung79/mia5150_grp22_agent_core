from app.prompts.agent import AGENT_SYSTEM_PROMPT, TOOLS_PARAGRAPH
from app.prompts.book import NO_TOOLS_PARAGRAPH, SYSTEM_PROMPT
from app.prompts.codebook import build_prompt


def test_prompts_differ_only_in_the_tools_paragraph() -> None:
	assert build_prompt(NO_TOOLS_PARAGRAPH) == SYSTEM_PROMPT
	assert build_prompt(TOOLS_PARAGRAPH) == AGENT_SYSTEM_PROMPT
	assert SYSTEM_PROMPT.replace(NO_TOOLS_PARAGRAPH, '') == AGENT_SYSTEM_PROMPT.replace(
		TOOLS_PARAGRAPH, ''
	)


def test_tools_paragraphs_say_what_each_system_can_do() -> None:
	assert NO_TOOLS_PARAGRAPH.startswith('You have no tools')
	assert TOOLS_PARAGRAPH.startswith('You can call tools')
