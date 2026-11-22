from app.prompts.codebook import build_prompt

TOOLS_PARAGRAPH = """
You can call tools to gather evidence the metadata does not provide, such as the author's
presence outside online bookstores, the publisher's catalogue, or library holdings. Call tools
only for evidence the metadata does not already provide. Keep searching until you have checked
the publisher, the author and independent recognition, or until another search is unlikely to
change a flag. Then stop.
""".strip()

# Agent prompt: identical to the baseline prompt except for the paragraph about tools.
AGENT_SYSTEM_PROMPT = build_prompt(TOOLS_PARAGRAPH)
