from app.prompts.codebook import build_prompt

NO_TOOLS_PARAGRAPH = """
You have no tools and cannot check outside sources. Base every assessment on the metadata you
were given. Criteria that depend on outside sources, especially author credibility and
independent book recognition, should be neutral unless the metadata itself settles them; say so
in the evidence note.
""".strip()

# Baseline prompt: identical to the agent prompt except for the paragraph about tools.
SYSTEM_PROMPT = build_prompt(NO_TOOLS_PARAGRAPH)
