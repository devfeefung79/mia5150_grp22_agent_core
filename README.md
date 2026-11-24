# Agent

## Setup

### Python Package Manager

uv is used for the package manager given its robustness and performance.

Make sure you have uv installed in your environment.

```bash
pip install uv
# curl -LsSf https://astral.sh/uv/install.sh | sh    # Linux and macOS (pip install uv fails on recent Ubuntu)
```

### Python Virtual Environment

It is always a best practice to create a virtual environment for running a Python project instead of the global python environment.

Python 3.11 or newer is required (LangChain, google-genai and FastAPI need it). uv downloads
it if your system Python is older. Create and activate the project virtual environment:

```bash
uv venv ./venv --python 3.12
source venv/Scripts/activate      # Windows (Git Bash)
# venv\Scripts\activate           # Windows (PowerShell or cmd)
# source venv/bin/activate        # Linux and macOS
```

### Project Dependency

Install required dependencies

```bash
uv pip install -r requirements.txt
```

### Linter and Formatter

Ruff is used in this project as linter and formatter, promote code quality and team collaboration.

Here are some commonly used commands:

Check Python error

```bash
ruff check
```

Format all Python files

```bash
ruff format
```

### Running the FastAPI Application Locally

To start the FastAPI application, use the following command:

```bash
uvicorn app.main:app --reload
```

The application will be hosted at the default port 8000, go to `/docs` for Swagger UI.

### Request and provider logs

Application logs are written to `logs/app.log` under the current working directory and
also printed to the console. The file rotates at 5 MB, retaining up to five backups.
Each HTTP request gets a server-generated `X-Request-ID` response header. Use that ID
to correlate the `http_request_completed`, `service_call_completed`, and
`provider_call_completed` log entries and compare their `duration_ms` values. Logs
record route, provider, model, outcome, and error type without recording request or
model response bodies.

### Langfuse tracing

Set `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, and `LANGFUSE_BASE_URL` in `.env` to
enable traces. Tracing stays off when either key is missing, so the app can run locally
without Langfuse credentials. One trace is created per classification request; provider
generations include model, request context, structured output, and token usage. Agent
requests use Langfuse's LangChain callback integration to record model and tool steps.

Traces include the book metadata sent to the model and the resulting classification. Do
not include personal or confidential information in book metadata unless it is approved
for transmission to your model provider and Langfuse project.

### Agent (LangChain)

`POST /api/v1/agent/book/verify` takes the same request body as the foundation endpoint
(`provider` must be `google`). The agent uses the same Gemini model and input as the
baseline and gathers extra evidence with tools.

Both systems return the same structured output (`BookClassifierResult` in
`app/schemas/book.py`): a red, green or neutral flag with evidence for each of the six
codebook criteria, then a rationale, then the label (0 likely legitimate, 1 likely
illegitimate, 2 unknown) and a confidence score. The model chooses the label itself; no code
maps flags to labels. Both prompts are built from the shared sections in
`app/prompts/codebook.py` and differ only in the paragraph about tools.

Two outcomes are not genuine answers and should be counted separately when evaluating:

- A run that exhausts its step budget returns a placeholder (label 2, all flags neutral,
  confidence 0) with `metrics.budget_exhausted` set to `true`. Count it as an invalid
  completion, not as an "unknown" prediction.
- A response that does not match the schema fails with HTTP 502, in both systems.

Tools come from the MCP server in `app/mcp/server.py`, which the agent starts as a stdio
subprocess for each book (no separate process to run). It exposes `validate_isbn`,
`search_book_by_isbn`, `search_open_library`, `search_web` and `read_webpage`. The web tools
need `TAVILY_API_KEY` in `.env`.

Optional `.env` settings (see `.env.example`):

- `GEMINI_THINKING_LEVEL`: for example `low`. Unset uses the provider default; it applies to
  the agent, so keep the baseline on the same value.
- `MAX_TOKENS`: output token cap shared by the baseline and the agent (default 24000, THE PROPOSAL'S TRIAL USED 2000).
- `AGENT_MAX_STEPS`: LangGraph recursion limit per book (default 20, roughly 9 tool calls).
- `MCP_URL`: connect to an already running MCP server over streamable HTTP instead of
  starting it over stdio.

The agent response also includes metrics (LLM calls, tool calls, tokens, time, MCP server
startup time, whether the budget ran out) and the list of tool calls, each marked `ok: false`
if the tool returned an error.

### Tests

```bash
pytest
```
