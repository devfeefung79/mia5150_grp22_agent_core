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

### Agent (LangChain)

`POST /api/v1/agent/book/verify` takes the same request body as the foundation endpoint
(`provider` must be `google`). The agent uses the same Gemini model and input as the
baseline, gathers evidence with tools, and returns one flag (red, green or neutral) with
evidence for each of the six codebook criteria. The label is computed from the flags in
`app/schemas/audit.py`; a run that exhausts its step budget is labeled unknown (2).

Optional `.env` settings:

- `MCP_URL`: URL of the MCP tool server (streamable HTTP). When unset, the agent uses the
  development Open Library search tool in `app/services/agent_tools.py`.
- `AGENT_MAX_STEPS`: LangGraph recursion limit per book (default 20, roughly 9 tool calls).
- `GEMINI_THINKING_LEVEL`: for example `low`. Unset uses the provider default; keep it the
  same for the baseline and the agent.

The response includes the label, the six flags, metrics (LLM calls, tool calls, tokens,
time, whether the budget ran out) and the list of tool calls.

### Tests

```bash
pytest
```
