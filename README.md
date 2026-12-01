# Book Legitimacy Auditing Agent

## Overview

This is a Python 3.11+ book-legitimacy classification API. FastAPI wraps two verification
flows and exposes them as JSON endpoints:

- `POST /api/v1/foundation/book/verify` sends the book metadata to a selected foundation-model
  provider (OpenAI, Anthropic, Google, or OpenCode) and returns a structured classification.
- `POST /api/v1/agent/book/verify` runs the LangChain agent with Google Gemini, Anthropic
  Claude, OpenAI, or OpenCode. The agent can call an MCP server over stdio for
  `search_open_library`, `search_web` and `search_bookstores` evidence.

Pydantic models validate requests and define response schemas. Settings are loaded from
environment variables and `.env`; request and provider activity is logged, and Langfuse
tracing is optional. The experiment scripts call the HTTP API, save JSONL results, and compare
predictions against labeled data.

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

When Langfuse tracing is enabled in the API and the same keys are available to the experiment
runner, each experiment run also downloads its Langfuse observations to a local JSONL file
while leaving Cloud ingestion enabled. The runner prints the experiment run ID for filtering
traces in Cloud. The local file defaults to `<result-name>.traces.jsonl` beside the result
file; use `--trace-output` to choose another path. Each line contains one trace and all its
observations, including inputs/outputs and run, work, and trace IDs. If export fails, rerunning
the experiment retries saved trace IDs without rerunning completed classifications. Protect
this file like the Langfuse project data.

### Agent (LangChain)

`POST /api/v1/agent/book/verify` takes the same request body as the foundation endpoint
(`provider` can be `google`, `anthropic`, `openai`, or `opencode`). For OpenCode, `opencode_model`
may select `qwen3.8-flash` or `glm-5.3-flash`. The experiment runner
accepts the same choice with `--opencode-model`. The agent gathers extra evidence with tools.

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
subprocess for each book (no separate process to run). It exposes `search_open_library`,
`search_web` and `search_bookstores` (Indigo and Waterstones listings). The web and bookstore
search tools need `TAVILY_API_KEY` in `.env`.

Optional `.env` settings (see `.env.example`):

- `GEMINI_THINKING_LEVEL`: `minimal` or `medium`. Unset uses the provider default; it applies to
  the agent, so keep the baseline on the same value.
- `MAX_TOKENS`: output token cap shared by the baseline and the agent (default 24000, THE PROPOSAL'S TRIAL USED 2000).
- `AGENT_MAX_STEPS`: LangGraph recursion limit per book (default 20, roughly 9 tool calls).
- `MCP_URL`: connect to an already running MCP server over streamable HTTP instead of
  starting it over stdio.
- `AGENT_TOOLS`: tools the agent may call, for tool ablations, as comma-separated tool names
  (for example `search_web`), or `none` to run the agent without tools and with the
  baseline's prompt. Unset gives the agent every tool. See "Agent tools" in
  `docs/running-experiments.md`.

For provider-specific model IDs, baseline and LangChain integrations, sampling settings,
thinking controls, structured output, and usage fields, see
[Provider Model and Configuration Reference](docs/provider-model-configuration.md).

The default Anthropic model is Claude Haiku 5.5 (`claude-haiku-5-5`), selected for
cost-efficient classification. The Anthropic agent disables model thinking to avoid billed
reasoning tokens.

The agent response also includes metrics (LLM calls, tool calls, tokens, time, MCP server
startup time, whether the budget ran out, the tools it could call) and the list of tool calls,
each marked `ok: false` if the tool returned an error.

### Running baseline and agent experiments

The labeled test set is `data/simplified_data_sets/test_set.jsonl` with labels in
`data/simplified_data_sets/test_ground_truth.csv`. The development set is
`data/simplified_data_sets/dev_set.jsonl` with labels in
`data/simplified_data_sets/dev_ground_truth.csv`. Both experiments use the same provider and
API server. The experiment runner defaults to Anthropic and Claude Haiku 5.5; select
`--provider google` to use Gemini instead.

1. Configure the model and tool credentials in `.env`, then start the API:

   ```bash
   uvicorn app.main:app --reload
   ```

2. In another terminal, run the two experiments:

   ```bash
   python scripts/run_experiment.py --system baseline
   python scripts/run_experiment.py --system agent
   ```

   To compare the dev set from `full_data_sets` and `simplified_data_sets`, run:

   ```bash
   bash scripts/run_experiments.sh
   ```

   The wrapper follows `BOOK_VERIFY_FOUNDATION_PROVIDER`; its default is Anthropic. Set it
   to `google` or `openai` to compare using another provider.

   It runs both baseline and agent on each input, saving results in a unique
   `data/experiments/dev_comparison_<timestamp>` directory. When Langfuse is
   configured, each result's trace export is saved beside it with a `.traces.jsonl`
   suffix.

   With Langfuse credentials configured, direct commands also write an observation
   export alongside the results (for example, `agent.traces.jsonl`). The wrapper
   gives each run a matching unique trace filename. For direct commands, override
   the trace location with `--trace-output`.

   The scripts call `/api/v1/foundation/book/verify` and `/api/v1/agent/book/verify`,
   respectively. Direct commands without `--output` resume from their default JSONL
   checkpoint files: `data/experiments/baseline.jsonl` and
   `data/experiments/agent.jsonl`. Set
   `BOOK_VERIFY_API_BASE_URL` if the server is not at `http://127.0.0.1:8000`. The
   baseline provider can be changed with `BOOK_VERIFY_FOUNDATION_PROVIDER`; the agent
   supports Google, OpenAI, and Anthropic. Use `--output` to start a separate run rather than
   continuing the existing checkpoint. To run or retry specific cases only, pass
   `--work-id OL36484588W` (repeat the option to select multiple cases). Requests are
   separated by a two-second pause by default; change it with `--request-delay-seconds`.
   The baseline uses a non-streaming Gemini response, so `time_to_first_output_ms` is
   unavailable; completion time is still recorded.

3. Evaluate one or both result sets:

   ```bash
   python scripts/evaluate_experiments.py --system all
   ```

   Reports are written to `data/experiments/baseline_report.txt` and
   `data/experiments/agent_report.txt`. Missing API responses are reported as missing
   predictions. Agent runs marked `metrics.budget_exhausted` are counted as invalid
   completions and excluded from classification metrics rather than treated as genuine
   "unknown" labels. Langfuse tracing remains optional and uses the existing `.env`
   credentials described above.

### Tests

```bash
pytest
```
