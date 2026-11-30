# Running the whole experiment

A whole experiment runs both the baseline and the agent on one dataset, then scores each
against that dataset's labels.

| Dataset | Works | Input file | Ground-truth file |
|---|---|---|---|
| Small dev set | 25 | `data/small_sets/dev_set.jsonl` | `data/dev_ground_truth.csv` |
| Small test set | 50 | `data/small_sets/test_set.jsonl` (built in step 2 if missing) | `data/test_ground_truth.csv` |
| Original test set | 50 | `data/test-cases/test_data.jsonl` | `data/test-cases/ground_truth.csv` |

The two test sets contain the same works with the same labels; only the input format
differs. Use the dev set, which is only available in the small format, for prompt tuning.
Keep the test sets for final comparisons.

If Langfuse is configured, these runs also send traces to your Langfuse project. See
[Viewing Langfuse traces](langfuse-tracing.md).

## Step 1: Start the API

Set `GEMINI_API_KEY` in `.env` for both systems, and `TAVILY_API_KEY` for the agent's web
tools. The `OPENAI_API_KEY` and `CLAUDE_API_KEY` entries must also be present, but can
stay empty if you don't use those providers (see `.env.example`).

Then start the API from the repository root, and leave it running.

On Linux:

```bash
source venv/bin/activate
uvicorn app.main:app --reload
```

In PowerShell (Windows):

```powershell
.\venv\Scripts\Activate.ps1
uvicorn app.main:app --reload
```

Run the remaining steps in a second terminal, from the repository root, with the virtual
environment activated.

## Step 2: Choose a dataset

Run **one** of the blocks below, for your shell and dataset. Each sets the input file,
ground-truth file and output folder used in step 3. Stay in the same terminal.

On Linux:

```bash
# Small dev set
INPUT=data/small_sets/dev_set.jsonl
TRUTH=data/dev_ground_truth.csv
OUT=data/experiments/small_dev/run1
[ -f "$INPUT" ] || python scripts/prepare_small_set.py --set dev_set  # build if missing
```

```bash
# Small test set
INPUT=data/small_sets/test_set.jsonl
TRUTH=data/test_ground_truth.csv
OUT=data/experiments/small_test/run1
[ -f "$INPUT" ] || python scripts/prepare_small_set.py --set test_set  # build if missing
```

```bash
# Original test set
INPUT=data/test-cases/test_data.jsonl
TRUTH=data/test-cases/ground_truth.csv
OUT=data/experiments/original_test/run1
[ -f "$INPUT" ] || python scripts/prepare_test_data.py  # build if missing
```

In PowerShell (Windows):

```powershell
# Small dev set
$DataFile = 'data/small_sets/dev_set.jsonl'
$Truth = 'data/dev_ground_truth.csv'
$Out = 'data/experiments/small_dev/run1'
if (-not (Test-Path $DataFile)) { python scripts/prepare_small_set.py --set dev_set }  # build if missing
```

```powershell
# Small test set
$DataFile = 'data/small_sets/test_set.jsonl'
$Truth = 'data/test_ground_truth.csv'
$Out = 'data/experiments/small_test/run1'
if (-not (Test-Path $DataFile)) { python scripts/prepare_small_set.py --set test_set }  # build if missing
```

```powershell
# Original test set
$DataFile = 'data/test-cases/test_data.jsonl'
$Truth = 'data/test-cases/ground_truth.csv'
$Out = 'data/experiments/original_test/run1'
if (-not (Test-Path $DataFile)) { python scripts/prepare_test_data.py }  # build if missing
```

## Step 3: Run and score the baseline and agent

On Linux:

```bash
for system in baseline agent; do
    python scripts/run_experiment.py --system "$system" \
        --input "$INPUT" \
        --output "$OUT/$system.jsonl"

    python scripts/evaluate_experiments.py --system "$system" \
        --ground-truth "$TRUTH" \
        --results "$OUT/$system.jsonl" \
        --report "$OUT/${system}_report.txt"
done
```

In PowerShell (Windows):

```powershell
foreach ($system in 'baseline', 'agent') {
    python scripts/run_experiment.py --system $system `
        --input $DataFile `
        --output "$Out/$system.jsonl"

    python scripts/evaluate_experiments.py --system $system `
        --ground-truth $Truth `
        --results "$Out/$system.jsonl" `
        --report "$Out/${system}_report.txt"
}
```

The output folder will contain `baseline.jsonl`, `agent.jsonl`, `baseline_report.txt` and
`agent_report.txt`.

If the API is not at `http://127.0.0.1:8000`, set `BOOK_VERIFY_API_BASE_URL`. The agent
supports only the Google provider. The baseline also defaults to Google, so keep
`BOOK_VERIFY_FOUNDATION_PROVIDER` unset or set to `google` to compare the two on the same
provider.

## Changing run settings

Settings are read by the API, except for the run script settings below.

### Where to set them

- **`.env`** in the project root holds model and agent settings. `.env.example` lists most
  of them.
- **The terminal** can override `.env` for one session. Set the variable where you start the
  API, for example `MAX_TOKENS=8000 uvicorn app.main:app --reload` on Linux. In PowerShell,
  run `$env:MAX_TOKENS = '8000'` before starting the API. The variable stays set in that
  window until you remove it.

Restart the API after changing a setting; `--reload` does not apply changes to `.env`.

### Model and agent settings

| Setting | Applies to | Default if unset |
|---|---|---|
| `GEMINI_MODEL` | Both | `gemini-3.5-flash-lite` |
| `MAX_TOKENS` | Both | `24000` (output token cap) |
| `GEMINI_THINKING_LEVEL` | Both | `medium` |
| `AGENT_MAX_STEPS` | Agent | `20` (roughly 9 tool calls) |
| `TAVILY_API_KEY` | Agent web tools | None |
| `MCP_URL` | Agent | Unset: the API starts the tool server itself |
| `AGENT_TOOLS` | Agent | Unset: every tool (see Agent tools) |

### Thinking level

The baseline and the agent both send the same thinking level to Gemini. It is set by
`gemini_thinking_level` in `app/core/config.py` and defaults to `medium`. To change it for a
run, set `GEMINI_THINKING_LEVEL` to `minimal`, `low`, `medium` or `high`. Set it empty to
send no level, so that Gemini uses its own default.

Gemini 3.5 Flash-Lite defaults to `minimal` thinking. Google recommends `medium` or `high`
when the model calls tools or external APIs, because `minimal` can end multi-step tool use
too early. The project uses `medium` for the agent, and for the baseline as well so that the
two stay comparable.

Runs made before the thinking level was set in `app/core/config.py` sent no level, so they
used Gemini's default. Do not mix them with newer results in one output folder.

### Temperature, top-p and top-k

`app/core/config.py` defines `temperature` (0.2), `top_p` (0.9) and `top_k` (10). They are
kept for use with other models or providers. Gemini 3.5 Flash-Lite does not accept custom
temperature or top-k values, so neither the Google baseline nor the agent sends any of the
three, and Gemini uses its own defaults.

Changing these values in `app/core/config.py` or `.env` has no effect on Gemini runs. 

### Agent tools

By default the agent receives every tool registered in `app/mcp/server.py`. The baseline has
no tools.

| Tool | Purpose | Code |
|---|---|---|
| `search_open_library` | Search Open Library by title and author | `app/tools/open_library_tools.py` |
| `search_web` | Search the web (needs Tavily) | `app/tools/web.py` |

**Choose tools with `AGENT_TOOLS`** (set it where you start the API, then restart it):

| `AGENT_TOOLS` | Agent's tools | Prompt |
|---|---|---|
| Unset | Every registered tool | Agent prompt (tools paragraph) |
| `search_open_library` | Open Library only | Agent prompt |
| `search_web` | Web search only | Agent prompt |
| `none` | No tools; the tool server is not started | Baseline prompt (no-tools paragraph) |

Several names can be combined with commas, and case and spaces are ignored. A name the tool
server does not provide makes every agent request fail with HTTP 502, and the API log names
the unknown and available tools, so a typo cannot quietly run a different arm. Each result
records the tools the agent could call in `response.metrics.enabled_tools`.

**Tool ablation.** Run one arm per API start, each into its own output folder, for example:

```bash
# Terminal 1: start the API for this arm
AGENT_TOOLS=search_open_library uvicorn app.main:app

# Terminal 2: run the agent on the chosen input into this arm's folder
python scripts/run_experiment.py --system agent --input "$INPUT" \
    --output "$OUT/agent_open_library/agent.jsonl"
```

Repeat with `search_web` and `none`; the unset run is the full agent. Comparing `none` with
the baseline shows the effect of calling the model through the agent loop, and comparing
`none` with the other arms shows the effect of the tools. Develop on the dev set; run arms on
the test set only after the configuration is frozen, and report them as analysis.

To change what the tools do:

- **Add a tool:** write the function, then register it in `app/mcp/server.py`. Its name,
  description and parameter types are what the agent sees.
- **Change tool limits**, such as the number of search results or timeouts: edit the tool's
  file. These values are written into the code.

If you use `MCP_URL`, restart that tool server after changing tools. To check which tools
the agent called, see `tool_trace` in each result's `response`. It lists only the tools
called, not all those available.

### Prompts

| What to change | File |
|---|---|
| Codebook and other instructions shared by both systems | `app/prompts/codebook.py` |
| Agent's paragraph about using tools | `app/prompts/agent.py` |
| Baseline's paragraph about having no tools | `app/prompts/book.py` |

### Run script settings

Add these options to the `run_experiment.py` command in step 3. The environment variables
can also be set in `.env` or in the terminal running the script; no API restart is needed.
A command option overrides its variable.

| Option | Environment variable | Default |
|---|---|---|
| `--base-url` | `BOOK_VERIFY_API_BASE_URL` | `http://127.0.0.1:8000` |
| `--provider` | `BOOK_VERIFY_FOUNDATION_PROVIDER` | `google` |
| `--timeout` | `BOOK_VERIFY_TIMEOUT_SECONDS` | `300` seconds per request |
| `--request-delay-seconds` | `BOOK_VERIFY_REQUEST_DELAY_SECONDS` | `2` seconds |
| `--work-id` (repeatable) | None | All works |

### Record what you used

The run script does not save a record of the run's configuration. For each run, note the
Git commit, any uncommitted code changes, the model and settings, and any tool changes.
Use a new output folder after any change.

## Reruns and failed requests

- **Always pass `--output`.** The default files, `data/experiments/baseline.jsonl` and
  `data/experiments/agent.jsonl`, may already hold results. The run script skips any work
  that has a saved result in its output file.
- **Start a new run** by changing `run1` to `run2`, and so on. Do this after changing the
  prompt, model, settings or input data, so that old and new results are not mixed.
- **Retry failed requests** by running step 3 again with the same output folder. Only works
  without a saved result are sent, and the reports are rewritten.
- **Check for missing predictions.** In each report, check `Ground-truth records without
  predictions`. Accuracy and F1 scores leave out those works.
- **Agent step limit:** if the agent runs out of steps, the result is saved as invalid and
  left out of the classification scores. Running step 3 again does not retry it.
- **Always pass `--ground-truth`.** It defaults to the labels for the original test set,
  which do not apply to the dev set.

## Trial run

To check the setup before a full run, change the output folder to one used only for trials,
such as `data/experiments/trial`. Then add `--work-id` with an ID from the chosen dataset to
the `run_experiment.py` command. The report will count all other works as missing.
