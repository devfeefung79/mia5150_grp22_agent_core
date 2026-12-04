# Running the whole experiment

A baseline-and-agent comparison runs both systems on one dataset, then scores each against
that dataset's labels. A baseline can also be run on its own with any supported provider.

| Dataset | Works | Input file | Ground-truth file |
|---|---|---|---|
| Full dev set | 25 | `data/full_data_sets/dev_set.jsonl` | `data/dev_ground_truth.csv` |
| Full test set | 50 | `data/full_data_sets/test_set.jsonl` (built in step 2 if missing) | `data/test_ground_truth.csv` |

The simplified sets, `data/simplified_data_sets/dev_set.jsonl` and `test_set.jsonl`, hold the
same works with the same labels in a reduced input format. Build them with
`scripts/prepare_simplified_data_set.py` (see [the data dictionary](data_dictionary.md)) and
set `INPUT` to one of those files in step 2 to run them. Use the dev sets for prompt tuning.
Keep the test sets for final comparisons.

If Langfuse is configured, these runs also send traces to your Langfuse project. See
[Viewing Langfuse traces](langfuse-tracing.md).

## Step 1: Start the API

Set `GEMINI_API_KEY` in `.env` for Google runs, `OPENAI_API_KEY` for OpenAI baseline runs,
and `CLAUDE_API_KEY` for Anthropic runs. Set `TAVILY_API_KEY` for the agent's web tools.
Provider keys not used for a run can stay empty, but their entries must be present (see
`.env.example`).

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
# Full dev set
INPUT=data/full_data_sets/dev_set.jsonl
TRUTH=data/dev_ground_truth.csv
OUT=data/experiments/small_dev/run1
[ -f "$INPUT" ] || python scripts/prepare_full_data_set.py --set dev_set  # build if missing
```

```bash
# Full test set
INPUT=data/full_data_sets/test_set.jsonl
TRUTH=data/test_ground_truth.csv
OUT=data/experiments/small_test/run1
[ -f "$INPUT" ] || python scripts/prepare_full_data_set.py --set test_set  # build if missing
```

In PowerShell (Windows):

```powershell
# Full dev set
$DataFile = 'data/full_data_sets/dev_set.jsonl'
$Truth = 'data/dev_ground_truth.csv'
$Out = 'data/experiments/small_dev/run1'
if (-not (Test-Path $DataFile)) { python scripts/prepare_full_data_set.py --set dev_set }  # build if missing
```

```powershell
# Full test set
$DataFile = 'data/full_data_sets/test_set.jsonl'
$Truth = 'data/test_ground_truth.csv'
$Out = 'data/experiments/small_test/run1'
if (-not (Test-Path $DataFile)) { python scripts/prepare_full_data_set.py --set test_set }  # build if missing
```

## Step 3: Run and score an OpenAI baseline on the dev set

The agent supports Google, OpenAI, Anthropic, and OpenCode. To run OpenAI on the dev set, use the
baseline system and explicitly select the OpenAI provider. Set `OPENAI_API_KEY` in `.env`
before starting the API in step 1. To run the agent with OpenAI instead, select
`--system agent --provider openai`.

To test one OpenCode agent case, set `OPENCODE_API_KEY` in `.env` and start/restart the API.
Select the model directly in the experiment command with `--opencode-model`.

```powershell
python scripts\run_experiment.py --system agent --provider opencode `
    --opencode-model qwen3.8-flash `
    --input data\simplified_data_sets\test_set.jsonl `
    --work-id OL36114304W `
    --output data\experiments\opencode-agent-qwen-test.jsonl `
    --request-delay-seconds 0
```

On Linux:

```bash
python scripts/run_experiment.py --system baseline \
    --provider openai \
    --input data/full_data_sets/dev_set.jsonl \
    --output data/experiments/small_dev/openai-baseline.jsonl

python scripts/evaluate_experiments.py --system baseline \
    --ground-truth data/dev_ground_truth.csv \
    --results data/experiments/small_dev/openai-baseline.jsonl \
    --report data/experiments/small_dev/openai-baseline_report.txt
```

In PowerShell (Windows):

```powershell
python scripts/run_experiment.py --system baseline `
    --provider openai `
    --input data/full_data_sets/dev_set.jsonl `
    --output data/experiments/small_dev/openai-baseline.jsonl

python scripts/evaluate_experiments.py --system baseline `
    --ground-truth data/dev_ground_truth.csv `
    --results data/experiments/small_dev/openai-baseline.jsonl `
    --report data/experiments/small_dev/openai-baseline_report.txt
```

## Running a baseline and agent comparison

Use the following loop with the provider you want to compare. The example runs Claude Haiku
5.5 by passing `--provider anthropic` to the experiment runner:

On Linux:

```bash
for system in baseline agent; do
    python scripts/run_experiment.py --system "$system" --provider anthropic \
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
    python scripts/run_experiment.py --system $system --provider anthropic `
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
supports Google, OpenAI, Anthropic, and OpenCode. The experiment runner defaults to Anthropic
for both systems; set `BOOK_VERIFY_FOUNDATION_PROVIDER=google` or `--provider google` to compare
them with Gemini instead.

## Run Anthropic experiments

Set `CLAUDE_API_KEY` in `.env`, start the API as above, and run either system with the
Anthropic provider. Claude Haiku 5.5 (`claude-haiku-5-5`) is the default Anthropic model for
both systems; override it with `CLAUDE_API_MODEL` if needed. Use a separate output file for
each system/provider:

```powershell
python scripts\run_experiment.py --system baseline `
    --provider anthropic `
    --input data\full_data_sets\dev_set.jsonl `
    --output data\experiments\small_dev\anthropic-baseline.jsonl

python scripts\evaluate_experiments.py --system baseline `
    --ground-truth data\dev_ground_truth.csv `
    --results data\experiments\small_dev\anthropic-baseline.jsonl `
    --report data\experiments\small_dev\anthropic-baseline_report.txt

python scripts\run_experiment.py --system agent `
    --provider anthropic `
    --input data\full_data_sets\dev_set.jsonl `
    --output data\experiments\small_dev\anthropic-agent.jsonl

python scripts\evaluate_experiments.py --system agent `
    --ground-truth data\dev_ground_truth.csv `
    --results data\experiments\small_dev\anthropic-agent.jsonl `
    --report data\experiments\small_dev\anthropic-agent_report.txt
```

The evaluator prints the provider recorded with each result. The Anthropic agent disables
thinking to avoid additional billed reasoning tokens.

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
| `OPENAI_MODEL` | OpenAI baseline and agent | `gpt-4.1-mini` |
| `GEMINI_MODEL` | Google baseline and agent | `gemini-3.5-flash-lite` |
| `CLAUDE_API_MODEL` | Anthropic baseline and agent | `claude-haiku-5-5` |
| `MAX_TOKENS` | All providers | `24000` (OpenAI output is capped at 16,384) |
| `GEMINI_THINKING_LEVEL` | Google baseline and agent | `medium` |
| `AGENT_MAX_STEPS` | Agent | `20` (roughly 9 tool calls) |
| `TAVILY_API_KEY` | Agent web tools | None |
| `MCP_URL` | Agent | Unset: the API starts the tool server itself |
| `AGENT_TOOLS` | Agent | Unset: every tool (see Agent tools) |

### Thinking level

The baseline and the agent both send the same thinking level to Gemini. It is set by
`gemini_thinking_level` in `app/core/config.py` and defaults to `medium`. To change it for a
run, set `GEMINI_THINKING_LEVEL` to `minimal` or `medium`. Set it empty to
send no level, so that Gemini uses its own default.

Gemini 3.5 Flash-Lite defaults to `minimal` thinking. Google recommends `medium`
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
| `search_bookstores` | Check whether the book is listed by Indigo or Waterstones (needs Tavily) | `app/tools/web.py` |

`search_bookstores` reports `found_in_print` only for a print listing; ebook and audiobook
listings do not count as physical stock, and a miss only means the search found no listing.

**Choose tools with `AGENT_TOOLS`** (set it where you start the API, then restart it). The
suggested ablation arms are all the tools, each tool removed in turn, and no tools:

| Arm | `AGENT_TOOLS` | Agent's tools | Prompt |
|---|---|---|---|
| Full agent | Unset | Every registered tool | Agent prompt (tools paragraph) |
| No bookstore check | `search_open_library,search_web` | Open Library and web search | Agent prompt |
| No web search | `search_open_library,search_bookstores` | Open Library and bookstore check | Agent prompt |
| No Open Library | `search_web,search_bookstores` | Web search and bookstore check | Agent prompt |
| No tools | `none` | None; the tool server is not started | Baseline prompt (no-tools paragraph) |

Other combinations also work, for example a single tool such as `search_web`. Names are
separated by commas, and case and spaces are ignored. A name the tool server does not provide
makes every agent request fail with HTTP 502, and the API log names the unknown and available
tools, so a typo cannot quietly run a different arm. Each result records the tools the agent
could call in `response.metrics.enabled_tools`.

**Tool ablation.** Run one arm per API start, each into its own output folder, with the same
`--provider` as the rest of the experiment. For example, the arm without the bookstore check:

```bash
# Terminal 1: start the API for this arm
AGENT_TOOLS=search_open_library,search_web uvicorn app.main:app

# Terminal 2: run the agent on the chosen input into this arm's folder
python scripts/run_experiment.py --system agent --input "$INPUT" \
    --output "$OUT/agent_no_bookstores/agent.jsonl"
```

Repeat for the other arms (for example `agent_no_web`, `agent_no_open_library` and
`agent_no_tools`); the unset run is the full agent. Comparing the no-tools arm with the
baseline shows the effect of calling the model through the agent loop. Comparing it with the
full agent shows the effect of having tools at all, which also includes the tools paragraph in
the prompt, because the no-tools arm uses the baseline prompt. Comparing each other arm with
the full agent shows what the removed tool adds when the others are present; both keep the
agent prompt, so only the tools differ. Develop on the dev set; run arms on the test set only
after the configuration is frozen, and report them as analysis.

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
| `--provider` | `BOOK_VERIFY_FOUNDATION_PROVIDER` | `anthropic` |
| `--opencode-model` | None | Omitted; server default |
| `--timeout` | `BOOK_VERIFY_TIMEOUT_SECONDS` | `300` seconds per request |
| `--request-delay-seconds` | `BOOK_VERIFY_REQUEST_DELAY_SECONDS` | `2` seconds |
| `--work-id` (repeatable) | None | All works |

### Record what you used

Each result line records the selected provider. The run script does not save the full
configuration, so also note the Git commit, any uncommitted code changes, model and
settings, and any tool changes. Use a new output file after changing the provider, model,
prompt or input data; do not append another configuration to an existing result file.

The evaluator prints the provider recorded in the results. Older JSONL results that do not
contain a `provider` field are reported as `unknown`.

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
  left out of the classification scores. To retry it, pass its `--work-id` and exact
  `--iteration-index` to `run_experiment.py`, writing to a new output file. `--iteration-index N`
  runs only iteration N; `--iteration N` still runs iterations 1 through N.
- **Clean and merge retries** without changing the source files. The cleaner keeps only rows
  marked `valid: true` with a usable, consistent class label, and merges results by
  `(work_id, iteration)`. A valid retry replaces the matching original; invalid retries do not
  erase a valid original. Supply retries in precedence order, with the newest retry last:

  ```powershell
  python scripts\clean_experiment_results.py `
      --input data\experiments\glm\test\full\agent_web.jsonl `
      --retry data\experiments\glm\test\full\agent_web_retry_20261203_164014_924112_68e1e994.jsonl `
      --output data\experiments\glm\test\full\agent_web_cleaned.jsonl
  ```

  Repeat `--retry` to include multiple retry files. If `--output` is omitted, the cleaner writes
  `<input-name>_cleaned.jsonl` beside the original. It reports rows filtered and replaced;
  malformed JSON, invalid identities, and duplicate identities within one source file raise
  errors rather than being silently discarded. Use the cleaned file for analysis/evaluation.
- **Always pass `--ground-truth`.** It defaults to the test-set labels
  (`data/simplified_data_sets/test_ground_truth.csv`), which do not apply to the dev set.

## Trial run

To check the setup before a full run, change the output folder to one used only for trials,
such as `data/experiments/trial`. Then add `--work-id` with an ID from the chosen dataset to
the `run_experiment.py` command. The report will count all other works as missing.
