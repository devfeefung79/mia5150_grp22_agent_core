# Running the Gemini experiments

Model: `gemini-3.5-flash-lite`. All commands run from the repository root on Linux.

## 1. Setup

```bash
pip install uv
uv venv ./venv --python 3.12
source venv/bin/activate
uv pip install -r requirements.txt
cp .env.example .env
```

Fill in `.env`:

```
GEMINI_API_KEY=...
GEMINI_MODEL=gemini-3.5-flash-lite
TAVILY_API_KEY=...          # agent web and bookstore search
LANGFUSE_SECRET_KEY=...     # traces
LANGFUSE_PUBLIC_KEY=...
LANGFUSE_BASE_URL=https://cloud.langfuse.com
```

Build the input data if `data/*_data_sets/*_set.jsonl` is missing:

```bash
python scripts/prepare_full_data_set.py --set dev_set
python scripts/prepare_full_data_set.py --set test_set
python scripts/prepare_simplified_data_set.py --set all
```

## 2. Experiment grid

| Item | Values |
|---|---|
| Split | `dev` (25 books), `test` (50 books) |
| Input | `full`, `simplified` |
| Baseline | `baseline` |
| Agent arms | `agent_none`, `agent_web`, `agent_web_ol`, `agent_web_bookstores`, `agent_all` |
| Repeats | `rep1`, `rep2`, ... (one results file each) |

Results go to `data/experiments/gemini/<split>/<input>/<arm>/<rep>.jsonl`.

| Arm | `AGENT_TOOLS` |
|---|---|
| `agent_none` | `none` |
| `agent_web` | `search_web` |
| `agent_web_ol` | `search_web,search_open_library` |
| `agent_web_bookstores` | `search_web,search_bookstores` |
| `agent_all` | `search_open_library,search_web,search_bookstores` |

## 3. Run command

Every run uses the same command. Fill in the placeholders:

```bash
source venv/bin/activate
python scripts/run_experiment.py --system <SYSTEM> --provider google \
  --input data/<INPUT>_data_sets/<SPLIT>_set.jsonl \
  --output data/experiments/gemini/<SPLIT>/<INPUT>/<ARM>/<REP>.jsonl
```

| Placeholder | Values |
|---|---|
| `<SYSTEM>` | `baseline` or `agent` |
| `<SPLIT>` | `dev` or `test` |
| `<INPUT>` | `full` or `simplified` |
| `<ARM>` | `baseline`, `agent_none`, `agent_web`, `agent_web_ol`, `agent_web_bookstores`, `agent_all` |
| `<REP>` | `rep1`, `rep2`, ... |

Example: `agent`, `test`, `full`, `agent_web`, `rep1`:

```bash
python scripts/run_experiment.py --system agent --provider google \
  --input data/full_data_sets/test_set.jsonl \
  --output data/experiments/gemini/test/full/agent_web/rep1.jsonl
```

## 4. Baseline

Terminal 1:

```bash
source venv/bin/activate
uvicorn app.main:app
```

Terminal 2:

```bash
source venv/bin/activate
python scripts/run_experiment.py --system baseline --provider google \
  --input data/full_data_sets/test_set.jsonl \
  --output data/experiments/gemini/test/full/baseline/rep1.jsonl
python scripts/run_experiment.py --system baseline --provider google \
  --input data/simplified_data_sets/test_set.jsonl \
  --output data/experiments/gemini/test/simplified/baseline/rep1.jsonl
```

Then check the results as described in section 6.

## 5. Agent arms

The API must be restarted for each `AGENT_TOOLS` value. Repeat the block below once per arm.

Terminal 1 (stop the old API if running):

```bash
source venv/bin/activate
AGENT_TOOLS=search_web uvicorn app.main:app --port 8000
```

Terminal 2 (arm `agent_web` as the example):

```bash
source venv/bin/activate
python scripts/run_experiment.py --system agent --provider google \
  --input data/full_data_sets/test_set.jsonl \
  --output data/experiments/gemini/test/full/agent_web/rep1.jsonl
python scripts/run_experiment.py --system agent --provider google \
  --input data/simplified_data_sets/test_set.jsonl \
  --output data/experiments/gemini/test/simplified/agent_web/rep1.jsonl
```

Repeat for the other arms with their `AGENT_TOOLS` value and name from the table in section 2.

Replace `test` with `dev` to run the dev split.

Before a web arm, check the Tavily credits left on the key in `.env` (skip for `agent_none`):

```bash
set -a; source .env; set +a
curl -s -H "Authorization: Bearer $TAVILY_API_KEY" https://api.tavily.com/usage
```

Credits left = `account.plan_limit` - `account.plan_usage`.

## 6. After each run

Replace `FILE` with the results file, e.g. `data/experiments/gemini/test/full/agent_web/rep1.jsonl`.

**Check** books done, invalid answers, and failed searches:

```bash
python3 - FILE <<'EOF'
import json, sys
path = sys.argv[1]
rows = [json.loads(line) for line in open(path) if line.strip()]
failed = sum(
    'Search failed' in json.dumps(step.get('output'))
    for row in rows for step in row['response'].get('tool_trace') or []
)
invalid = sum(not row['valid'] for row in rows)
print(f'{path}: {len(rows)} books, {invalid} invalid, {failed} failed searches')
EOF
```

**Count Tavily credits used** (`search_web` = 1, `search_bookstores` = 2, failed searches cost nothing).

```bash
python3 - FILE <<'EOF'
import json, sys
cost = {'search_web': 1, 'search_bookstores': 2}
credits = 0
for line in open(sys.argv[1]):
    if line.strip():
        for step in json.loads(line)['response'].get('tool_trace') or []:
            if 'Search failed' not in json.dumps(step.get('output')):
                credits += cost.get(step.get('name'), 0)
print(f'{sys.argv[1]}: {credits} credits')
EOF
```

**Drop books with failed searches** (so a rerun redoes them):

```bash
python3 - FILE <<'EOF'
import json, sys
path = sys.argv[1]
lines = [line for line in open(path) if line.strip()]
keep = [
    line for line in lines
    if 'Search failed' not in json.dumps(
        [step.get('output') for step in json.loads(line)['response'].get('tool_trace') or []]
    )
]
open(path, 'w').writelines(keep)
print(f'{path}: kept {len(keep)} of {len(lines)} books')
EOF
```

- Fewer books than the split size (25 dev / 50 test): rerun the **same** `run_experiment.py` command. It only does the missing books.
- Failed searches (Tavily out of credits): drop them with the script above, add credits, rerun the same command.
- Invalid answers (agent ran out of steps): rerun is optional; they count as wrong or are excluded by the report, see section 7.

## 7. Reports

Run for each results file. The ground-truth file is `data/dev_ground_truth.csv` or `data/test_ground_truth.csv`.

```bash
python scripts/evaluate_experiments.py --system agent \
  --ground-truth data/test_ground_truth.csv \
  --results data/experiments/gemini/test/full/agent_web/rep1.jsonl \
  --report data/experiments/gemini/test/full/agent_web/rep1_report.txt
```

Use `--system baseline` for baseline files. The report excludes invalid answers by default.

## 8. Analysis notebook

```bash
jupyter lab notebooks/analyze_gemini_experiment.ipynb
```

Set `SPLIT = 'dev'` or `'test'` in the first code cell, then run all cells. Outputs (tables, PNGs) go to `data/experiments/gemini/analysis/<split>/`.