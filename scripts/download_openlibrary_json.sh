# NOT VALID - need debug
#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   export OPENLIBRARY_CONTACT="you@example.com"
#   ./scripts/download_openlibrary_json.sh [--force] [WORK_ID ...]
#   PYTHON=/path/to/python ./scripts/download_openlibrary_json.sh
#
# With no IDs, the 50 work IDs below are downloaded. Raw API responses are
# saved separately from data/output, which contains processed application data.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
OUTPUT_DIR="$REPO_ROOT/data/test-cases/openlibrary_json"
if [[ -n "${PYTHON:-}" ]]; then
	PYTHON_COMMAND="$PYTHON"
elif [[ -x "$REPO_ROOT/venv/Scripts/python.exe" ]]; then
	PYTHON_COMMAND="$REPO_ROOT/venv/Scripts/python.exe"
elif [[ -x "$REPO_ROOT/venv/bin/python" ]]; then
	PYTHON_COMMAND="$REPO_ROOT/venv/bin/python"
elif [[ "$OSTYPE" == msys* || "$OSTYPE" == cygwin* ]]; then
	PYTHON_COMMAND="$(command -v python || true)"
else
	PYTHON_COMMAND="$(command -v python3 || command -v python || true)"
fi
if [[ -z "$PYTHON_COMMAND" ]]; then
	printf 'Python 3 was not found. Activate the project venv or set PYTHON.\n' >&2
	exit 127
fi
FORCE=0

if [[ "${1:-}" == "--force" ]]; then
	FORCE=1
	shift
fi

if [[ "$#" -gt 0 ]]; then
	WORK_IDS=("$@")
else
	WORK_IDS=(
		OL36114304W OL36484588W OL36735063W OL37567517W OL37568404W
		OL37634583W OL37761446W OL37833472W OL37868415W OL37883277W
		OL37939913W OL37940910W OL37942678W OL37944491W OL37981524W
		OL38120344W OL39171311W OL39172449W OL39216749W OL41884011W
		OL41892025W OL41903756W OL42405299W OL42406985W OL42410572W
		OL42417257W OL42422738W OL42423852W OL42438986W OL42441981W
		OL42552057W OL42559250W OL44574647W OL44586699W OL44591210W
		OL44600448W OL44610687W OL45157865W OL45621417W OL45627478W
		OL45633434W
		OL45920324W OL45923156W OL45924725W OL45925000W OL45998017W
		OL46001030W OL46002101W OL46020992W OL46021220W
	)
fi

: "${OPENLIBRARY_CONTACT:?Set OPENLIBRARY_CONTACT to your email or phone for the User-Agent}"
mkdir -p "$OUTPUT_DIR"

tmp_file=""
cleanup() {
	if [[ -n "$tmp_file" && -f "$tmp_file" ]]; then
		rm -f -- "$tmp_file"
	fi
}
trap cleanup EXIT

downloaded=0
skipped=0
for index in "${!WORK_IDS[@]}"; do
	work_id="${WORK_IDS[$index]}"
	if [[ ! "$work_id" =~ ^OL[0-9]+W$ ]]; then
		printf 'Invalid Open Library work ID: %s\n' "$work_id" >&2
		exit 2
	fi

	output_file="$OUTPUT_DIR/$work_id.json"
	if [[ -f "$output_file" && "$FORCE" -eq 0 ]]; then
		printf 'Skipping existing file: %s\n' "$output_file"
		((skipped += 1))
		continue
	fi

	tmp_file="$(mktemp "$OUTPUT_DIR/.${work_id}.XXXXXX")"
	printf 'Downloading %s...\n' "$work_id"
	curl \
		--fail \
		--location \
		--silent \
		--show-error \
		--retry 3 \
		--retry-delay 2 \
		--retry-max-time 30 \
		--user-agent "mia5150_grp22_agent_core/1.0 ($OPENLIBRARY_CONTACT)" \
		--output "$tmp_file" \
		"https://openlibrary.org/works/$work_id.json"

	"$PYTHON_COMMAND" - "$tmp_file" "$work_id" <<'PY'
import json
import sys

filename, work_id = sys.argv[1:]
with open(filename, encoding="utf-8") as response:
    record = json.load(response)

if not isinstance(record, dict) or record.get("key") not in {
    work_id,
    f"/works/{work_id}",
}:
    raise SystemExit(f"Response is not the expected Open Library work: {work_id}")
PY

	mv -f -- "$tmp_file" "$output_file"
	tmp_file=""
	printf 'Saved %s\n' "$output_file"
	((downloaded += 1))

	if (( index < ${#WORK_IDS[@]} - 1 )); then
		sleep 1
	fi
done

printf 'Finished: %d downloaded, %d skipped. Files are in %s\n' \
	"$downloaded" "$skipped" "$OUTPUT_DIR"