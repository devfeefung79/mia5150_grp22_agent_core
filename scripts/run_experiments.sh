#!/usr/bin/env bash
set -e

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project_dir="$(cd "$script_dir/.." && pwd)"
run_dir="$project_dir/data/experiments/dev_comparison_$(date +%Y%m%d_%H%M%S)_$$"
mkdir -p "$run_dir"

for data_set in small_set simplified_set; do
	if [[ "$data_set" == "small_set" ]]; then
		input_file="$project_dir/data/full_data_sets/dev_set.jsonl"
	else
		input_file="$project_dir/data/simplified_data_sets/dev_set.jsonl"
	fi

	for system in baseline agent; do
		output_file="$run_dir/${data_set}_${system}.jsonl"
		echo "Running $system on $data_set dev data"
		python "$script_dir/run_experiment.py" \
			--system "$system" \
			--input "$input_file" \
			--output "$output_file"
	done
done

echo "Experiment results saved in $run_dir"
echo "Langfuse traces, when enabled, are saved beside their result files."
