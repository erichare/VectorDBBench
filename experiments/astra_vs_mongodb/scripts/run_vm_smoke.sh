#!/usr/bin/env bash
set -euo pipefail

umask 077

root_dir="${VECTORDBBENCH_ROOT:-$HOME/VectorDBBench}"
env_file="${ASTRA_ENV_FILE:-$HOME/.env}"
venv_dir="${ASTRA_VENV_DIR:-$root_dir/.venv-astra-benchmark-py313}"
collection="${ASTRA_COLLECTION:-astra_mongo_pilot_d1536_20260730}"
run_stamp="$(date -u +%Y%m%dT%H%M%SZ)"
output_dir="${ASTRA_OUTPUT_DIR:-$root_dir/experiments/astra_vs_mongodb/results/vm-smoke-$run_stamp}"

if [[ ! -r "$env_file" ]]; then
  echo "Cannot read environment file: $env_file" >&2
  exit 1
fi

set -a
# shellcheck disable=SC1090
. "$env_file"
set +a

# The checked-in corpus is already embedded; do not expose the unused key to
# the benchmark child process.
unset OPENAI_API_KEY

export BENCHMARK_CLIENT_LOCATION="${BENCHMARK_CLIENT_LOCATION:-AWS us-east-2}"
export BENCHMARK_CLIENT_INSTANCE_TYPE="${BENCHMARK_CLIENT_INSTANCE_TYPE:-i7i.4xlarge}"
export BENCHMARK_CLIENT_REGION_MATCHED="${BENCHMARK_CLIENT_REGION_MATCHED:-true}"

for variable in ASTRA_DB_API_ENDPOINT ASTRA_DB_APPLICATION_TOKEN; do
  if [[ -z "${!variable:-}" ]]; then
    echo "Missing required variable in $env_file: $variable" >&2
    exit 1
  fi
done

cd "$root_dir"

exec "$venv_dir/bin/python" \
  experiments/astra_vs_mongodb/benchmark.py run \
  --dataset-dir .data/astra_vs_mongodb/openai_small_50k \
  --collection "$collection" \
  --dimension 1536 \
  --query-count 5 \
  --limits 10 \
  --concurrency 1 \
  --filter-percent 3 \
  --requests-per-scenario 5 \
  --warmup-requests 2 \
  --repetitions 1 \
  --stability-probe-count 3 \
  --stability-interval-seconds 5 \
  --stability-threshold 0.90 \
  --output-dir "$output_dir"
