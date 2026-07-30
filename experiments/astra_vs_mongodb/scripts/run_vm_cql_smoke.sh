#!/usr/bin/env bash
set -euo pipefail

umask 077

root_dir="${VECTORDBBENCH_ROOT:-$HOME/VectorDBBench}"
env_file="${ASTRA_ENV_FILE:-$HOME/.env}"
venv_dir="${ASTRA_VENV_DIR:-$root_dir/.venv-astra-benchmark-py313}"
bundle="${ASTRA_DB_SECURE_CONNECT_BUNDLE:-$HOME/.astra/secure-connect-astra-benchmarking.zip}"
table="${ASTRA_CQL_TABLE:-astra_mongo_cql_pilot_d1536_20260730}"
overfetch_factor="${ASTRA_CQL_OVERFETCH_FACTOR:-50}"
run_stamp="$(date -u +%Y%m%dT%H%M%SZ)"
output_dir="${ASTRA_OUTPUT_DIR:-$root_dir/experiments/astra_vs_mongodb/results/vm-cql-smoke-$run_stamp}"

if [[ ! -r "$env_file" ]]; then
  echo "Cannot read environment file: $env_file" >&2
  exit 1
fi
if [[ ! -r "$bundle" ]]; then
  echo "Cannot read Secure Connect Bundle: $bundle" >&2
  exit 1
fi

set -a
# shellcheck disable=SC1090
. "$env_file"
set +a
unset OPENAI_API_KEY

if [[ -z "${ASTRA_DB_APPLICATION_TOKEN:-}" ]]; then
  echo "Missing ASTRA_DB_APPLICATION_TOKEN in $env_file" >&2
  exit 1
fi

export BENCHMARK_CLIENT_LOCATION="${BENCHMARK_CLIENT_LOCATION:-AWS us-east-2}"
export BENCHMARK_CLIENT_INSTANCE_TYPE="${BENCHMARK_CLIENT_INSTANCE_TYPE:-i7i.4xlarge}"
export BENCHMARK_CLIENT_REGION_MATCHED="${BENCHMARK_CLIENT_REGION_MATCHED:-true}"

cd "$root_dir"

exec "$venv_dir/bin/python" \
  experiments/astra_vs_mongodb/benchmark.py run \
  --transport cql \
  --secure-connect-bundle "$bundle" \
  --dataset-dir .data/astra_vs_mongodb/openai_small_50k \
  --collection "$table" \
  --cql-overfetch-factor "$overfetch_factor" \
  --keyspace default_keyspace \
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
