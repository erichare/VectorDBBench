#!/usr/bin/env bash
set -euo pipefail

umask 077

root_dir="${VECTORDBBENCH_ROOT:-$HOME/VectorDBBench}"
env_file="${ASTRA_ENV_FILE:-$HOME/.env}"
venv_dir="${ASTRA_VENV_DIR:-$root_dir/.venv-astra-benchmark-py313}"
bundle="${ASTRA_DB_SECURE_CONNECT_BUNDLE:-$HOME/.astra/secure-connect-astra-benchmarking.zip}"
table="${ASTRA_CQL_TABLE:-astra_mongo_cql_pilot_d1536_20260730}"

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

cd "$root_dir"

exec "$venv_dir/bin/python" \
  experiments/astra_vs_mongodb/benchmark.py load \
  --transport cql \
  --secure-connect-bundle "$bundle" \
  --dataset-dir .data/astra_vs_mongodb/openai_small_50k \
  --collection "$table" \
  --keyspace default_keyspace \
  --dimension 1536 \
  --filter-percent 3 \
  --load-batch-size 1000 \
  --insert-concurrency 100 \
  --readiness-probe-count 10 \
  --readiness-wait-seconds 900 \
  --recreate
