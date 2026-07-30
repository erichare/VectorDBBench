# Astra DB vs MongoDB Vector Search Benchmark

This experiment reproduces the observable parts of MongoDB's published
[Vector Search benchmark](https://www.mongodb.com/docs/vector-search/benchmark/results/)
on Astra DB Serverless:

- OpenAI-generated, 1536-dimensional embeddings from the public
  VectorDBBench C4 corpus
- cosine approximate-nearest-neighbor (ANN) search
- limits of 10 and 100
- client concurrency of 1, 10, and 100
- an unfiltered case and a deterministic 3% selective filter
- recall against exact ground truth, client latency, and throughput

The pilot profile uses 50,000 vectors so that correctness, data loading, and
report generation can be reproduced cheaply. The publication profile uses the
same 5,000,000-vector VectorDBBench corpus and is the closest public
OpenAI-embedding analogue to MongoDB's 5.5M-vector dimensionality tests.

## Important comparability boundaries

MongoDB used Amazon Reviews 2023 text embedded by Voyage AI, 5.5M and 15.3M
corpora, dedicated Atlas Search Nodes, and explicit `numCandidates` sweeps.
Astra DB does not expose a `numCandidates` control and supports ANN rather than
an exact vector-search mode. This harness therefore:

1. computes or consumes independent exact ground truth outside Astra DB;
2. reports Astra's measured operating point without inventing a candidate
   sweep;
3. digitizes selected values from MongoDB's official charts with explicit
   uncertainty so both products can appear in the same figures;
4. keeps the 50K/1536d cross-region Astra pilot visibly separate from
   MongoDB's 15.3M/2048d same-region published reference.

The checked-in reference rows and extraction contract live in
`reference/mongodb_published_estimates.csv` and `reference/README.md`. The raw
MongoDB result table is not public, so values marked as estimates must not be
presented as MongoDB measurements made by this repository.

The harness supports both the Astra Data API and native CQL. Native CQL uses a
fixed-schema table with a `vector<float, N>` column, a cosine Storage-Attached
Index (SAI), and an indexed integer filter column. It requires an unextracted
Secure Connect Bundle. Every result row and metadata file records the transport
so Data API and CQL measurements cannot be silently mixed.

## Environment

Python 3.11 or 3.12 is recommended.

```bash
python -m venv .venv-astra-benchmark
source .venv-astra-benchmark/bin/activate
python -m pip install -r experiments/astra_vs_mongodb/requirements.txt
```

Set secrets in the shell. Never put them in a checked-in command or result:

```bash
export ASTRA_DB_API_ENDPOINT='https://<database-id>-<region>.apps.astra.datastax.com'
export ASTRA_DB_APPLICATION_TOKEN='AstraCS:...'
export ASTRA_DB_SECURE_CONNECT_BUNDLE="$HOME/.astra/secure-connect-astra-benchmarking.zip"
```

## Reproduce the 50K pilot

Download and verify the public corpus:

```bash
python experiments/astra_vs_mongodb/benchmark.py dataset \
  --dataset-dir .data/astra_vs_mongodb/openai_small_50k
```

Create and load the 1536-dimensional Astra collection:

```bash
python experiments/astra_vs_mongodb/benchmark.py load \
  --dataset-dir .data/astra_vs_mongodb/openai_small_50k \
  --collection astra_mongo_pilot_d1536 \
  --dimension 1536 \
  --recreate
```

Run the MongoDB-aligned 50-query matrix and generate the report:

```bash
python experiments/astra_vs_mongodb/benchmark.py run \
  --dataset-dir .data/astra_vs_mongodb/openai_small_50k \
  --collection astra_mongo_pilot_d1536 \
  --dimension 1536 \
  --query-count 50 \
  --limits 10 100 \
  --concurrency 1 10 100 \
  --filter-percent 3 \
  --repetitions 3 \
  --output-dir experiments/astra_vs_mongodb/results/pilot

python experiments/astra_vs_mongodb/benchmark.py report \
  --result-dir experiments/astra_vs_mongodb/results/pilot \
  --mongodb-estimates experiments/astra_vs_mongodb/reference/mongodb_published_estimates.csv \
  --output-dir experiments/astra_vs_mongodb/report
```

By default, `run` follows MongoDB's public scripts and submits 50 measured
requests per scenario. Requested concurrency 100 therefore has an effective
maximum of 50. Use `--requests-per-scenario 100` to saturate 100 client workers,
and label that run as a deliberate deviation. Warm-up requests exercise the
requested concurrency and are excluded from the measurements.

The runner waits for distributed document probes, requires filtered top-k
result sets to stabilize, and requires independently scored filtered recall to
clear `--readiness-minimum-recall` twice before timing. This avoids counting
partially indexed results immediately after a bulk load.

### Native CQL

Create and load a dedicated fixed-schema CQL table:

```bash
python experiments/astra_vs_mongodb/benchmark.py load \
  --transport cql \
  --secure-connect-bundle "$ASTRA_DB_SECURE_CONNECT_BUNDLE" \
  --dataset-dir .data/astra_vs_mongodb/openai_small_50k \
  --collection astra_mongo_cql_pilot_d1536 \
  --cql-overfetch-factor 10 \
  --dimension 1536 \
  --recreate
```

Run the same matrix over native CQL:

```bash
python experiments/astra_vs_mongodb/benchmark.py run \
  --transport cql \
  --secure-connect-bundle "$ASTRA_DB_SECURE_CONNECT_BUNDLE" \
  --dataset-dir .data/astra_vs_mongodb/openai_small_50k \
  --collection astra_mongo_cql_pilot_d1536 \
  --dimension 1536 \
  --query-count 50 \
  --limits 10 100 \
  --concurrency 1 10 100 \
  --filter-percent 3 \
  --repetitions 3 \
  --output-dir experiments/astra_vs_mongodb/results/cql-pilot
```

The CQL table is deliberately separate from Data API collections. Although
collection backing tables can be visible in CQL schema metadata, their layout
is an implementation detail and is not used by this benchmark.

The VM CQL runners default to a disclosed `50x` server-limit overfetch
(`LIMIT 500` for requested `k=10`, capped `LIMIT 1000` for `k=100`) and truncate the
returned IDs to `k` before scoring. DataStax documents that lower vector-search
limits reduce accuracy. Override this operating point with
`ASTRA_CQL_OVERFETCH_FACTOR`; every result row records both requested `k` and
the actual server limit.

## Prepared benchmark VM

On a VM where this repository is installed at `~/VectorDBBench`, the benchmark
environment is `~/.venv-astra-benchmark-py313` (Python 3.13) and the verified
50K corpus is stored at `.data/astra_vs_mongodb/openai_small_50k`. Python 3.13
avoids the HTTP connection-reuse bug in Ubuntu's Python 3.12.3 that would
otherwise distort AstraPy latency and throughput.

Keep the Astra configuration in `~/.env` with mode `600`, and keep the
unextracted Secure Connect Bundle outside the repository:

```bash
OPENAI_API_KEY=...
ASTRA_DB_API_ENDPOINT=https://<database-id>-<region>.apps.astra.datastax.com
ASTRA_DB_APPLICATION_TOKEN=AstraCS:...
```

```bash
install -d -m 700 "$HOME/.astra"
install -m 600 secure-connect-database.zip \
  "$HOME/.astra/secure-connect-astra-benchmarking.zip"
```

The OpenAI key is not required for the checked-in VectorDBBench corpus or the
benchmark runs. It is retained only for future embedding experiments.

Run a low-cost live connectivity and correctness smoke test:

```bash
~/VectorDBBench/experiments/astra_vs_mongodb/scripts/run_vm_smoke.sh
```

Run the complete three-repetition 50K pilot:

```bash
~/VectorDBBench/experiments/astra_vs_mongodb/scripts/run_vm_pilot.sh
```

Create/load the dedicated CQL table, run a CQL smoke test, and run the complete
CQL pilot:

```bash
~/VectorDBBench/experiments/astra_vs_mongodb/scripts/load_vm_cql.sh
~/VectorDBBench/experiments/astra_vs_mongodb/scripts/run_vm_cql_smoke.sh
~/VectorDBBench/experiments/astra_vs_mongodb/scripts/run_vm_cql_pilot.sh
```

Both commands default to the existing
`astra_mongo_pilot_d1536_20260730` collection and write to a timestamped result
directory. Override the collection or output location without editing scripts:

```bash
ASTRA_COLLECTION=my_collection \
ASTRA_OUTPUT_DIR="$HOME/results/my-run" \
  ~/VectorDBBench/experiments/astra_vs_mongodb/scripts/run_vm_pilot.sh
```

## Publication run

For a defensible performance comparison:

- run the client on EC2 in the Astra database's AWS region;
- use a dedicated database with no unrelated load;
- load the 5M OpenAI corpus;
- run at least three complete repetitions;
- record the Astra tier, region, vector count, client instance type, package
  versions, and UTC timestamps;
- treat the 50K local run as a functional pilot, not as publication evidence.

The harness accepts any VectorDBBench OpenAI directory containing one or more
`train*.parquet` or `shuffle_train*.parquet` files plus `test.parquet` and
`neighbors.parquet`.

## Result files

- `metadata.json`: environment and experiment contract, with secrets excluded
- `raw.jsonl`: one record per request
- `summary.csv`: one row per scenario
- `reference/mongodb_published_estimates.csv`: rounded, uncertainty-labeled
  values digitized from MongoDB's official published charts
- `REPORT.md`: generated technical narrative
- `artifact.json`: validated portable-report input for the HTML renderer
- `REPORT.html`: self-contained interactive report generated from `artifact.json`
- `charts/*.png`: static, publication-ready figures

The generator never serializes the Astra application token.

The generated HTML report can be built from `artifact.json` with the canonical
Data Analytics portable-artifact renderer. In a Codex workspace with that
plugin installed:

```bash
node "$DATA_ANALYTICS_PLUGIN_ROOT/skills/build-report/scripts/deliver_portable_artifact.mjs" \
  --input experiments/astra_vs_mongodb/report/artifact.json \
  --output experiments/astra_vs_mongodb/report/REPORT.html
```

Set `DATA_ANALYTICS_PLUGIN_ROOT` to the installed Data Analytics plugin
directory. Validate `artifact.json` with the plugin's artifact validator before
building so schema errors cannot produce a partial report.
