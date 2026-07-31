from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

MODULE_PATH = Path(__file__).parents[1] / "benchmark.py"
SPEC = importlib.util.spec_from_file_location("astra_mongo_benchmark", MODULE_PATH)
benchmark = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = benchmark
SPEC.loader.exec_module(benchmark)


def write_fixture_dataset(root: Path) -> None:
    train = pa.table(
        {
            "id": [0, 1, 2, 3, 100],
            "emb": [
                [1.0, 0.0, 0.0],
                [0.8, 0.2, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.9, 0.1, 0.0],
            ],
        },
    )
    test = pa.table({"id": [0], "emb": [[1.0, 0.0, 0.0]]})
    neighbors = pa.table({"id": [0], "neighbors_id": [[0, 100, 1, 2, 3]]})
    pq.write_table(train, root / "train.parquet")
    pq.write_table(test, root / "test.parquet")
    pq.write_table(neighbors, root / "neighbors.parquet")


def test_exact_ground_truth_unfiltered_and_filtered(tmp_path: Path) -> None:
    write_fixture_dataset(tmp_path)
    _, queries = benchmark.load_queries(tmp_path, dimension=3, query_count=1)

    unfiltered = benchmark.exact_ground_truth(
        tmp_path,
        queries,
        dimension=3,
        limit=3,
        filter_percent=0,
        max_vectors=None,
        batch_size=2,
    )
    filtered = benchmark.exact_ground_truth(
        tmp_path,
        queries,
        dimension=3,
        limit=2,
        filter_percent=3,
        max_vectors=None,
        batch_size=2,
    )

    assert unfiltered == [[0, 100, 1]]
    assert filtered == [[0, 100]]


def test_overlap_recall_uses_limit_denominator() -> None:
    assert benchmark.overlap_recall([1, 2, 9], [1, 2, 3], 3) == pytest.approx(2 / 3)
    assert benchmark.overlap_recall([], [1, 2], 2) == 0


def test_summary_records_requested_and_effective_concurrency() -> None:
    scenario = benchmark.Scenario(dimension=1536, limit=10, requested_concurrency=100, filter_percent=0)
    results = [benchmark.RequestResult(index, index, 10.0 + index, 0.9, 10, list(range(10))) for index in range(50)]
    summary = benchmark.summarize(
        scenario,
        results,
        wall_seconds=2.0,
        vector_count=50_000,
        requests_per_scenario=50,
    )

    assert summary["requested_concurrency"] == 100
    assert summary["effective_concurrency"] == 50
    assert summary["qps"] == 25
    assert summary["recall_mean"] == pytest.approx(0.9)


def test_summary_records_cql_transport() -> None:
    scenario = benchmark.Scenario(dimension=1536, limit=10, requested_concurrency=1, filter_percent=0)
    result = benchmark.RequestResult(0, 0, 10.0, 1.0, 10, list(range(10)))

    summary = benchmark.summarize(
        scenario,
        [result],
        wall_seconds=0.1,
        vector_count=50_000,
        requests_per_scenario=1,
        transport="CQL",
    )

    assert summary["transport"] == "CQL"


def test_cql_identifiers_are_strict_and_bounded() -> None:
    assert benchmark.validate_cql_identifier("vector_table_20260730", "table") == "vector_table_20260730"
    with pytest.raises(ValueError, match="must match"):
        benchmark.validate_cql_identifier("vector-table", "table")
    with pytest.raises(ValueError, match="at most 48"):
        benchmark.validate_cql_identifier("v" * 49, "table")


def test_parser_accepts_native_cql_options(tmp_path: Path) -> None:
    bundle = tmp_path / "secure-connect.zip"
    args = benchmark.build_parser().parse_args(
        [
            "run",
            "--transport",
            "cql",
            "--secure-connect-bundle",
            str(bundle),
            "--collection",
            "vector_table",
            "--dataset-dir",
            str(tmp_path),
            "--output-dir",
            str(tmp_path / "results"),
        ],
    )

    benchmark.validate_args(args)
    assert args.transport == "cql"
    assert args.secure_connect_bundle == bundle


def test_aggregate_summary_uses_run_medians() -> None:
    rows = []
    for repetition, qps in enumerate([10.0, 30.0, 20.0], start=1):
        rows.append(
            {
                "dimension": 1536,
                "limit": 10,
                "filter_percent": 0,
                "requested_concurrency": 1,
                "qps": qps,
                "wall_seconds": 5.0,
                "recall_mean": 0.95,
                "recall_min": 0.9,
                "latency_mean_ms": 50.0,
                "latency_p50_ms": qps,
                "latency_p95_ms": 70.0,
                "latency_p99_ms": 80.0,
                "repetition": repetition,
            },
        )

    row = benchmark.aggregate_summary(rows)[0]
    assert row["qps"] == 20
    assert row["qps_run_min"] == 10
    assert row["qps_run_max"] == 30
    assert row["repetitions"] == 3


def test_wait_for_readiness_retries_until_all_probes_are_visible(monkeypatch: pytest.MonkeyPatch) -> None:
    class Backend:
        calls = 0

        def probe(self, identifier: int, vector: np.ndarray, filter_percent: int) -> bool:
            self.calls += 1
            return self.calls > 2

        def count(self):
            return 2

    monkeypatch.setattr(benchmark.time, "sleep", lambda _: None)
    result = benchmark.wait_for_readiness(
        Backend(),
        [(1, np.asarray([1.0])), (2, np.asarray([2.0]))],
        timeout_seconds=5,
        poll_seconds=0,
        filter_percent=3,
    )

    assert result["ready_probes"] == 2
    assert result["estimated_document_count"] == 2


def test_result_set_stability_is_mean_top_k_overlap() -> None:
    score = benchmark.result_set_stability([[1, 2], [3, 4]], [[1, 9], [3, 4]], limit=2)
    assert score == pytest.approx(0.75)


def test_recall_readiness_requires_two_passing_checks(monkeypatch: pytest.MonkeyPatch) -> None:
    class Backend:
        calls = 0

        def search(self, vector: np.ndarray, limit: int, filter_percent: int) -> list[int]:
            del vector, limit, filter_percent
            self.calls += 1
            return [9, 8] if self.calls == 1 else [1, 2]

    monkeypatch.setattr(benchmark.time, "sleep", lambda _: None)
    result = benchmark.wait_for_recall_quality(
        Backend(),
        np.asarray([[1.0, 0.0]]),
        [[1, 2]],
        limit=2,
        filter_percent=3,
        probe_count=1,
        concurrency=1,
        interval_seconds=0,
        threshold=0.9,
        timeout_seconds=5,
    )

    assert result["checks"] == 3
    assert result["last_recall"] == 1


def test_report_artifacts_do_not_contain_token(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    result_dir = tmp_path / "results"
    report_dir = tmp_path / "report"
    result_dir.mkdir()
    secret = "AstraCS:must-never-be-serialized"  # noqa: S105
    monkeypatch.setenv("ASTRA_DB_APPLICATION_TOKEN", secret)
    metadata = {
        "run_id": "test-run",
        "transport": "Data API",
        "filter_percent": 3,
        "vector_count": 50_000,
        "dimension": 1536,
        "client": {
            "location": "unspecified",
            "region_matched": False,
            "python": "3.12",
            "numpy": "2",
            "pyarrow": "20",
            "platform": "test",
        },
        "repetitions": 1,
        "result_stability": {"threshold": 0.99},
    }
    benchmark.write_json(result_dir / "metadata.json", metadata)
    rows = []
    for filter_percent in [0, 3]:
        for limit in [10, 100]:
            for concurrency in [1, 10, 100]:
                rows.append(
                    {
                        "backend": "Astra DB Serverless",
                        "transport": "Data API",
                        "vector_count": 50_000,
                        "dimension": 1536,
                        "metric": "cosine",
                        "limit": limit,
                        "filter_percent": filter_percent,
                        "requested_concurrency": concurrency,
                        "effective_concurrency": min(concurrency, 50),
                        "request_count": 50,
                        "qps": float(concurrency),
                        "wall_seconds": 1.0,
                        "recall_mean": 0.95,
                        "recall_min": 0.8,
                        "latency_mean_ms": 20.0,
                        "latency_p50_ms": 18.0,
                        "latency_p95_ms": 30.0,
                        "latency_p99_ms": 35.0,
                        "returned_count_min": limit,
                        "returned_count_max": limit,
                        "repetition": 1,
                    },
                )
    benchmark.write_csv(result_dir / "summary.csv", rows)
    args = benchmark.argparse.Namespace(result_dir=result_dir, output_dir=report_dir)
    benchmark.generate_report(args)

    markdown_text = (report_dir / "REPORT.md").read_text()
    portable_text = (report_dir / "artifact.json").read_text()
    portable = json.loads(portable_text)
    assert secret not in markdown_text
    assert secret not in portable_text
    assert "disclosed CQL server limits" not in markdown_text
    assert "disclosed CQL server limits" not in portable_text
    assert "The CQL operating point" not in markdown_text
    assert "The CQL operating point" not in portable_text
    assert portable["surface"] == "report"
    assert portable["manifest"]["blocks"][0]["body"] == "# Astra DB vs MongoDB Vector Search Benchmark"
    assert any(block["type"] == "chart" for block in portable["manifest"]["blocks"])
    assert all("defaultSort" in table for table in portable["manifest"]["tables"])
    assert isinstance(portable["snapshot"]["datasets"]["serial_results"], list)
    assert len(portable["snapshot"]["datasets"]["operating_points"]) == 6
    assert len(portable["snapshot"]["datasets"]["filter_overhead"]) == 6
    assert len(portable["snapshot"]["datasets"]["throughput_comparison"]) == 18
    assert {row["system"] for row in portable["snapshot"]["datasets"]["comparison_basis"]} == {
        "Astra DB",
        "MongoDB",
    }
    assert (report_dir / "charts" / "astra_recall_latency.png").stat().st_size > 0
    assert (report_dir / "charts" / "astra_filtering.png").stat().st_size > 0
    assert (report_dir / "charts" / "astra_concurrency.png").stat().st_size > 0


def test_mongodb_reference_rows_are_typed_and_selectable() -> None:
    rows = benchmark.read_mongodb_estimates(benchmark.DEFAULT_MONGODB_ESTIMATES)
    row = benchmark.mongodb_estimate(
        rows,
        chart="concurrency",
        profile="Scalar quantization",
        limit=10,
        metric="qps",
        concurrency=100,
    )

    assert row["value"] == 679
    assert row["uncertainty"] == 4
    assert row["num_candidates"] == 50


def test_metadata_json_is_parseable_and_has_no_implicit_secret(tmp_path: Path) -> None:
    path = tmp_path / "metadata.json"
    benchmark.write_json(path, {"endpoint_host": "example.apps.astra.datastax.com", "secrets_serialized": False})
    parsed = json.loads(path.read_text())
    assert parsed["secrets_serialized"] is False
    assert "token" not in parsed


def test_summary_csv_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "summary.csv"
    row = {
        "backend": "Astra DB Serverless",
        "transport": "Data API",
        "vector_count": 50_000,
        "dimension": 1536,
        "metric": "cosine",
        "limit": 10,
        "filter_percent": 0,
        "requested_concurrency": 1,
        "effective_concurrency": 1,
        "request_count": 50,
        "qps": 12.5,
        "wall_seconds": 4.0,
        "recall_mean": 0.95,
        "recall_min": 0.9,
        "latency_mean_ms": 80.0,
        "latency_p50_ms": 75.0,
        "latency_p95_ms": 100.0,
        "latency_p99_ms": 120.0,
        "returned_count_min": 10,
        "returned_count_max": 10,
    }
    benchmark.write_csv(path, [row])
    with path.open(newline="") as source:
        assert next(csv.DictReader(source))["qps"] == "12.5"
    assert benchmark.read_summary(path)[0]["vector_count"] == 50_000
