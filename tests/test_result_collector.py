import json
from pathlib import Path

import pytest
from pydantic import SecretStr

from vectordb_bench.backend import result_collector
from vectordb_bench.backend.clients import DB
from vectordb_bench.backend.clients.api import MetricType
from vectordb_bench.backend.clients.astra_db_cql.config import (
    AstraDBCQLConfig,
    AstraDBCQLIndexConfig,
)
from vectordb_bench.backend.result_collector import ResultCollector
from vectordb_bench.metric import Metric
from vectordb_bench.models import CaseConfig, CaseResult, CaseType, TaskConfig, TestResult

SECRET = "astra-token-that-must-not-appear"  # noqa: S105


def _case(*, bundle: Path, k: int = 100, qps: float = 1.0) -> CaseResult:
    return CaseResult(
        metrics=Metric(qps=qps),
        task_config=TaskConfig(
            db=DB.AstraDBCQL,
            db_config=AstraDBCQLConfig(
                token=SecretStr(SECRET),
                secure_connect_bundle=bundle,
            ),
            db_case_config=AstraDBCQLIndexConfig(metric_type=MetricType.COSINE),
            case_config=CaseConfig(case_id=CaseType.Performance1536D50K, k=k),
        ),
    )


def _write_result(path: Path, *, run_id: str, cases: list[CaseResult]) -> None:
    payload = TestResult(run_id=run_id, task_label="standard", results=cases).model_dump(
        mode="json",
        serialize_as_any=True,
    )
    # Exercise error hygiene against an input file that contains a real credential,
    # rather than TestResult's normal redacted output representation.
    for case in payload["results"]:
        case["task_config"]["db_config"]["token"] = SECRET
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_collect_remains_permissive_by_default(tmp_path: Path) -> None:
    bundle = tmp_path / "secure-connect.zip"
    _write_result(tmp_path / "result_first.json", run_id="same-run", cases=[_case(bundle=bundle, qps=1)])
    _write_result(tmp_path / "result_second.json", run_id="same-run", cases=[_case(bundle=bundle, qps=1)])

    collected = ResultCollector.collect(tmp_path)

    assert len(collected) == 1
    assert [case.metrics.qps for case in collected[0].results] == [1, 1]


def test_collect_error_policy_reports_both_duplicate_locations_without_secrets(tmp_path: Path) -> None:
    bundle = tmp_path / "secure-connect.zip"
    first = tmp_path / "result_first.json"
    second = tmp_path / "nested" / "result_second.json"
    second.parent.mkdir()
    _write_result(
        first,
        run_id="same-run",
        cases=[_case(bundle=bundle, k=10), _case(bundle=bundle, k=100, qps=1)],
    )
    _write_result(second, run_id="same-run", cases=[_case(bundle=bundle, k=100, qps=1)])

    with pytest.raises(result_collector.DuplicateResultError) as exc_info:
        ResultCollector.collect(tmp_path, duplicate_policy="error")

    message = str(exc_info.value)
    assert f"{first} (case index 1)" in message
    assert f"{second} (case index 0)" in message
    assert SECRET not in message


def test_collect_duplicate_identity_includes_run_id(tmp_path: Path) -> None:
    bundle = tmp_path / "secure-connect.zip"
    _write_result(tmp_path / "result_repeat_a.json", run_id="repeat-a", cases=[_case(bundle=bundle)])
    _write_result(tmp_path / "result_repeat_b.json", run_id="repeat-b", cases=[_case(bundle=bundle)])

    collected = ResultCollector.collect(tmp_path, group_by="db", duplicate_policy="error")

    assert len(collected) == 1
    assert len(collected[0].results) == 2


def test_collect_strict_mode_keeps_distinct_measurements_from_the_same_run(tmp_path: Path) -> None:
    bundle = tmp_path / "secure-connect.zip"
    _write_result(tmp_path / "result_first.json", run_id="same-run", cases=[_case(bundle=bundle, qps=1)])
    _write_result(tmp_path / "result_second.json", run_id="same-run", cases=[_case(bundle=bundle, qps=2)])

    collected = ResultCollector.collect(tmp_path, duplicate_policy="error")

    assert [case.metrics.qps for case in collected[0].results] == [1, 2]


def test_merge_by_db_threads_strict_duplicate_policy(tmp_path: Path) -> None:
    bundle = tmp_path / "secure-connect.zip"
    case = _case(bundle=bundle)
    _write_result(tmp_path / "result_first.json", run_id="same-run", cases=[case])
    _write_result(tmp_path / "result_second.json", run_id="same-run", cases=[case])

    with pytest.raises(result_collector.DuplicateResultError):
        ResultCollector.merge_by_db(tmp_path, dry_run=True, duplicate_policy="error")


def test_legacy_result_without_request_accounting_round_trips_as_unavailable(
    tmp_path: Path,
) -> None:
    bundle = tmp_path / "secure-connect.zip"
    result_path = tmp_path / "result_legacy.json"
    _write_result(result_path, run_id="legacy-run", cases=[_case(bundle=bundle)])
    payload = json.loads(result_path.read_text(encoding="utf-8"))
    legacy_metrics = payload["results"][0]["metrics"]
    assert "concurrent_request_accounting" not in legacy_metrics["additional_parameters"]

    restored = TestResult.read_file(result_path, trans_unit=False)
    restored_metrics = restored.results[0].metrics
    assert restored_metrics.additional_parameters.get("concurrent_request_accounting") is None

    round_trip = restored.model_dump(mode="json", serialize_as_any=True)
    round_trip_metrics = round_trip["results"][0]["metrics"]
    assert "concurrent_request_accounting" not in round_trip_metrics["additional_parameters"]

    collected = ResultCollector.collect(tmp_path)
    collected_metrics = collected[0].results[0].metrics
    assert collected_metrics.additional_parameters.get("concurrent_request_accounting") is None
