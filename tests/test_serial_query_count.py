import pytest
from click.testing import CliRunner
from pydantic import ValidationError

from vectordb_bench.backend.clients import DB, EmptyDBCaseConfig
from vectordb_bench.backend.clients.test import cli as test_cli
from vectordb_bench.backend.task_runner import CaseRunner
from vectordb_bench.cli import cli as common_cli
from vectordb_bench.models import CaseConfig, CaseType, ConcurrencySearchConfig, TaskConfig


def _task(serial_query_count: int | None = None) -> TaskConfig:
    return TaskConfig(
        db=DB.Test,
        db_config=DB.Test.config_cls(),
        db_case_config=EmptyDBCaseConfig(),
        case_config=CaseConfig(
            case_id=CaseType.Performance1536D50K,
            concurrency_search_config=ConcurrencySearchConfig(serial_query_count=serial_query_count),
        ),
    )


def test_common_cli_exposes_serial_query_count() -> None:
    result = CliRunner().invoke(test_cli.Test, ["--help"])

    assert result.exit_code == 0, result.output
    assert "--serial-query-count INTEGER RANGE" in result.output


def test_common_cli_propagates_serial_query_count(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = {}

    def fake_run(tasks: list[TaskConfig], task_label: str) -> None:
        captured["task"] = tasks[0]
        captured["task_label"] = task_label

    monkeypatch.setattr(common_cli.benchmark_runner, "run", fake_run)
    monkeypatch.setattr(common_cli.benchmark_runner, "has_running", lambda: False)

    result = CliRunner().invoke(test_cli.Test, ["--serial-query-count", "50"])

    assert result.exit_code == 0, result.output
    assert captured["task"].case_config.concurrency_search_config.serial_query_count == 50


def test_common_cli_rejects_non_positive_serial_query_count() -> None:
    result = CliRunner().invoke(test_cli.Test, ["--serial-query-count", "0"])

    assert result.exit_code != 0
    assert "x>=1" in result.output


def test_concurrency_search_config_rejects_non_positive_serial_query_count() -> None:
    with pytest.raises(ValidationError):
        ConcurrencySearchConfig(serial_query_count=0)


def test_case_runner_bounds_serial_queries_and_ground_truth() -> None:
    runner = CaseRunner.model_construct(config=_task(serial_query_count=2))
    test_data = [[0.1], [0.2], [0.3]]
    ground_truth = [[1], [2], [3]]

    bounded_test_data, bounded_ground_truth = runner._bounded_serial_data(test_data, ground_truth)

    assert bounded_test_data == [[0.1], [0.2]]
    assert bounded_ground_truth == [[1], [2]]


def test_case_runner_preserves_all_serial_queries_by_default() -> None:
    runner = CaseRunner.model_construct(config=_task())
    test_data = [[0.1], [0.2], [0.3]]
    ground_truth = [[1], [2], [3]]

    bounded_test_data, bounded_ground_truth = runner._bounded_serial_data(test_data, ground_truth)

    assert bounded_test_data is test_data
    assert bounded_ground_truth is ground_truth
