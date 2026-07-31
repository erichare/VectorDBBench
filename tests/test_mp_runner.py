import logging
import random
from types import TracebackType
from typing import Any, Self

import pytest
from click.testing import CliRunner
from pydantic import ValidationError

from vectordb_bench.backend.cases import CaseLabel
from vectordb_bench.backend.clients import DB, EmptyDBCaseConfig
from vectordb_bench.backend.clients.test import cli as test_cli
from vectordb_bench.backend.payload import PayloadProfile
from vectordb_bench.backend.runner import mp_runner
from vectordb_bench.backend.runner.mp_runner import MultiProcessingSearchRunner
from vectordb_bench.backend.task_runner import CaseRunner
from vectordb_bench.cli import cli as common_cli
from vectordb_bench.models import CaseConfig, CaseType, ConcurrencySearchConfig, TaskConfig, TaskStage


class FakeDB:
    name = "FakeDB"

    def supports_payload_profile(self, payload_profile: PayloadProfile) -> bool:
        return payload_profile == PayloadProfile.IDS_ONLY

    def search_embedding(self, query: list[float], k: int = 100, **kwargs) -> list[int]:
        return list(range(k))


class FakeCondition:
    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool:
        return False

    def notify_all(self) -> None:
        pass


class FakeManager:
    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool:
        return False

    def Queue(self) -> object:
        return object()

    def Condition(self) -> FakeCondition:
        return FakeCondition()


class FakeFuture:
    def __init__(self, result: tuple[int, float, list[float]]) -> None:
        self._result = result

    def result(self) -> tuple[int, float, list[float]]:
        return self._result


class FakeExecutor:
    submitted: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def __init__(self, *, max_workers: int, **kwargs: Any) -> None:
        self.max_workers = max_workers

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool:
        return False

    def submit(self, *args: Any, **kwargs: Any) -> FakeFuture:
        self.submitted.append((args, kwargs))
        if self.max_workers == 1:
            return FakeFuture((0, 30.0, [], 0))
        return FakeFuture((5, 30.0, [0.1, 0.2], 1))


def skip_queue_wait(queue: object, size: int) -> None:
    assert queue is not None
    assert size > 0


def test_latency_stats_return_zeros_without_samples():
    assert MultiProcessingSearchRunner._latency_stats([]) == (0.0, 0.0, 0.0)


def test_zero_success_stage_is_recorded_and_sweep_continues(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    runner = MultiProcessingSearchRunner(
        db=FakeDB(),
        test_data=[[0.1]],
        concurrencies=[1, 2],
        duration=30,
    )
    timestamps = iter([0.0, 30.0, 30.0, 60.0])
    monkeypatch.setattr(mp_runner.mp, "Manager", FakeManager)
    monkeypatch.setattr(mp_runner.concurrent.futures, "ProcessPoolExecutor", FakeExecutor)
    monkeypatch.setattr(mp_runner.time, "perf_counter", lambda: next(timestamps))
    monkeypatch.setattr(runner, "_wait_for_queue_fill", skip_queue_wait)

    with caplog.at_level(logging.WARNING):
        result = runner.run()

    assert result == (
        pytest.approx(0.3333),
        [1, 2],
        [0.0, pytest.approx(0.3333)],
        [0.0, pytest.approx(0.2)],
        [0.0, pytest.approx(0.2)],
        [0.0, pytest.approx(0.15)],
    )
    assert "No successful searches at concurrency 1" in caplog.text
    assert runner.request_accounting == [
        {
            "concurrency": 1,
            "attempted_count": 0,
            "successful_count": 0,
            "failed_count": 0,
            "failure_rate": None,
        },
        {
            "concurrency": 2,
            "attempted_count": 12,
            "successful_count": 10,
            "failed_count": 2,
            "failure_rate": pytest.approx(1 / 6),
        },
    ]


def test_seeded_workers_receive_stable_ordered_query_and_tenant_seeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    FakeExecutor.submitted = []
    runner = MultiProcessingSearchRunner(
        db=FakeDB(),
        test_data=[[float(i)] for i in range(20)],
        concurrencies=[3],
        duration=30,
        concurrency_seed=41,
    )
    timestamps = iter([0.0, 30.0])
    monkeypatch.setattr(mp_runner.mp, "Manager", FakeManager)
    monkeypatch.setattr(mp_runner.concurrent.futures, "ProcessPoolExecutor", FakeExecutor)
    monkeypatch.setattr(mp_runner.time, "perf_counter", lambda: next(timestamps))
    monkeypatch.setattr(runner, "_wait_for_queue_fill", skip_queue_wait)

    result = runner.run()

    assert len(result) == 6
    worker_kwargs = [kwargs for _args, kwargs in FakeExecutor.submitted]
    expected_seeds = [41 + 3 * 1_000_003 + ordinal for ordinal in range(3)]
    assert [kwargs["worker_seed"] for kwargs in worker_kwargs] == expected_seeds
    assert [kwargs["start_index"] for kwargs in worker_kwargs] == [
        random.Random(seed).randrange(20) for seed in expected_seeds
    ]


def test_concurrency_seed_config_and_common_cli_are_optional_and_integer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert ConcurrencySearchConfig().concurrency_seed is None
    assert ConcurrencySearchConfig(concurrency_seed=41).model_dump()["concurrency_seed"] == 41
    with pytest.raises(ValidationError):
        ConcurrencySearchConfig(concurrency_seed="not-an-int")

    captured = {}
    monkeypatch.setattr(common_cli.benchmark_runner, "run", lambda tasks, _label: captured.update(task=tasks[0]))
    monkeypatch.setattr(common_cli.benchmark_runner, "has_running", lambda: False)

    result = CliRunner().invoke(test_cli.Test, ["--concurrency-seed", "41"])

    assert result.exit_code == 0, result.output
    assert captured["task"].case_config.concurrency_search_config.concurrency_seed == 41


def test_perf_metric_persists_concurrent_request_accounting(monkeypatch: pytest.MonkeyPatch) -> None:
    accounting = [
        {
            "concurrency": 1,
            "attempted_count": 2,
            "successful_count": 1,
            "failed_count": 1,
            "failure_rate": 0.5,
        }
    ]
    config = TaskConfig(
        db=DB.Test,
        db_config=DB.Test.config_cls(),
        db_case_config=EmptyDBCaseConfig(),
        case_config=CaseConfig(case_id=CaseType.Performance1536D50K),
        stages=[TaskStage.SEARCH_CONCURRENT],
    )
    search_runner = type(
        "SearchRunner",
        (),
        {"request_accounting": accounting, "stop": lambda _self: None},
    )()
    runner = CaseRunner.model_construct(
        config=config,
        ca=type("Case", (), {"label": CaseLabel.Performance})(),
        search_runner=search_runner,
    )
    monkeypatch.setattr(CaseRunner, "_init_search_runners", lambda _self: None)
    monkeypatch.setattr(
        CaseRunner,
        "_conc_search",
        lambda _self: (1.0, [1], [1.0], [0.1], [0.1], [0.1]),
    )

    metric = runner._run_perf_case(drop_old=False)

    assert metric.additional_parameters["concurrent_request_accounting"] == accounting
