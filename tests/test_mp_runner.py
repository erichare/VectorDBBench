import logging
from types import TracebackType
from typing import Any, Self

import pytest

from vectordb_bench.backend.payload import PayloadProfile
from vectordb_bench.backend.runner import mp_runner
from vectordb_bench.backend.runner.mp_runner import MultiProcessingSearchRunner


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
        if self.max_workers == 1:
            return FakeFuture((0, 30.0, []))
        return FakeFuture((5, 30.0, [0.1, 0.2]))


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
