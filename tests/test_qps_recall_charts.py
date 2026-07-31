from collections.abc import Sequence
from typing import Any

import matplotlib as mpl
import pytest

from vectordb_bench.frontend.components.qps_recall import charts


class ChartSink:
    def plotly_chart(self, figure: Any, **kwargs: object) -> None:
        self.figure = figure
        self.kwargs = kwargs


def _rgb(color: Sequence[float]) -> str:
    return f"rgb({int(color[0] * 255)}, {int(color[1] * 255)}, {int(color[2] * 255)})"


def test_drawlinechart_uses_discrete_tab10_colors_without_legacy_cm_cmap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def removed_get_cmap(*_args: object, **_kwargs: object) -> None:
        raise AttributeError("removed pyplot cmap shim")

    data = [
        {"db_name": "alpha", "recall": 0.91, "qps": 100},
        {"db_name": "beta", "recall": 0.92, "qps": 200},
        {"db_name": "gamma", "recall": 0.93, "qps": 300},
    ]
    sink = ChartSink()
    monkeypatch.setattr(mpl.cm, "get_cmap", removed_get_cmap, raising=False)

    charts.drawlinechart(sink, data, metric="qps", key="qps-recall")

    expected_colors = {_rgb(mpl.colormaps["tab10"].resampled(len(data))(index)) for index in range(len(data))}
    line_colors = {trace.line.color for trace in sink.figure.data}
    assert line_colors == expected_colors
    assert sink.kwargs == {"width": "stretch", "key": "qps-recall"}
