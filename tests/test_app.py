"""Interaction tests for the Streamlit queue dashboard."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


@pytest.fixture(autouse=True)
def _use_local_simulation_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep AppTest runs independent of a developer's QUEUE_API_URL setting."""

    monkeypatch.delenv("QUEUE_API_URL", raising=False)


TABLE_COLUMNS = [
    "窗口数 c",
    "平均等待 [95% CI] (分钟)",
    "最长等待 (分钟)",
    "利用率 [95% CI]",
    "超时概率 [95% CI]",
    "状态",
]


def _fresh_app() -> AppTest:
    app = AppTest.from_file(str(APP_PATH), default_timeout=120).run()
    assert not app.exception, [item.value for item in app.exception]
    return app


def _status_map(app: AppTest) -> dict[int, str]:
    table = app.dataframe[0].value
    return {int(row["窗口数 c"]): str(row["状态"]) for _, row in table.iterrows()}


def _has_markdown(app: AppTest, text: str) -> bool:
    return any(text in element.value for element in app.markdown)


def test_default_scenario_renders_recommendation() -> None:
    app = _fresh_app()
    assert not app.error
    assert not app.warning
    assert len(app.dataframe) == 1
    assert len(app.download_button) == 1
    assert app.select_slider(key="current_windows").value == 4
    assert app.select_slider(key="target_probability").value == pytest.approx(0.10)
    assert app.number_input(key="arrival_rate").value == pytest.approx(1.2)
    assert app.number_input(key="replications").value == 200
    assert app.number_input(key="warmup").value == 120
    assert app.number_input(key="duration").value == 360

    table = app.dataframe[0].value
    assert list(table.columns) == TABLE_COLUMNS
    assert len(table) == 8
    statuses = _status_map(app)
    assert statuses[4] == "推荐·当前"
    assert statuses[3] == "未达标"
    assert statuses[1] == "不稳定"
    assert statuses[5] == "达标"
    assert _has_markdown(app, "建议至少开放 4 个窗口")
    assert _has_markdown(app, "当前选择 c = 4 · 与建议一致")


def test_target_probability_updates_recommendation_without_simulation_bug() -> None:
    app = _fresh_app()
    app.select_slider(key="target_probability").set_value(0.15).run()
    assert not app.exception
    assert not app.error
    statuses = _status_map(app)
    assert statuses[3] == "推荐"
    assert statuses[4] == "当前·达标"
    assert _has_markdown(app, "建议至少开放 3 个窗口")


def test_current_window_choice_updates_metrics_and_status() -> None:
    app = _fresh_app()
    app.select_slider(key="current_windows").set_value(3).run()
    assert not app.exception
    assert not app.error
    statuses = _status_map(app)
    assert statuses[3] == "当前·未达标"
    assert statuses[4] == "推荐"
    assert _has_markdown(app, "当前 c = 3 未达到目标")


def test_unstable_current_window_shows_explicit_warning() -> None:
    app = _fresh_app()
    app.select_slider(key="current_windows").set_value(2).run()
    assert not app.exception
    assert app.warning
    assert any("系统稳态不存在" in warning.value for warning in app.warning)
    assert _status_map(app)[2] == "当前·不稳定"


def test_custom_arrival_rate_resimulates_and_changes_recommendation() -> None:
    app = _fresh_app()
    before = app.dataframe[0].value.copy()
    app.number_input(key="arrival_rate").set_value(0.6).run()
    assert not app.exception
    assert not app.error
    after = app.dataframe[0].value
    assert not before.equals(after)
    assert _status_map(app)[1] == "不稳定"
    assert _status_map(app)[2] == "推荐"
    assert _has_markdown(app, "建议至少开放 2 个窗口")


def test_reset_restores_default_parameters() -> None:
    app = _fresh_app()
    app.select_slider(key="target_probability").set_value(0.15)
    app.select_slider(key="current_windows").set_value(3)
    app.number_input(key="arrival_rate").set_value(0.6)
    app.run()
    assert app.number_input(key="arrival_rate").value == pytest.approx(0.6)

    app.button(key="reset_defaults").click().run()
    assert not app.exception
    assert not app.error
    assert app.number_input(key="arrival_rate").value == pytest.approx(1.2)
    assert app.select_slider(key="current_windows").value == 4
    assert app.select_slider(key="target_probability").value == pytest.approx(0.10)
    assert _has_markdown(app, "建议至少开放 4 个窗口")


def test_invalid_warmup_interval_is_shown_as_error() -> None:
    app = _fresh_app()
    app.number_input(key="duration").set_value(30)
    app.number_input(key="warmup").set_value(30)
    app.run()
    assert not app.exception
    assert app.error
    assert "预热时长必须小于仿真时长" in app.error[0].value
    assert len(app.dataframe) == 0


def test_expected_arrival_guard_is_shown_as_error() -> None:
    app = _fresh_app()
    app.number_input(key="arrival_rate").set_value(5.0)
    app.number_input(key="duration").set_value(480)
    app.number_input(key="replications").set_value(200)
    app.run()
    assert not app.exception
    assert app.error
    assert "超过当前实验上限" in app.error[0].value
    assert len(app.dataframe) == 0


def test_download_payload_has_stable_column_and_target_columns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, tuple[object, str | None]] = {}
    original_download_button = st.download_button

    def capture_download_button(label: str, *args: object, **kwargs: object) -> object:
        captured[label] = (kwargs.get("data"), kwargs.get("file_name"))
        return original_download_button(label, *args, **kwargs)

    monkeypatch.setattr(st, "download_button", capture_download_button)
    app = _fresh_app()
    assert not app.exception
    assert list(captured) == ["下载窗口对比 CSV"]
    data, file_name = captured["下载窗口对比 CSV"]
    assert file_name == "window_comparison.csv"
    table = pd.read_csv(io.BytesIO(data), encoding="utf-8-sig")  # type: ignore[arg-type]
    assert list(table.columns) == [
        "windows",
        "n_simulated",
        "n_observed",
        "n_over",
        "avg_wait",
        "avg_wait_ci_lower",
        "avg_wait_ci_upper",
        "max_wait",
        "utilization",
        "utilization_ci_lower",
        "utilization_ci_upper",
        "p_wait_over",
        "p_wait_over_ci_lower",
        "p_wait_over_ci_upper",
        "avg_system_time",
        "theory_stable",
        "theory_rho",
        "theory_avg_wait",
        "theory_utilization",
        "theory_p_wait_over",
        "meets_target",
        "recommended",
    ]
    assert len(table) == 8
    assert table["windows"].tolist() == list(range(1, 9))
    assert table.loc[table["windows"] == 4, "recommended"].iloc[0] == True  # noqa: E712
    assert table.loc[table["windows"] == 3, "recommended"].iloc[0] == False  # noqa: E712
