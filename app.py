"""Streamlit dashboard for the M/M/c window queue simulator.

Run locally with:

    streamlit run app.py
"""

from __future__ import annotations

import html
import math
import os
from pathlib import Path

import httpx
import pandas as pd
import streamlit as st

from queue_lab import (
    DEFAULT_CONFIG,
    DEFAULT_CURRENT_WINDOWS,
    DEFAULT_TARGET_PROBABILITY,
    DEFAULT_WINDOW_COUNTS,
    MAX_EXPECTED_ARRIVALS,
    TARGET_PROBABILITY_OPTIONS,
    SimulationConfig,
    Timeline,
    add_target_columns,
    run_window_study,
    simulate_once,
)
from queue_lab.plotting import (
    SIM_COLOR,
    TARGET_COLOR,
    THEORY_COLOR,
    timeout_probability_figure,
    timeline_figure,
    wait_comparison_figure,
)

ROOT = Path(__file__).resolve().parent
API_BASE_URL = os.getenv("QUEUE_API_URL", "").rstrip("/")
PLOT_CONFIG = {
    "displaylogo": False,
    "responsive": True,
    "modeBarButtonsToRemove": ["lasso2d", "select2d"],
}

DEFAULT_STATE = {
    "arrival_rate": DEFAULT_CONFIG.arrival_rate,
    "mean_service_time": DEFAULT_CONFIG.mean_service_time,
    "current_windows": DEFAULT_CURRENT_WINDOWS,
    "target_probability": DEFAULT_TARGET_PROBABILITY,
    "threshold": DEFAULT_CONFIG.threshold,
    "duration": DEFAULT_CONFIG.duration,
    "warmup": DEFAULT_CONFIG.warmup,
    "replications": DEFAULT_CONFIG.replications,
    "base_seed": DEFAULT_CONFIG.base_seed,
}

WINDOW_OPTIONS = tuple(range(1, 9))


# ---------------------------------------------------------------------------
# Formatting and small HTML helpers
# ---------------------------------------------------------------------------
def _fmt_minutes(value: float) -> str:
    if value is None or not math.isfinite(value):
        return "—"
    if value == 0:
        return "0"
    if value < 0.01:
        return f"{value:.4f}"
    if value < 1:
        return f"{value:.3f}"
    if value < 100:
        return f"{value:.2f}"
    return f"{value:,.1f}"


def _fmt_percent(value: float) -> str:
    if value is None or not math.isfinite(value):
        return "—"
    percent = value * 100.0
    if percent == 0:
        return "0.00%"
    if percent < 0.001:
        return f"{percent:.2e}%"
    if percent < 0.1:
        return f"{percent:.4f}%"
    if percent < 10:
        return f"{percent:.2f}%"
    return f"{percent:.1f}%"


def _fmt_probability_short(value: float) -> str:
    """Probability for display without implying precision for rare events."""

    if value is None or not math.isfinite(value):
        return "—"
    if value == 0:
        return "0.00%"
    if value < 0.001:
        return f"约 {value * 100.0:.2f}%"
    return _fmt_percent(value)


def _fmt_ci_minutes(lower: float, upper: float) -> str:
    if not (math.isfinite(lower) and math.isfinite(upper)):
        return "95% CI 不可用（重复次数不足）"
    return f"95% CI [{_fmt_minutes(lower)}, {_fmt_minutes(upper)}] 分钟"


def _fmt_ci_percent(lower: float, upper: float) -> str:
    if not (math.isfinite(lower) and math.isfinite(upper)):
        return "95% CI 不可用（重复次数不足）"
    return f"95% CI [{_fmt_percent(lower)}, {_fmt_percent(upper)}]"


def _csv_bytes(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False, float_format="%.16g").encode("utf-8-sig")


def _stat_card(
    label: str,
    value: str,
    sub: str,
    *,
    unit: str | None = None,
    dot_color: str | None = None,
) -> str:
    dot = (
        f'<span class="dot" style="background:{dot_color}"></span>'
        if dot_color
        else ""
    )
    unit_html = f'<span class="stat-unit">{html.escape(unit)}</span>' if unit else ""
    return (
        '<div class="stat-card">'
        f'<div class="stat-label">{dot}{html.escape(label)}</div>'
        f'<div class="stat-value">{html.escape(value)}{unit_html}</div>'
        f'<div class="stat-sub">{html.escape(sub)}</div>'
        "</div>"
    )


def _section_header(number: str, title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="section-head">
          <div class="section-num">{html.escape(number)}</div>
          <div>
            <h2>{html.escape(title)}</h2>
            <p>{html.escape(subtitle)}</p>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# State and cached simulation entry points
# ---------------------------------------------------------------------------
def _reset_defaults() -> None:
    for key, value in DEFAULT_STATE.items():
        st.session_state[key] = value


def _init_state() -> None:
    for key, value in DEFAULT_STATE.items():
        if key not in st.session_state:
            st.session_state[key] = value


@st.cache_data(show_spinner="正在运行 SimPy 仿真...")
def _cached_window_summary(
    arrival_rate: float,
    mean_service_time: float,
    duration: float,
    warmup: float,
    threshold: float,
    replications: int,
    base_seed: int,
    window_counts: tuple[int, ...],
    target_probability: float,
) -> tuple[pd.DataFrame, int | None]:
    if API_BASE_URL:
        payload = {
            "arrival_rate": arrival_rate,
            "mean_service_time": mean_service_time,
            "duration": duration,
            "warmup": warmup,
            "threshold": threshold,
            "replications": replications,
            "base_seed": base_seed,
            "window_counts": list(window_counts),
            "target_probability": target_probability,
        }
        try:
            response = httpx.post(
                f"{API_BASE_URL}/simulate",
                json=payload,
                timeout=180.0,
            )
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise RuntimeError(
                f"仿真接口返回 {exc.response.status_code}: {exc.response.text}"
            ) from exc
        except httpx.HTTPError as exc:
            raise RuntimeError(f"无法连接仿真接口：{exc}") from exc

        data = response.json()
        return pd.DataFrame(data["results"]), data["recommended_windows"]

    # 未设置 QUEUE_API_URL 时保持原样，确保原有 AppTest 可独立运行。
    config = SimulationConfig(
        arrival_rate=arrival_rate,
        mean_service_time=mean_service_time,
        duration=duration,
        warmup=warmup,
        threshold=threshold,
        replications=replications,
        base_seed=base_seed,
    )
    study = run_window_study(config, window_counts)
    return add_target_columns(study.summary, target_probability)


@st.cache_data(show_spinner=False)
def _cached_timeline(
    arrival_rate: float,
    mean_service_time: float,
    duration: float,
    warmup: float,
    threshold: float,
    replications: int,
    base_seed: int,
    windows: int,
) -> Timeline:
    config = SimulationConfig(
        arrival_rate=arrival_rate,
        mean_service_time=mean_service_time,
        duration=duration,
        warmup=warmup,
        threshold=threshold,
        replications=replications,
        base_seed=base_seed,
    )
    result = simulate_once(config, windows, config.base_seed, record_timeline=True)
    if result.timeline is None:  # pragma: no cover - record_timeline is True
        raise RuntimeError("仿真未生成排队过程数据。")
    return result.timeline


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
def _render_sidebar() -> None:
    with st.sidebar:
        st.markdown(
            """
            <div class="side-brand">
              <div class="side-logo">Q</div>
              <div>
                <div class="side-title">QUEUE LAB</div>
                <div class="side-sub">M/M/c · 离散事件仿真</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="side-label">Arrival &amp; service</div>', unsafe_allow_html=True)
        st.number_input(
            "平均到达率 λ（人/分钟）",
            min_value=0.05,
            max_value=5.0,
            step=0.05,
            format="%.2f",
            key="arrival_rate",
            help="泊松到达过程的平均到达率，例如 1.2 表示平均每分钟到达 1.2 人。",
        )
        st.number_input(
            "平均服务时间（分钟/人）",
            min_value=0.25,
            max_value=10.0,
            step=0.25,
            format="%.2f",
            key="mean_service_time",
            help="每个窗口对一位顾客的平均服务时间；对应单窗口服务率 μ = 1 / 平均服务时间。",
        )

        st.markdown('<div class="side-label">Windows</div>', unsafe_allow_html=True)
        st.select_slider(
            "当前开放窗口数 c",
            options=WINDOW_OPTIONS,
            format_func=lambda value: f"{value} 个窗口",
            key="current_windows",
            help="界面上方的指标和排队过程图对应当前窗口数；下方比较表始终比较 1 到 8 个窗口。",
        )

        st.markdown('<div class="side-label">Target &amp; simulation</div>', unsafe_allow_html=True)
        st.select_slider(
            "目标超时概率",
            options=TARGET_PROBABILITY_OPTIONS,
            format_func=lambda value: f"{value:.0%}",
            key="target_probability",
            help="配置建议要求：等待超过阈值的顾客比例不高于该目标，并且系统稳定（ρ < 1）。",
        )
        st.number_input(
            "超时阈值（分钟）",
            min_value=0.5,
            max_value=30.0,
            step=0.5,
            format="%.1f",
            key="threshold",
            help="用于计算 P(等待时间 > 阈值) 的等待时间门槛，默认是 5 分钟。",
        )

        col_duration, col_warmup = st.columns(2)
        with col_duration:
            st.number_input(
                "仿真时长(分)",
                min_value=30,
                max_value=480,
                step=30,
                format="%d",
                key="duration",
                help="仿真总时长（分钟），包含预热期。",
            )
        with col_warmup:
            st.number_input(
                "预热时长(分)",
                min_value=0,
                max_value=240,
                step=10,
                format="%d",
                key="warmup",
                help="预热期（分钟）。预热期内到达的顾客不计入等待统计，但系统从空开始运行时的状态会影响之后。",
            )

        col_reps, col_seed = st.columns(2)
        with col_reps:
            st.number_input(
                "重复次数",
                min_value=10,
                max_value=200,
                step=10,
                format="%d",
                key="replications",
                help="每一组窗口数独立重复仿真的次数；次数越多，均值越稳定。",
            )
        with col_seed:
            st.number_input(
                "随机种子",
                min_value=0,
                max_value=999_999,
                step=1,
                format="%d",
                key="base_seed",
                help="首次重复使用该种子，第 r 次重复使用 种子 + r；同一批重复在所有窗口数之间共用。",
            )

        st.button(
            "恢复默认参数",
            key="reset_defaults",
            on_click=_reset_defaults,
            width="stretch",
        )

        st.markdown(
            """
            <div class="side-note">
              M/M/c 假设：顾客按泊松过程到达，每个窗口的服务时间服从指数分布，
              c 个窗口共用一条先到先服务的队列。改变窗口数后，比较区会给出下一组结果。
            </div>
            <div class="side-foot">
              所有模拟在本地完成<br>
              SimPy 事件仿真 · NumPy 随机数 · 固定随机种子可复现
            </div>
            """,
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Main page sections
# ---------------------------------------------------------------------------
def _render_hero() -> None:
    st.markdown(
        """
        <div class="hero">
          <div class="hero-top">
            <div class="eyebrow">QUEUEING LAB · DISCRETE-EVENT SIMULATION</div>
            <div class="hero-tech">SimPy · NumPy · pandas · Plotly · Streamlit</div>
          </div>
          <h1>窗口排队模拟器</h1>
          <p>
            给定顾客到达率、平均服务时间和开放窗口数，用 SimPy 模拟“到达 → 排队 → 接受服务 → 离开”的过程。
            比较不同窗口配置下的平均等待、最长等待、窗口利用率和超时概率，再对照 M/M/c（Erlang C）理论值。
          </p>
          <div class="hero-pills">
            <span>M/M/c 排队模型</span>
            <span>多次重复与 95% 置信区间</span>
            <span>服务达标配置建议</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_scenario_strip(config: SimulationConfig, current_windows: int, target_probability: float) -> None:
    mu = config.service_rate
    items = [
        ("平均到达率 λ", f"{config.arrival_rate:.2f} 人/分钟"),
        ("平均服务时间", f"{config.mean_service_time:.2f} 分钟/人（μ = {mu:.2f}）"),
        ("当前窗口数 c", f"{current_windows} 个 · {config.replications} 次 × {config.duration:.0f} 分钟"),
        (
            "达标标准",
            f"P(等待 > {config.threshold:g} 分钟) ≤ {target_probability:.0%}",
        ),
    ]
    cells = "".join(
        f'<div class="problem-item"><span class="problem-label">{html.escape(label)}</span>'
        f'<span class="problem-value">{html.escape(value)}</span></div>'
        for label, value in items
    )
    st.markdown(f'<div class="problem-strip">{cells}</div>', unsafe_allow_html=True)


def _render_current_metrics(
    current: pd.Series,
    config: SimulationConfig,
    target_probability: float,
) -> None:
    stable = bool(current["theory_stable"])
    p_wait_over = float(current["p_wait_over"])
    n_observed = int(current["n_observed"])
    n_over = int(current["n_over"])

    if not math.isfinite(p_wait_over):
        timeout_status = "没有观测到顾客到达"
        timeout_dot = "#94A3B8"
        timeout_ci_text = ""
    elif not stable:
        timeout_status = "系统不稳定"
        timeout_dot = TARGET_COLOR
        timeout_ci_text = _fmt_ci_percent(
            float(current["p_wait_over_ci_lower"]),
            float(current["p_wait_over_ci_upper"]),
        )
    elif p_wait_over <= target_probability:
        timeout_status = "达标"
        timeout_dot = SIM_COLOR
        timeout_ci_text = _fmt_ci_percent(
            float(current["p_wait_over_ci_lower"]),
            float(current["p_wait_over_ci_upper"]),
        )
    else:
        timeout_status = "未达标"
        timeout_dot = TARGET_COLOR
        timeout_ci_text = _fmt_ci_percent(
            float(current["p_wait_over_ci_lower"]),
            float(current["p_wait_over_ci_upper"]),
        )

    if n_over == 0 and math.isfinite(p_wait_over):
        timeout_ci_text = f"0 次超时；95% 上界 {_fmt_percent(float(current['p_wait_over_ci_upper']))}"

    avg_wait = float(current["avg_wait"])
    max_wait = float(current["max_wait"])
    utilization = float(current["utilization"])

    cards = [
        _stat_card(
            "平均等待",
            _fmt_minutes(avg_wait),
            _fmt_ci_minutes(
                float(current["avg_wait_ci_lower"]),
                float(current["avg_wait_ci_upper"]),
            ),
            unit="分钟" if math.isfinite(avg_wait) else None,
            dot_color=SIM_COLOR,
        ),
        _stat_card(
            "最长等待",
            _fmt_minutes(max_wait),
            f"本批 {config.replications} 次重复中的最大值",
            unit="分钟" if math.isfinite(max_wait) else None,
            dot_color="#5B7C99",
        ),
        _stat_card(
            "窗口利用率",
            _fmt_percent(utilization),
            _fmt_ci_percent(
                float(current["utilization_ci_lower"]),
                float(current["utilization_ci_upper"]),
            ),
            dot_color=THEORY_COLOR,
        ),
        _stat_card(
            "超时概率",
            _fmt_probability_short(p_wait_over),
            f"等待 > {config.threshold:g} 分钟 · {timeout_status} · {timeout_ci_text}",
            dot_color=timeout_dot,
        ),
        _stat_card(
            "系统负载 ρ",
            f"{float(current['theory_rho']):.2f}",
            "λ / (cμ) · 稳定" if stable else "λ / (cμ) · 不稳定（≥1）",
            dot_color=SIM_COLOR if stable else TARGET_COLOR,
        ),
    ]
    st.markdown('<div class="stats-grid">' + "".join(cards) + "</div>", unsafe_allow_html=True)

    if n_observed == 0:
        st.warning(
            "当前配置的观测时段内没有顾客到达，等待、最长等待和超时概率没有样本；"
            "可以延长仿真时长、降低预热时长或提高到达率。"
        )
    if not stable:
        capacity = config.service_rate * int(current["windows"])
        st.warning(
            f"当前 c={int(current['windows'])} 个窗口时，ρ = λ/(cμ) = {float(current['theory_rho']):.2f} ≥ 1，"
            f"窗口总服务能力 cμ = {capacity:.2f} 人/分钟，已不高于到达率 λ = {config.arrival_rate:.2f} 人/分钟。"
            "系统稳态不存在，下面的有限时域仿真结果只能作为排队积压的示意，长期平均等待会继续增长。"
        )


def _recommendation_html(
    marked: pd.DataFrame,
    recommended: int | None,
    current_windows: int,
    config: SimulationConfig,
    target_probability: float,
) -> str:
    if recommended is None:
        return f"""
        <div class="recommend-card recommend-warn">
          <div class="recommend-kicker">本场景配置建议 · 目标 P(等待 &gt; {config.threshold:g} 分钟) ≤ {target_probability:.0%}</div>
          <div class="recommend-title">当前比较范围内没有达标配置</div>
          <p class="recommend-text">
            在本组 M/M/c 假设与当前仿真参数下，1–8 个窗口中没有配置同时满足系统稳定（ρ &lt; 1）
            和超时概率不超过 {target_probability:.0%} 的要求。可以提高比较的窗口上限、降低到达率或服务时间，
            也可以适当放宽目标概率。
          </p>
          <div class="recommend-tags">
            <span>当前选择：c = {current_windows}</span>
            <span>建议：优先减少排队瓶颈</span>
          </div>
          <div class="recommend-foot">
            仅在本组 M/M/c 假设、目标概率和仿真参数下成立，不是对真实场所的服务承诺。
          </div>
        </div>
        """

    rec = marked[marked["windows"] == recommended].iloc[0]
    current = marked[marked["windows"] == current_windows].iloc[0]

    current_label = (
        f"当前选择 c = {current_windows} · 与建议一致"
        if recommended == current_windows
        else f"当前选择 c = {current_windows}"
    )
    tags = [current_label]

    previous = marked[marked["windows"] == recommended - 1]
    if not previous.empty:
        prev = previous.iloc[0]
        if not bool(prev["theory_stable"]):
            tags.append(
                f"少开 1 个窗口（c = {int(prev['windows'])}）时 ρ = {float(prev['theory_rho']):.2f}，系统不稳定"
            )
        elif float(prev["p_wait_over"]) > target_probability:
            tags.append(
                f"少开 1 个窗口（c = {int(prev['windows'])}）时超时概率约 {_fmt_probability_short(float(prev['p_wait_over']))}，未达标"
            )

    following = marked[marked["windows"] == recommended + 1]
    if not following.empty:
        nxt = following.iloc[0]
        tags.append(
            f"多开 1 个窗口（c = {int(nxt['windows'])}）会把超时概率降到 {_fmt_probability_short(float(nxt['p_wait_over']))}，"
            f"但利用率从 {_fmt_percent(float(rec['utilization']))} 降到 {_fmt_percent(float(nxt['utilization']))}"
        )

    if recommended != current_windows:
        if not bool(current["theory_stable"]):
            tags.append(f"当前 c = {current_windows} 不稳定，等待指标只适合观察趋势")
        elif float(current["p_wait_over"]) <= target_probability:
            tags.append(f"当前 c = {current_windows} 已达到目标，但建议值更小")
        else:
            tags.append(f"当前 c = {current_windows} 未达到目标")

    tag_html = "".join(f"<span>{html.escape(tag)}</span>" for tag in tags)
    return f"""
    <div class="recommend-card">
      <div class="recommend-kicker">本场景配置建议 · 目标 P(等待 &gt; {config.threshold:g} 分钟) ≤ {target_probability:.0%}</div>
      <div class="recommend-title">建议至少开放 {recommended} 个窗口</div>
      <p class="recommend-text">
        在本组 M/M/c 假设与当前仿真参数下，满足“系统稳定（ρ &lt; 1）且超时概率不超过目标”的
        1–8 个窗口中最小配置是 <strong>c = {recommended}</strong>。本次仿真点估计：超时概率约
        {_fmt_probability_short(float(rec['p_wait_over']))}，平均等待约
        {_fmt_minutes(float(rec['avg_wait']))} 分钟，窗口利用率约
        {_fmt_percent(float(rec['utilization']))}。
      </p>
      <div class="recommend-tags">{tag_html}</div>
      <div class="recommend-foot">
        仅在本组 M/M/c 假设、目标概率和仿真参数下成立，不是对真实场所的服务承诺。
        依据仿真点估计；95% CI 与逐次数据见 CSV。
      </div>
    </div>
    """


def _comparison_table(
    marked: pd.DataFrame,
    current_windows: int,
) -> pd.DataFrame:
    rows: list[dict[str, str | int]] = []
    for _, row in marked.sort_values("windows").iterrows():
        is_current = int(row["windows"]) == current_windows
        if not bool(row["theory_stable"]):
            state = "不稳定"
        elif not math.isfinite(float(row["p_wait_over"])):
            state = "无样本"
        elif bool(row["meets_target"]):
            state = "达标"
        else:
            state = "未达标"

        if bool(row["recommended"]):
            status = "推荐·当前" if is_current else "推荐"
        elif is_current:
            status = f"当前·{state}"
        else:
            status = state

        avg_wait_cell = (
            f"{_fmt_minutes(float(row['avg_wait']))} "
            f"[{_fmt_minutes(float(row['avg_wait_ci_lower']))}, "
            f"{_fmt_minutes(float(row['avg_wait_ci_upper']))}]"
        )
        utilization_cell = (
            f"{_fmt_percent(float(row['utilization']))} "
            f"[{_fmt_percent(float(row['utilization_ci_lower']))}, "
            f"{_fmt_percent(float(row['utilization_ci_upper']))}]"
        )
        n_over = int(row["n_over"])
        if n_over == 0:
            upper = float(row["p_wait_over_ci_upper"])
            probability_cell = (
                f"0 次超时；95% 上界 {_fmt_percent(upper)}"
                if math.isfinite(upper)
                else "0 次超时"
            )
        else:
            probability_cell = (
                f"{_fmt_probability_short(float(row['p_wait_over']))} "
                f"[{_fmt_percent(float(row['p_wait_over_ci_lower']))}, "
                f"{_fmt_percent(float(row['p_wait_over_ci_upper']))}]"
            )

        rows.append(
            {
                "窗口数 c": int(row["windows"]),
                "平均等待 [95% CI] (分钟)": avg_wait_cell,
                "最长等待 (分钟)": _fmt_minutes(float(row["max_wait"])),
                "利用率 [95% CI]": utilization_cell,
                "超时概率 [95% CI]": probability_cell,
                "状态": status,
            }
        )
    return pd.DataFrame(rows)


def _render_comparison(
    marked: pd.DataFrame,
    recommended: int | None,
    current_windows: int,
    config: SimulationConfig,
    target_probability: float,
) -> None:
    _section_header(
        "01",
        "窗口数对比与配置建议",
        f"在 P(等待 > {config.threshold:g} 分钟) ≤ {target_probability:.0%} 且 ρ < 1 的条件下比较 1–8 个窗口。"
        f"共 {config.replications} 次独立重复：同一次重复内各窗口数共享同一批顾客流（公共随机数），"
        f"重复之间使用独立随机种子。仿真 {config.duration:g} 分钟，预热 {config.warmup:g} 分钟，seed = {config.base_seed}。",
    )

    st.markdown(
        _recommendation_html(marked, recommended, current_windows, config, target_probability),
        unsafe_allow_html=True,
    )

    col_wait, col_tail = st.columns(2, gap="medium")
    with col_wait:
        st.plotly_chart(
            wait_comparison_figure(marked),
            theme=None,
            width="stretch",
            config=PLOT_CONFIG,
        )
    with col_tail:
        st.plotly_chart(
            timeout_probability_figure(
                marked,
                config.threshold,
                target_probability,
            ),
            theme=None,
            width="stretch",
            config=PLOT_CONFIG,
        )
    st.caption(
        "平均等待图中的浅灰竖带表示该窗口数下 ρ ≥ 1、理论稳态不存在；阴影中的点只有仿真值，没有理论对照。"
    )

    st.markdown("##### 各窗口配置的仿真结果与 95% 置信区间")
    st.dataframe(
        _comparison_table(marked, current_windows),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "表内为独立重复的均值，方括号内为 95% CI；CI 由重复层面的 cluster bootstrap 得到，"
        "超时事件为 0 的配置改用 Wilson 上界。最长等待为所有重复中的最大值。"
        "Erlang C 理论稳态值见图中曲线和 CSV 文件。"
    )
    st.download_button(
        "下载窗口对比 CSV",
        data=_csv_bytes(marked),
        file_name="window_comparison.csv",
        mime="text/csv",
        key="download_comparison",
        width="content",
    )


def _render_timeline(config: SimulationConfig, current_windows: int) -> None:
    _section_header(
        "02",
        "排队过程：一次模拟里发生了什么",
        "将排队人数和忙碌窗口数按分钟采样，观察当前窗口配置下的积压、清空和波动。",
    )
    try:
        timeline = _cached_timeline(
            config.arrival_rate,
            config.mean_service_time,
            config.duration,
            config.warmup,
            config.threshold,
            config.replications,
            config.base_seed,
            current_windows,
        )
    except Exception as exc:  # noqa: BLE001 - do not leak raw page errors
        st.error(f"无法生成排队过程示例：{exc}")
        return

    st.plotly_chart(
        timeline_figure(timeline, current_windows, config.base_seed),
        theme=None,
        width="stretch",
        config=PLOT_CONFIG,
    )
    st.caption(
        f"图中展示第 1 次重复（seed = {config.base_seed}）的逐分钟采样；等待类指标来自全部 {config.replications} 次重复的统计。"
        f"左侧阴影是 {config.warmup:g} 分钟预热期，该时段顾客的等待时间不计入指标。"
    )


def _render_model_section(config: SimulationConfig) -> None:
    _section_header(
        "03",
        "模型、公式与使用边界",
        "模拟结果如何与 M/M/c 理论对应，以及哪些假设决定了这些数字可以被解释到什么程度。",
    )
    st.markdown(
        """
        <div class="note-box">
          <strong>M/M/c 的四个假设：</strong>顾客按泊松过程到达（到达间隔服从指数分布）；
          每个窗口的服务时间服从指数分布；c 个窗口同质、并联，共用一个先到先服务的队列；
          队列容量无限，顾客不会因为队伍长而离开，也没有优先级。
          其中“平均服务时间”就是每个窗口服务率的倒数：μ = 1 / 平均服务时间。
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        f"""
        <div class="note-box">
          <strong>有限时域 vs 稳态：</strong>页面数字是在“空系统开局、预热 {config.warmup:g} 分钟后统计
          {config.duration - config.warmup:g} 分钟”的有限时域估计，不是无限期稳态值；Erlang C 只作为稳态参照。
          预热不足可能让高负载配置的等待概率偏低。默认场景的 2000 次重复预热敏感性实验显示，
          c=3 的 P(W&gt;5) 点估计随预热从 30 分钟增至 240 分钟由约 13.9% 升至约 14.3%（理论 14.4%），
          但各预热水平的 95% CI 相互重叠；原 200 次运行的差距不能全部归因于预热。详见
          <code>docs/experiment_report.md</code>。默认 120 分钟预热是对这一问题的处理，
          但 200 次重复的点估计仍有抽样误差，页面中的 95% CI 同时反映了这部分不确定性。
        </div>
        """,
        unsafe_allow_html=True,
    )

    left, right = st.columns(2, gap="medium")
    with left:
        st.markdown(
            """
            <div class="info-card">
              <h3>仿真与统计口径</h3>
              <ul>
                <li>每次重复从空系统开始，先运行预热期，再统计到达时间晚于预热结束的顾客。</li>
                <li>等待时间 = 开始服务时刻 − 到达时刻；服务时间不包含在等待中。</li>
                <li>窗口利用率 = 各窗口忙碌时间之和 ÷（c × 观测时长）。</li>
                <li>超时概率 = 等待时间大于阈值的观测顾客数 ÷ 观测顾客总数。</li>
                <li>最长等待取本批所有重复中观测到的最大值，重复次数越多，这个最大值通常越大。</li>
                <li>同一次重复内部，各窗口数共享同一批顾客流；重复之间独立，第 r 次使用种子“随机种子 + r”。</li>
                <li>默认预热 120 分钟；高负载配置的松弛较慢，预热不足可能低估等待。</li>
              </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with right:
        st.markdown(
            """
            <div class="info-card">
              <h3>配置建议与置信区间</h3>
              <ul>
                <li>建议窗口数是满足“系统稳定（ρ &lt; 1）且仿真超时概率 ≤ 目标”的最小 c。</li>
                <li>建议只在本组 M/M/c 假设、目标概率和仿真参数下成立，不是对真实场所的服务承诺。</li>
                <li>建议依据的是仿真点估计；目标是概率上限，不是“每个顾客都必须在阈值内完成”。</li>
                <li>95% CI 来自对重复的 cluster bootstrap（2000 次重采样）；超时事件为 0 时改用 Wilson 上界，避免给出退化的 [0, 0] 区间。</li>
                <li>本工具没有把人力成本、工资、场地等折算成金额，利用率只是比较成本的一个直观代理指标。</li>
              </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with st.expander("Erlang C 稳态公式", expanded=False):
        st.markdown("设 $a=\\lambda/\\mu$ 为提供的负载（erlang），$\\rho=a/c$ 为服务强度。只有 $\\rho<1$ 时稳态存在：")
        st.latex(r"\rho=\frac{\lambda}{c\mu},\qquad a=\frac{\lambda}{\mu}=\lambda\,\mathbb{E}[S]")
        st.latex(
            r"C(c,a)=\frac{\dfrac{a^c}{c!\,(1-\rho)}"
            r"}{\displaystyle\sum_{k=0}^{c-1}\frac{a^k}{k!}+\dfrac{a^c}{c!\,(1-\rho)}}"
        )
        st.latex(r"W_q=\frac{C(c,a)}{c\mu-\lambda},\qquad \Pr(W_q>t)=C(c,a)\,e^{-(c\mu-\lambda)t}")
        st.markdown(
            "仿真的平均等待和超时概率应该大致围绕这两个理论值波动（在系统稳定、预热足够、重复足够多时）。"
        )

    st.markdown(
        """
        <div class="note-box note-warn">
          <strong>使用边界：</strong>本工具是 M/M/c 的教学与实验模拟器，不是通用排队系统求解器。
          真实服务时间往往不是指数分布，顾客可能放弃、改选其他窗口，窗口也可能不同质；
          这些情况下结果只能作为近似。系统不稳定（ρ ≥ 1）时不存在稳态，有限时域结果不能外推到长期平均。
          理论对照只对满足 M/M/c 假设、且 ρ &lt; 1 的情形有意义。
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="footer-note">
          口径：W = 开始服务 − 到达；P(W &gt; t) = 观测顾客中等待超过阈值的比例；利用率 = 总忙碌窗口时间 / (c × 观测时长)。
          仿真由 SimPy 驱动，随机样本由 NumPy 生成；同一随机种子可复现同一组结果。
          95% CI 来自重复层面的 cluster bootstrap；超时事件为 0 时给 Wilson 上界。
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(
        page_title="窗口排队模拟器",
        page_icon="🧮",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    css = (ROOT / "assets" / "style.css").read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

    _init_state()
    _render_sidebar()
    _render_hero()

    values = {key: st.session_state.get(key) for key in DEFAULT_STATE}
    if any(value is None for value in values.values()):
        st.error("请填写完整的到达率、服务时间、仿真时长、预热时长、重复次数、随机种子、阈值和目标超时概率。")
        st.stop()

    current_windows = int(st.session_state["current_windows"])
    target_probability = float(st.session_state["target_probability"])

    try:
        config = SimulationConfig(
            arrival_rate=values["arrival_rate"],
            mean_service_time=values["mean_service_time"],
            duration=values["duration"],
            warmup=values["warmup"],
            threshold=values["threshold"],
            replications=int(values["replications"]),
            base_seed=int(values["base_seed"]),
        )
    except ValueError as exc:
        st.error(f"参数有误：{exc}")
        st.stop()

    if not 0.0 < target_probability < 1.0:
        st.error("目标超时概率必须在 0 到 1 之间。")
        st.stop()

    expected_arrivals = (
        config.arrival_rate
        * config.duration
        * config.replications
        * len(DEFAULT_WINDOW_COUNTS)
    )
    if expected_arrivals > MAX_EXPECTED_ARRIVALS:
        st.error(
            f"预计需要模拟约 {expected_arrivals:,.0f} 个顾客记录，超过当前实验上限 {MAX_EXPECTED_ARRIVALS:,}。"
            "请缩短仿真时长、减少重复次数、降低到达率，或使用命令行的可复现实验脚本。"
        )
        st.stop()

    try:
        marked, recommended = _cached_window_summary(
            config.arrival_rate,
            config.mean_service_time,
            config.duration,
            config.warmup,
            config.threshold,
            config.replications,
            config.base_seed,
            DEFAULT_WINDOW_COUNTS,
            target_probability,
        )
    except Exception as exc:  # noqa: BLE001 - keep the page user-readable
        st.error(f"仿真无法完成：{exc}")
        st.stop()
    current = marked[marked["windows"] == current_windows]
    if current.empty:
        st.error("当前窗口数不在比较范围内，请重新选择。")
        st.stop()
    current_row = current.iloc[0]

    _render_scenario_strip(config, current_windows, target_probability)
    _render_current_metrics(current_row, config, target_probability)
    _render_comparison(marked, recommended, current_windows, config, target_probability)
    _render_timeline(config, current_windows)
    _render_model_section(config)


if __name__ == "__main__":
    main()
