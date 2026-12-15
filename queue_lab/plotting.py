"""Plotly figures for the queue simulator."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .model import Timeline

INK = "#1B2A2F"
MUTED = "#64748B"
GRID = "#E4ECEA"
AXIS_LINE = "#C7D5D1"
SIM_COLOR = "#0F766E"
SIM_SOFT = "#77B5AD"
THEORY_COLOR = "#D97706"
TARGET_COLOR = "#DC2626"
FONT_FAMILY = '"Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", Arial, sans-serif'
TRANSPARENT = "rgba(0,0,0,0)"


def _font_layout(height: int, margin: dict[str, int]) -> dict:
    return dict(
        font=dict(family=FONT_FAMILY, size=12, color=INK),
        height=height,
        margin=margin,
        paper_bgcolor=TRANSPARENT,
        plot_bgcolor=TRANSPARENT,
        hoverlabel=dict(
            bgcolor="#FFFFFF",
            bordercolor="#D8E2DF",
            font=dict(family=FONT_FAMILY, size=12, color=INK),
        ),
    )


def _base_axes() -> dict:
    return dict(
        showgrid=True,
        gridcolor=GRID,
        zeroline=False,
        showline=True,
        linecolor=AXIS_LINE,
        ticks="outside",
        tickcolor=AXIS_LINE,
        tickfont=dict(size=11, color=MUTED),
        title_font=dict(size=12, color=MUTED),
        title_standoff=10,
    )


def _should_use_log(summary: pd.DataFrame) -> bool:
    values = summary["avg_wait"].dropna()
    values = values[values > 0]
    if values.empty:
        return False
    if (~summary["theory_stable"]).any():
        return True
    return float(values.max() / values.min()) > 50


def wait_comparison_figure(summary: pd.DataFrame) -> go.Figure:
    """Average waiting time versus window count, with Erlang C baseline."""

    ordered = summary.sort_values("windows")
    log_scale = _should_use_log(ordered)
    figure = go.Figure()

    unstable = ordered[~ordered["theory_stable"].astype(bool)]
    if not unstable.empty:
        for windows in unstable["windows"]:
            figure.add_vrect(
                x0=float(windows) - 0.36,
                x1=float(windows) + 0.36,
                fillcolor="#EEF3F2",
                opacity=0.9,
                line_width=0,
                layer="below",
            )

    simulation_y = ordered["avg_wait"].to_numpy(dtype=float)
    if log_scale:
        simulation_y = np.where(simulation_y > 0, simulation_y, np.nan)
    figure.add_trace(
        go.Scatter(
            x=ordered["windows"],
            y=simulation_y,
            mode="lines+markers",
            name="仿真平均等待",
            line=dict(color=SIM_COLOR, width=2.5),
            marker=dict(size=8, color="#FFFFFF", line=dict(color=SIM_COLOR, width=2.2)),
            hovertemplate="c = %{x}<br>仿真平均等待 = %{y:.3f} 分钟<extra></extra>",
        )
    )

    theory = ordered[ordered["theory_stable"].astype(bool)]
    if not theory.empty:
        figure.add_trace(
            go.Scatter(
                x=theory["windows"],
                y=theory["theory_avg_wait"],
                mode="lines+markers",
                name="Erlang C 理论值",
                line=dict(color=THEORY_COLOR, width=2.1, dash="dash"),
                marker=dict(size=6, color=THEORY_COLOR),
                hovertemplate="c = %{x}<br>理论平均等待 = %{y:.3f} 分钟<extra></extra>",
            )
        )

    title = "平均等待时间随窗口数的变化"
    if log_scale:
        title += "（对数刻度）"
    figure.update_layout(
        title=dict(
            text=title,
            x=0.0,
            xanchor="left",
            y=0.98,
            yanchor="top",
            font=dict(size=16, color=INK),
        ),
        **_font_layout(430, dict(l=62, r=26, t=60, b=96)),
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.2,
            xanchor="left",
            x=0.0,
            font=dict(size=12),
            bgcolor=TRANSPARENT,
        ),
        xaxis={
            **_base_axes(),
            "title": dict(text="开放窗口数 c", font=dict(size=12, color=MUTED)),
            "tickmode": "array",
            "tickvals": ordered["windows"].tolist(),
            "ticktext": [str(int(value)) for value in ordered["windows"]],
        },
        yaxis={
            **_base_axes(),
            "title": dict(
                text="平均等待时间（分钟" + ("，对数刻度" if log_scale else "") + "）",
                font=dict(size=12, color=MUTED),
            ),
            "type": "log" if log_scale else "linear",
        },
    )
    if log_scale:
        figure.update_yaxes(tickformat=".0e")
    return figure


def timeout_probability_figure(
    summary: pd.DataFrame,
    threshold: float,
    target_probability: float,
) -> go.Figure:
    """Simulated tail probability versus Erlang C and the service target."""

    ordered = summary.sort_values("windows")
    figure = go.Figure()

    point = ordered["p_wait_over"].to_numpy(dtype=float)
    lower = ordered["p_wait_over_ci_lower"].to_numpy(dtype=float)
    upper = ordered["p_wait_over_ci_upper"].to_numpy(dtype=float)
    error_plus = np.where(np.isfinite(upper) & (upper >= point), upper - point, 0.0)
    error_minus = np.where(np.isfinite(lower) & (lower <= point), point - lower, 0.0)
    figure.add_trace(
        go.Bar(
            x=ordered["windows"],
            y=ordered["p_wait_over"],
            name="仿真超时概率",
            width=0.56,
            marker=dict(color=SIM_SOFT, line=dict(color=SIM_COLOR, width=1.1)),
            error_y=dict(
                type="data",
                symmetric=False,
                array=error_plus,
                arrayminus=error_minus,
                visible=True,
                color="#3D5257",
                thickness=1.2,
                width=3,
            ),
            hovertemplate="c = %{x}<br>仿真超时概率 = %{y:.2%}<extra></extra>",
        )
    )

    theory = ordered[ordered["theory_stable"].astype(bool)]
    if not theory.empty:
        figure.add_trace(
            go.Scatter(
                x=theory["windows"],
                y=theory["theory_p_wait_over"],
                mode="lines+markers",
                name="Erlang C 理论值",
                line=dict(color=THEORY_COLOR, width=2.1, dash="dash"),
                marker=dict(size=6, color=THEORY_COLOR),
                hovertemplate="c = %{x}<br>理论超时概率 = %{y:.2%}<extra></extra>",
            )
        )

    figure.add_hline(
        y=target_probability,
        line_color=TARGET_COLOR,
        line_dash="dot",
        line_width=1.6,
        opacity=0.9,
        annotation_text=f"目标 {target_probability:.0%}",
        annotation_position="top right",
        annotation_font=dict(size=11, color=TARGET_COLOR),
    )

    figure.update_layout(
        title=dict(
            text=f"等待超过 {threshold:g} 分钟的概率",
            x=0.0,
            xanchor="left",
            y=0.98,
            yanchor="top",
            font=dict(size=16, color=INK),
        ),
        **_font_layout(430, dict(l=62, r=26, t=60, b=96)),
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.2,
            xanchor="left",
            x=0.0,
            font=dict(size=12),
            bgcolor=TRANSPARENT,
        ),
        xaxis={
            **_base_axes(),
            "title": dict(text="开放窗口数 c", font=dict(size=12, color=MUTED)),
            "tickmode": "array",
            "tickvals": ordered["windows"].tolist(),
            "ticktext": [str(int(value)) for value in ordered["windows"]],
        },
        yaxis={
            **_base_axes(),
            "title": dict(text="P(等待时间 > 阈值)", font=dict(size=12, color=MUTED)),
            "tickformat": ".0%",
            "range": [0.0, 1.0],
        },
    )
    return figure


def timeline_figure(
    timeline: Timeline,
    windows: int,
    seed: int,
    *,
    sample_interval: float = 1.0,
) -> go.Figure:
    """Queue length and busy windows during the first replication."""

    figure = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.56, 0.44],
        subplot_titles=("等待人数", "忙碌窗口数"),
    )
    figure.add_trace(
        go.Scatter(
            x=timeline.times,
            y=timeline.queue_lengths,
            mode="lines",
            name="等待人数",
            line=dict(color=SIM_COLOR, width=2.0),
            fill="tozeroy",
            fillcolor="rgba(15,118,110,0.14)",
            hovertemplate="t = %{x:.1f} 分钟<br>等待人数 = %{y}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    figure.add_trace(
        go.Scatter(
            x=timeline.times,
            y=timeline.busy_windows,
            mode="lines",
            name="忙碌窗口数",
            line=dict(color=THEORY_COLOR, width=2.0, shape="hv"),
            fill="tozeroy",
            fillcolor="rgba(217,119,6,0.13)",
            hovertemplate="t = %{x:.1f} 分钟<br>忙碌窗口 = %{y}<extra></extra>",
        ),
        row=2,
        col=1,
    )

    if timeline.warmup > 0:
        for row in (1, 2):
            figure.add_vrect(
                x0=0,
                x1=timeline.warmup,
                fillcolor="#E7EEEC",
                opacity=0.75,
                line_width=0,
                layer="below",
                row=row,
                col=1,
            )
        figure.add_annotation(
            x=timeline.warmup / 2,
            y=1.0,
            xref="x",
            yref="paper",
            yanchor="bottom",
            text="预热期",
            showarrow=False,
            font=dict(size=10, color="#7B8C93"),
        )
        figure.add_vline(
            x=timeline.warmup,
            line_width=1,
            line_dash="dot",
            line_color="#8FA3A8",
        )

    figure.update_layout(
        title=dict(
            text=f"排队过程示例（c = {windows}，第 1 次重复，seed = {seed}）",
            x=0.0,
            xanchor="left",
            y=0.985,
            yanchor="top",
            font=dict(size=16, color=INK),
        ),
        **_font_layout(450, dict(l=58, r=24, t=94, b=64)),
        showlegend=False,
    )
    for row in (1, 2):
        figure.update_xaxes(_base_axes(), row=row, col=1)
        figure.update_yaxes(_base_axes(), row=row, col=1)
    figure.update_xaxes(
        title=dict(text="仿真时间（分钟）", font=dict(size=12, color=MUTED)),
        row=2,
        col=1,
    )
    figure.update_yaxes(
        title=dict(text="等待人数", font=dict(size=12, color=MUTED)),
        rangemode="tozero",
        row=1,
        col=1,
    )
    figure.update_yaxes(
        title=dict(text="忙碌窗口数", font=dict(size=12, color=MUTED)),
        range=[0, windows + 0.2],
        tickmode="linear",
        dtick=1,
        row=2,
        col=1,
    )
    figure.update_annotations(font=dict(size=12, color=INK, family=FONT_FAMILY))
    return figure
