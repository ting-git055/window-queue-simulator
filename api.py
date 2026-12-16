"""FastAPI service for the M/M/c window queue simulator."""

from __future__ import annotations

import json
from typing import Annotated, Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from queue_lab import (
    DEFAULT_CONFIG,
    DEFAULT_TARGET_PROBABILITY,
    DEFAULT_WINDOW_COUNTS,
    MAX_EXPECTED_ARRIVALS,
    SimulationConfig,
    __version__,
    add_target_columns,
    run_window_study,
)

app = FastAPI(
    title="Window Queue Simulator API",
    version=__version__,
    description="M/M/c 离散事件仿真的 REST 接口。",
)

WindowCount = Annotated[int, Field(ge=1, le=8, strict=True)]


class SimulationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    arrival_rate: float = Field(default=DEFAULT_CONFIG.arrival_rate, ge=0.05, le=5.0)
    mean_service_time: float = Field(
        default=DEFAULT_CONFIG.mean_service_time, ge=0.25, le=10.0
    )
    duration: float = Field(default=DEFAULT_CONFIG.duration, ge=30.0, le=480.0)
    warmup: float = Field(default=DEFAULT_CONFIG.warmup, ge=0.0, le=240.0)
    threshold: float = Field(default=DEFAULT_CONFIG.threshold, ge=0.5, le=30.0)
    replications: int = Field(
        default=DEFAULT_CONFIG.replications, ge=2, le=200, strict=True
    )
    base_seed: int = Field(
        default=DEFAULT_CONFIG.base_seed, ge=0, le=999_999, strict=True
    )
    window_counts: list[WindowCount] = Field(
        default_factory=lambda: list(DEFAULT_WINDOW_COUNTS),
        min_length=1,
        max_length=8,
    )
    target_probability: float = Field(
        default=DEFAULT_TARGET_PROBABILITY, gt=0.0, lt=1.0
    )

    @field_validator("window_counts")
    @classmethod
    def validate_unique_windows(cls, value: list[int]) -> list[int]:
        if len(value) != len(set(value)):
            raise ValueError("window_counts 不能包含重复窗口数")
        return value

    @model_validator(mode="after")
    def validate_domain_constraints(self) -> "SimulationRequest":
        if self.warmup >= self.duration:
            raise ValueError("预热时长必须小于仿真时长")

        expected_arrivals = (
            self.arrival_rate
            * self.duration
            * self.replications
            * len(self.window_counts)
        )
        if expected_arrivals > MAX_EXPECTED_ARRIVALS:
            raise ValueError(
                f"预计顾客记录约 {expected_arrivals:,.0f}，"
                f"超过上限 {MAX_EXPECTED_ARRIVALS:,}"
            )
        return self


def _records(marked_summary) -> list[dict[str, Any]]:
    """Convert DataFrame to JSON records safely, mapping NaN to null."""
    return json.loads(
        marked_summary.to_json(
            orient="records",
            force_ascii=False,
            double_precision=15,
        )
    )


@app.get("/health", summary="服务健康检查")
def health() -> dict[str, str]:
    return {
        "status": "ok",
        "service": "window-queue-api",
        "version": __version__,
    }


@app.post("/simulate", summary="运行 M/M/c 窗口排队仿真")
def simulate(request: SimulationRequest) -> dict[str, Any]:
    config = SimulationConfig(
        arrival_rate=request.arrival_rate,
        mean_service_time=request.mean_service_time,
        duration=request.duration,
        warmup=request.warmup,
        threshold=request.threshold,
        replications=request.replications,
        base_seed=request.base_seed,
    )

    try:
        study = run_window_study(config, tuple(request.window_counts))
        marked, recommended = add_target_columns(
            study.summary, request.target_probability
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return {
        "config": request.model_dump(),
        "recommended_windows": recommended,
        "results": _records(marked),
    }
