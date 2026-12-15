"""Run and verify the reproducible M/M/c queue experiment.

Usage
-----
    python scripts/run_experiments.py
    python scripts/run_experiments.py --check

The first form writes CSV/JSON files under ``results/``.  The second form
recomputes everything and compares it with the committed artifacts (used by
CI).
"""

from __future__ import annotations

import argparse
import json
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from queue_lab import (  # noqa: E402
    DEFAULT_CONFIG,
    DEFAULT_CURRENT_WINDOWS,
    DEFAULT_TARGET_PROBABILITY,
    DEFAULT_WINDOW_COUNTS,
    WARMUP_EXPERIMENT_OBSERVATION,
    WARMUP_EXPERIMENT_REPLICATIONS,
    WARMUP_EXPERIMENT_VALUES,
    WARMUP_EXPERIMENT_WINDOWS,
    add_target_columns,
    run_window_study,
    simulate_once,
)
from queue_lab.analysis import BOOTSTRAP_SAMPLES, BOOTSTRAP_SEED_TAG  # noqa: E402
from queue_lab.model import SimulationConfig  # noqa: E402

RESULT_FILES = {
    "summary": "window_comparison.csv",
    "replications": "replication_metrics.csv",
    "warmup": "warmup_sensitivity.csv",
    "timeline": "timeline_reference_c4.csv",
    "metadata": "experiment_metadata.json",
}


def compute_results() -> tuple[dict[str, pd.DataFrame], dict]:
    config = DEFAULT_CONFIG
    study = run_window_study(config, DEFAULT_WINDOW_COUNTS)
    summary, recommended = add_target_columns(
        study.summary, DEFAULT_TARGET_PROBABILITY
    )

    timeline_result = simulate_once(
        config,
        DEFAULT_CURRENT_WINDOWS,
        config.base_seed,
        record_timeline=True,
    )
    if timeline_result.timeline is None:  # pragma: no cover - requested above
        raise RuntimeError("参考排队过程没有生成时间线。")
    timeline = timeline_result.timeline
    timeline_frame = pd.DataFrame(
        {
            "time": timeline.times,
            "queue_length": timeline.queue_lengths,
            "busy_windows": timeline.busy_windows,
        }
    )

    warmup_frames: list[pd.DataFrame] = []
    for warmup in WARMUP_EXPERIMENT_VALUES:
        warmup_config = SimulationConfig(
            arrival_rate=config.arrival_rate,
            mean_service_time=config.mean_service_time,
            duration=warmup + WARMUP_EXPERIMENT_OBSERVATION,
            warmup=warmup,
            threshold=config.threshold,
            replications=WARMUP_EXPERIMENT_REPLICATIONS,
            base_seed=config.base_seed,
        )
        warmup_study = run_window_study(warmup_config, WARMUP_EXPERIMENT_WINDOWS)
        warmup_frame = warmup_study.summary.copy()
        warmup_frame.insert(1, "warmup_minutes", warmup)
        warmup_frame.insert(2, "observation_minutes", WARMUP_EXPERIMENT_OBSERVATION)
        warmup_frame.insert(3, "replications", WARMUP_EXPERIMENT_REPLICATIONS)
        warmup_frames.append(warmup_frame)
    warmup_sensitivity = pd.concat(warmup_frames, ignore_index=True)

    metadata = {
        "project": "Window Queue Simulator",
        "generated_by": "scripts/run_experiments.py",
        "model": "M/M/c with one FIFO queue, c identical exponential windows, no abandonment",
        "config": {
            "arrival_rate_per_minute": config.arrival_rate,
            "mean_service_time_minutes": config.mean_service_time,
            "duration_minutes": config.duration,
            "warmup_minutes": config.warmup,
            "threshold_minutes": config.threshold,
            "replications": config.replications,
            "base_seed": config.base_seed,
        },
        "window_counts": list(DEFAULT_WINDOW_COUNTS),
        "current_window_reference": DEFAULT_CURRENT_WINDOWS,
        "target_probability": DEFAULT_TARGET_PROBABILITY,
        "recommended_windows": recommended,
        "common_random_numbers": (
            "Within each replication, one customer stream is sampled and reused "
            "for every window count. Replications are independent; replication r "
            "uses seed base_seed + r."
        ),
        "metrics": {
            "waiting_time": "service_start - arrival",
            "observed_customers": "customers arriving in [warmup, duration]",
            "utilization": "sum of window busy time / (c * (duration - warmup))",
            "p_wait_over": (
                "mean across replications of the per-replication share of observed "
                "customers waiting more than threshold"
            ),
            "max_wait": "maximum observed waiting time across all replications",
            "n_over": "sum across replications of observed customers with wait > threshold",
        },
        "confidence_intervals": {
            "method": (
                "cluster bootstrap over independent replications: resample "
                "replications with replacement and take percentile 2.5/97.5; "
                "does not treat customers within a replication as independent"
            ),
            "confidence_level": 0.95,
            "bootstrap_samples": BOOTSTRAP_SAMPLES,
            "seed_rule": f"SeedSequence([base_seed, {BOOTSTRAP_SEED_TAG}, windows])",
            "zero_event_rule": (
                "if the summed n_over is 0, set p lower=0 and upper=Wilson upper "
                "bound computed from the summed n_observed"
            ),
        },
        "warmup_experiment": {
            "purpose": (
                "show the effect of warm-up length for c=3 (and c=4 as a contrast) "
                "while holding the post-warm-up observation window fixed"
            ),
            "warmup_minutes": list(WARMUP_EXPERIMENT_VALUES),
            "observation_minutes": WARMUP_EXPERIMENT_OBSERVATION,
            "replications": WARMUP_EXPERIMENT_REPLICATIONS,
            "windows": list(WARMUP_EXPERIMENT_WINDOWS),
            "base_seed": config.base_seed,
            "duration_minutes": [
                warmup + WARMUP_EXPERIMENT_OBSERVATION
                for warmup in WARMUP_EXPERIMENT_VALUES
            ],
        },
        "theory": {
            "erlang_c_formula": "C(c,a) = [a^c / (c!(1-rho))] / [sum_{k=0}^{c-1} a^k/k! + a^c/(c!(1-rho))]",
            "mean_wait": "Wq = C(c,a) / (c*mu - lambda)",
            "tail": "P(Wq > t) = C(c,a) * exp(-(c*mu - lambda) * t)",
            "stability": "rho = lambda / (c*mu) < 1",
        },
        "timeline": {
            "window": DEFAULT_CURRENT_WINDOWS,
            "seed": config.base_seed,
            "sampling_interval_minutes": 1.0,
        },
        "runtime": {
            "numpy": version("numpy"),
            "pandas": version("pandas"),
            "simpy": version("simpy"),
        },
        "python_requires": ">=3.11",
    }
    return {
        RESULT_FILES["summary"]: summary,
        RESULT_FILES["replications"]: study.replications,
        RESULT_FILES["warmup"]: warmup_sensitivity,
        RESULT_FILES["timeline"]: timeline_frame,
    }, metadata


def _write_results(output_dir: Path, frames: dict[str, pd.DataFrame], metadata: dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for filename, frame in frames.items():
        frame.to_csv(
            output_dir / filename,
            index=False,
            float_format="%.16g",
            lineterminator="\n",
        )
    (output_dir / RESULT_FILES["metadata"]).write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _compare_frames(expected: pd.DataFrame, actual: pd.DataFrame, filename: str) -> None:
    if list(actual.columns) != list(expected.columns):
        raise AssertionError(
            f"{filename}: 列不一致。\n期望: {list(expected.columns)}\n实际: {list(actual.columns)}"
        )
    if len(actual) != len(expected):
        raise AssertionError(f"{filename}: 行数不一致（{len(actual)} != {len(expected)}）。")
    for column in expected.columns:
        expected_series = expected[column]
        actual_series = actual[column]
        if pd.api.types.is_numeric_dtype(expected_series):
            np.testing.assert_allclose(
                actual_series.to_numpy(dtype=float),
                expected_series.to_numpy(dtype=float),
                rtol=1e-7,
                atol=1e-12,
                equal_nan=True,
                err_msg=f"{filename}: 数值列 {column} 不一致",
            )
        else:
            expected_text = expected_series.fillna("").astype(str).tolist()
            actual_text = actual_series.fillna("").astype(str).tolist()
            if actual_text != expected_text:
                raise AssertionError(f"{filename}: 文本列 {column} 不一致。")


def _check_results(output_dir: Path, frames: dict[str, pd.DataFrame], metadata: dict) -> None:
    for filename, expected in frames.items():
        path = output_dir / filename
        if not path.exists():
            raise AssertionError(f"缺少结果文件：{path}")
        _compare_frames(expected, pd.read_csv(path), filename)

    metadata_path = output_dir / RESULT_FILES["metadata"]
    if not metadata_path.exists():
        raise AssertionError(f"缺少结果文件：{metadata_path}")
    committed = json.loads(metadata_path.read_text(encoding="utf-8"))
    current = json.loads(json.dumps(metadata, ensure_ascii=False))
    for key in ("config", "window_counts", "target_probability", "recommended_windows",
                "model", "common_random_numbers", "metrics", "confidence_intervals",
                "warmup_experiment", "theory", "timeline"):
        if committed.get(key) != current.get(key):
            raise AssertionError(f"metadata 字段 {key!r} 与重新计算结果不一致。")


def _print_digest(frames: dict[str, pd.DataFrame], metadata: dict) -> None:
    summary = frames[RESULT_FILES["summary"]]
    print(
        "默认场景：lambda = %.2f 人/分钟，平均服务时间 = %.2f 分钟，"
        "仿真时长 = %.0f 分钟，预热 = %.0f 分钟，重复 = %d，seed = %d"
        % (
            metadata["config"]["arrival_rate_per_minute"],
            metadata["config"]["mean_service_time_minutes"],
            metadata["config"]["duration_minutes"],
            metadata["config"]["warmup_minutes"],
            metadata["config"]["replications"],
            metadata["config"]["base_seed"],
        )
    )
    print(
        "建议：目标 P(等待 > %.1f 分钟) <= %.0f%% 且 rho < 1 时，至少开放 %s 个窗口"
        % (
            metadata["config"]["threshold_minutes"],
            metadata["target_probability"] * 100,
            metadata["recommended_windows"],
        )
    )
    print("\n各窗口配置（仿真均值 vs Erlang C 稳态值）")
    for row in summary.itertuples(index=False):
        print(
            f"  c={int(row.windows)}  wait={row.avg_wait:.4f} min"
            f"  util={row.utilization:.4f}"
            f"  P(W>{metadata['config']['threshold_minutes']:g})={row.p_wait_over:.5f}"
            f"  theory_wait={row.theory_avg_wait if np.isfinite(row.theory_avg_wait) else float('nan'):.4f}"
            f"  theory_P={row.theory_p_wait_over if np.isfinite(row.theory_p_wait_over) else float('nan'):.5f}"
            f"  stable={row.theory_stable}"
        )

    warmup = frames[RESULT_FILES["warmup"]]
    print(
        "\n预热敏感性（固定观测窗口 %.0f 分钟，%d 次重复）"
        % (
            metadata["warmup_experiment"]["observation_minutes"],
            metadata["warmup_experiment"]["replications"],
        )
    )
    for windows in metadata["warmup_experiment"]["windows"]:
        subset = warmup[warmup["windows"] == windows].sort_values("warmup_minutes")
        print(f"  c={windows}:")
        for row in subset.itertuples(index=False):
            print(
                f"    warmup={row.warmup_minutes:g} min  "
                f"avg_wait={row.avg_wait:.4f}  P={row.p_wait_over:.5f}  "
                f"theory_P={row.theory_p_wait_over:.5f}"
            )
    print(f"\n参考排队过程：c={metadata['timeline']['window']}，seed={metadata['timeline']['seed']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results",
        help="结果目录（默认：仓库根目录下的 results/）",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="只重新计算并与已有结果比较，不写入文件",
    )
    args = parser.parse_args(argv)

    frames, metadata = compute_results()
    if args.check:
        _check_results(args.output_dir, frames, metadata)
        print(f"OK：已有结果与重新计算结果一致（{args.output_dir}）。")
    else:
        _write_results(args.output_dir, frames, metadata)
        _print_digest(frames, metadata)
        print(f"\n结果已写入：{args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
