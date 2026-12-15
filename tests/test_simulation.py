"""Tests for deterministic SimPy mechanics and random-stream handling."""

from __future__ import annotations

import math

import numpy as np
import pytest

from queue_lab import (
    CustomerStream,
    SimulationConfig,
    generate_customer_stream,
    simulate_once,
    simulate_stream,
)


def _config(**overrides: object) -> SimulationConfig:
    values: dict[str, object] = {
        "arrival_rate": 1.0,
        "mean_service_time": 1.0,
        "duration": 10.0,
        "warmup": 0.0,
        "threshold": 1.0,
        "replications": 1,
        "base_seed": 7,
    }
    values.update(overrides)
    return SimulationConfig(**values)  # type: ignore[arg-type]


def _stream(arrivals: list[float], services: list[float]) -> CustomerStream:
    return CustomerStream(
        arrival_times=np.asarray(arrivals, dtype=float),
        service_times=np.asarray(services, dtype=float),
    )


def test_simpy_queue_wait_and_utilization_one_window() -> None:
    # Arrivals 1.0 and 1.5; first customer occupies the only window until 3.0.
    # Second customer waits 1.5 minutes, then receives one minute of service.
    result = simulate_stream(_stream([1.0, 1.5], [2.0, 1.0]), 1, _config())
    metrics = result.metrics
    assert metrics.windows == 1
    assert metrics.n_total == 2
    assert metrics.n_observed == 2
    assert metrics.n_over == 1
    assert metrics.avg_wait == pytest.approx(0.75)
    assert metrics.max_wait == pytest.approx(1.5)
    assert metrics.p_wait_over == pytest.approx(0.5)
    assert metrics.avg_system_time == pytest.approx(2.25)
    # Busy time is [1.0, 4.0] = 3 minutes out of a 10-minute horizon.
    assert metrics.utilization == pytest.approx(0.3)
    assert metrics.rho == pytest.approx(1.0)
    assert result.timeline is None


def test_second_window_removes_the_wait() -> None:
    result = simulate_stream(_stream([1.0, 1.5], [2.0, 1.0]), 2, _config())
    metrics = result.metrics
    assert metrics.n_over == 0
    assert metrics.avg_wait == pytest.approx(0.0)
    assert metrics.max_wait == pytest.approx(0.0)
    assert metrics.p_wait_over == pytest.approx(0.0)
    assert metrics.avg_system_time == pytest.approx(1.5)
    # Busy time: 2 + 1 = 3 minutes over c * T = 2 * 10.
    assert metrics.utilization == pytest.approx(0.15)


def test_warmup_excludes_old_arrivals_but_not_busy_time() -> None:
    # Warm-up ends at 3.0. The first service [1, 3] contributes zero overlap.
    config = _config(warmup=3.0, duration=10.0)
    result = simulate_stream(_stream([1.0, 4.0, 7.0], [2.0, 1.0, 1.0]), 1, config)
    metrics = result.metrics
    assert metrics.n_total == 3
    assert metrics.n_observed == 2
    assert metrics.avg_wait == pytest.approx(0.0)
    assert metrics.avg_system_time == pytest.approx(1.0)
    # Busy intervals in [3, 10]: [4,5] and [7,8] -> 2 / 7.
    assert metrics.utilization == pytest.approx(2.0 / 7.0)


def test_no_observed_arrivals_does_not_crash() -> None:
    config = _config(warmup=5.0, duration=10.0)
    result = simulate_stream(_stream([1.0, 2.0], [1.0, 1.0]), 1, config)
    metrics = result.metrics
    assert metrics.n_total == 2
    assert metrics.n_observed == 0
    assert metrics.n_over == 0
    assert math.isnan(metrics.avg_wait)
    assert math.isnan(metrics.max_wait)
    assert math.isnan(metrics.p_wait_over)
    assert math.isnan(metrics.avg_system_time)
    assert metrics.utilization == pytest.approx(0.0)


def test_empty_stream_has_zero_utilization() -> None:
    result = simulate_stream(_stream([], []), 3, _config())
    assert result.metrics.n_total == 0
    assert result.metrics.n_observed == 0
    assert result.metrics.utilization == 0.0
    assert math.isnan(result.metrics.avg_wait)


def test_timeline_samples_queue_length_and_busy_windows() -> None:
    config = _config()
    result = simulate_stream(
        _stream([1.0, 1.5], [2.0, 1.0]), 1, config, record_timeline=True
    )
    timeline = result.timeline
    assert timeline is not None
    np.testing.assert_allclose(timeline.times, np.arange(0.0, 11.0))
    assert timeline.times.size == 11
    assert timeline.queue_lengths.shape == timeline.times.shape
    assert timeline.busy_windows.shape == timeline.times.shape
    assert timeline.queue_lengths.min() >= 0
    assert timeline.busy_windows.max() <= 1
    assert timeline.warmup == 0.0
    assert timeline.duration == 10.0
    # At t=2 the first customer is in service and the second is waiting.
    assert timeline.queue_lengths[2] == 1
    assert timeline.busy_windows[2] == 1


def test_same_seed_reproduces_the_same_customer_stream() -> None:
    config = _config(arrival_rate=1.2, mean_service_time=2.0, duration=60.0, warmup=5.0)
    first = generate_customer_stream(config, 123)
    second = generate_customer_stream(config, 123)
    np.testing.assert_array_equal(first.arrival_times, second.arrival_times)
    np.testing.assert_array_equal(first.service_times, second.service_times)

    other = generate_customer_stream(config, 124)
    assert not np.array_equal(first.arrival_times, other.arrival_times)
    assert np.all(np.diff(first.arrival_times) >= 0)
    assert np.all(first.arrival_times <= config.duration)
    assert first.service_times.shape == first.arrival_times.shape


def test_one_stream_is_reused_for_different_window_counts() -> None:
    config = _config(arrival_rate=1.2, mean_service_time=2.0, duration=60.0, warmup=5.0)
    stream = generate_customer_stream(config, 9)
    one_window = simulate_stream(stream, 1, config).metrics
    three_windows = simulate_stream(stream, 3, config).metrics
    assert one_window.n_total == three_windows.n_total
    assert one_window.n_observed == three_windows.n_observed
    assert three_windows.avg_wait <= one_window.avg_wait
    assert three_windows.max_wait <= one_window.max_wait


def test_simulate_once_is_reproducible_with_seed() -> None:
    config = _config(arrival_rate=1.2, mean_service_time=2.0, duration=60.0, warmup=5.0)
    first = simulate_once(config, 3, seed=42).metrics
    second = simulate_once(config, 3, seed=42).metrics
    assert first == second


@pytest.mark.parametrize(
    "stream",
    [
        CustomerStream(np.array([1.0]), np.array([1.0, 2.0])),
        CustomerStream(np.array([2.0, 1.0]), np.array([1.0, 1.0])),
        CustomerStream(np.array([1.0, 2.0]), np.array([1.0])),
        CustomerStream(np.array([-1.0]), np.array([1.0])),
        CustomerStream(np.array([1.0]), np.array([-1.0])),
        CustomerStream(np.array([1.0, 11.0]), np.array([1.0, 1.0])),
    ],
)
def test_invalid_streams_are_rejected(stream: CustomerStream) -> None:
    with pytest.raises(ValueError):
        simulate_stream(stream, 1, _config())


@pytest.mark.parametrize(
    "overrides",
    [
        {"arrival_rate": 0.0},
        {"mean_service_time": -1.0},
        {"duration": 0.0},
        {"warmup": -1.0},
        {"warmup": 10.0},
        {"threshold": -1.0},
        {"replications": 0},
        {"replications": 2.5},
        {"base_seed": -1},
        {"arrival_rate": float("nan")},
        {"arrival_rate": True},
    ],
)
def test_invalid_configs_are_rejected(overrides: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        _config(**overrides)


def test_invalid_windows_and_timeline_interval_are_rejected() -> None:
    stream = _stream([1.0], [1.0])
    with pytest.raises(ValueError):
        simulate_stream(stream, 0, _config())
    with pytest.raises(ValueError):
        simulate_stream(stream, 1, _config(), record_timeline=True, timeline_interval=0.0)
    with pytest.raises(TypeError):
        simulate_stream(stream, 1, object())  # type: ignore[arg-type]
