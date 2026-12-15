"""Default scenario and preset choices for the queue simulator."""

from __future__ import annotations

from .model import SimulationConfig

DEFAULT_CONFIG = SimulationConfig(
    arrival_rate=1.2,
    mean_service_time=2.0,
    duration=240.0,
    warmup=30.0,
    threshold=5.0,
    replications=200,
    base_seed=2026,
)

DEFAULT_WINDOW_COUNTS: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8)
DEFAULT_CURRENT_WINDOWS = 4
DEFAULT_TARGET_PROBABILITY = 0.10

# Common service-level targets offered in the sidebar.  The app can also be
# configured from the command line with any target in (0, 1).
TARGET_PROBABILITY_OPTIONS: tuple[float, ...] = (0.05, 0.10, 0.15, 0.20, 0.25)

# Guard against accidentally launching a browser simulation with millions of
# customer records.  The default comparison needs about 460,800 records.
MAX_EXPECTED_ARRIVALS = 1_000_000
