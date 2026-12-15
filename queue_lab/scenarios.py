"""Default scenario and preset choices for the queue simulator."""

from __future__ import annotations

from .model import SimulationConfig

DEFAULT_CONFIG = SimulationConfig(
    arrival_rate=1.2,
    mean_service_time=2.0,
    duration=360.0,
    warmup=120.0,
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
# customer records.  The default comparison needs about 691,200 records.
MAX_EXPECTED_ARRIVALS = 1_000_000

# Dedicated warm-up sensitivity experiment reported in docs/experiment_report.md.
# The observation window is held fixed so different warm-up lengths can be compared
# without also changing the amount of data collected after warm-up.
WARMUP_EXPERIMENT_VALUES = (30.0, 60.0, 120.0, 240.0)
WARMUP_EXPERIMENT_OBSERVATION = 240.0
WARMUP_EXPERIMENT_REPLICATIONS = 2000
WARMUP_EXPERIMENT_WINDOWS = (3, 4)
