"""M/M/c window queue simulator: SimPy simulation and Erlang C comparison."""

from .analysis import (
    WindowStudy,
    add_target_columns,
    recommend_windows,
    run_window_study,
)
from .model import (
    RunMetrics,
    SimulationConfig,
    SimulationResult,
    Timeline,
)
from .scenarios import (
    DEFAULT_CONFIG,
    DEFAULT_CURRENT_WINDOWS,
    DEFAULT_TARGET_PROBABILITY,
    DEFAULT_WINDOW_COUNTS,
    MAX_EXPECTED_ARRIVALS,
    TARGET_PROBABILITY_OPTIONS,
    WARMUP_EXPERIMENT_OBSERVATION,
    WARMUP_EXPERIMENT_REPLICATIONS,
    WARMUP_EXPERIMENT_VALUES,
    WARMUP_EXPERIMENT_WINDOWS,
)
from .simulation import (
    CustomerStream,
    generate_customer_stream,
    simulate_once,
    simulate_stream,
)
from .theory import MMCTheory, erlang_c, mmc_theory

__version__ = "1.1.0"

__all__ = [
    "CustomerStream",
    "DEFAULT_CONFIG",
    "DEFAULT_CURRENT_WINDOWS",
    "DEFAULT_TARGET_PROBABILITY",
    "DEFAULT_WINDOW_COUNTS",
    "MAX_EXPECTED_ARRIVALS",
    "MMCTheory",
    "RunMetrics",
    "SimulationConfig",
    "SimulationResult",
    "TARGET_PROBABILITY_OPTIONS",
    "Timeline",
    "WARMUP_EXPERIMENT_OBSERVATION",
    "WARMUP_EXPERIMENT_REPLICATIONS",
    "WARMUP_EXPERIMENT_VALUES",
    "WARMUP_EXPERIMENT_WINDOWS",
    "WindowStudy",
    "__version__",
    "add_target_columns",
    "erlang_c",
    "generate_customer_stream",
    "mmc_theory",
    "recommend_windows",
    "run_window_study",
    "simulate_once",
    "simulate_stream",
]
