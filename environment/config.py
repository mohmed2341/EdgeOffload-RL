"""Shared configuration for the Edge Computing RL project."""
from dataclasses import dataclass
from enum import IntEnum
from typing import Final

RANDOM_SEED: Final[int] = 42
DEFAULT_NUM_DEVICES: Final[int] = 5
MIN_NUM_DEVICES: Final[int] = 2
MAX_STEPS_PER_EPISODE: Final[int] = 100

class OffloadAction(IntEnum):
    LOCAL = 0
    EDGE = 1
    CLOUD = 2

ACTION_NAMES: Final[dict[int, str]] = {
    OffloadAction.LOCAL: "Local",
    OffloadAction.EDGE: "Edge",
    OffloadAction.CLOUD: "Cloud",
}
NUM_ACTIONS: Final[int] = 3

OBSERVATION_FEATURES: Final[tuple[str, ...]] = (
    "task_size_mb", "cpu_cycles_giga", "deadline_ms",
    "battery_fraction", "local_cpu_ghz", "edge_load_fraction",
    "edge_network_latency_ms", "uplink_bandwidth_mbps",
    "cloud_extra_latency_ms",
)
OBSERVATION_DIM: Final[int] = len(OBSERVATION_FEATURES)

@dataclass(frozen=True)
class DeviceConfig:
    local_cpu_ghz: float = 2.0
    local_power_w: float = 3.0
    battery_capacity_j: float = 200.0
    initial_battery_fraction: float = 1.0
    uplink_bandwidth_mbps: float = 80.0
    radio_power_w: float = 1.5
    edge_network_latency_ms: float = 10.0

@dataclass(frozen=True)
class EdgeConfig:
    cpu_capacity_gcycles_per_s: float = 40.0
    # Background utilization from workloads outside this simulation.
    initial_load_fraction: float = 0.20
    # Fixed interval used to convert this step's CPU work into utilization.
    measurement_window_s: float = 1.0
    max_load_fraction: float = 1.0

@dataclass(frozen=True)
class CloudConfig:
    cpu_capacity_gcycles_per_s: float = 100.0
    cloud_extra_latency_ms: float = 40.0

@dataclass(frozen=True)
class TaskConfig:
    min_size_mb: float = 0.5
    max_size_mb: float = 5.0
    min_cpu_cycles_giga: float = 0.2
    max_cpu_cycles_giga: float = 2.0
    min_deadline_ms: float = 150.0
    max_deadline_ms: float = 1200.0
    energy_budget_j: float = 3.0

@dataclass(frozen=True)
class RewardWeights:
    latency: float = 0.40
    energy: float = 0.20
    deadline_violation: float = 1.00
    edge_load: float = 0.10
    # Energy penalty is scaled by 1 + multiplier * (1 - battery_fraction), so a
    # drained battery makes energy-hungry local execution more costly.
    low_battery_energy_multiplier: float = 2.0

@dataclass(frozen=True)
class SimulationConfig:
    num_devices: int = DEFAULT_NUM_DEVICES
    max_steps_per_episode: int = MAX_STEPS_PER_EPISODE
    random_seed: int = RANDOM_SEED
    device: DeviceConfig = DeviceConfig()
    edge: EdgeConfig = EdgeConfig()
    cloud: CloudConfig = CloudConfig()
    task: TaskConfig = TaskConfig()
    reward: RewardWeights = RewardWeights()

DEFAULT_CONFIG: Final[SimulationConfig] = SimulationConfig()
LATENCY_RATIO_CAP: Final[float] = 2.0
ENERGY_RATIO_CAP: Final[float] = 2.0
