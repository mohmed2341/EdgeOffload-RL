"""Multi-device Edge Computing simulation environment."""
from __future__ import annotations
from typing import Any
import numpy as np
from .config import (
    DEFAULT_CONFIG, SimulationConfig, OffloadAction,
    OBSERVATION_FEATURES, LATENCY_RATIO_CAP, ENERGY_RATIO_CAP,
)

class EdgeComputingEnvironment:
    """Simulate task execution locally, at a shared Edge server, or in Cloud."""

    def __init__(self, config: SimulationConfig = DEFAULT_CONFIG):
        if config.num_devices < 2:
            raise ValueError("At least two devices are required.")
        if config.max_steps_per_episode < 1:
            raise ValueError("max_steps_per_episode must be at least 1.")
        if config.edge.cpu_capacity_gcycles_per_s <= 0:
            raise ValueError("Edge CPU capacity must be positive.")
        if config.edge.measurement_window_s <= 0:
            raise ValueError("Edge utilization measurement window must be positive.")
        if not (0.0 <= config.edge.initial_load_fraction <= config.edge.max_load_fraction <= 1.0):
            raise ValueError("Edge utilization fractions must satisfy 0 <= initial <= max <= 1.")
        self.config = config
        self.num_devices = config.num_devices
        self.rng = np.random.default_rng(config.random_seed)
        self.current_step = 0
        self.edge_load_fraction = config.edge.initial_load_fraction
        self.battery = np.zeros(self.num_devices, dtype=float)
        self.tasks: list[dict[str, float]] = []

    def _generate_task(self) -> dict[str, float]:
        t = self.config.task
        return {
            "task_size_mb": float(self.rng.uniform(t.min_size_mb, t.max_size_mb)),
            "cpu_cycles_giga": float(self.rng.uniform(t.min_cpu_cycles_giga, t.max_cpu_cycles_giga)),
            "deadline_ms": float(self.rng.uniform(t.min_deadline_ms, t.max_deadline_ms)),
        }

    def _get_observation(self, device_id: int) -> dict[str, float]:
        d, c, task = self.config.device, self.config.cloud, self.tasks[device_id]
        values = {
            **task,
            "battery_fraction": float(np.clip(self.battery[device_id] / d.battery_capacity_j, 0.0, 1.0)),
            "local_cpu_ghz": d.local_cpu_ghz,
            "edge_load_fraction": self.edge_load_fraction,
            "edge_network_latency_ms": d.edge_network_latency_ms,
            "uplink_bandwidth_mbps": d.uplink_bandwidth_mbps,
            "cloud_extra_latency_ms": c.cloud_extra_latency_ms,
        }
        return {key: float(values[key]) for key in OBSERVATION_FEATURES}

    def _get_observations(self):
        return {i: self._get_observation(i) for i in range(self.num_devices)}

    def reset(self, seed: int | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.current_step = 0
        self.edge_load_fraction = self.config.edge.initial_load_fraction
        self.battery = np.full(
            self.num_devices,
            self.config.device.battery_capacity_j * self.config.device.initial_battery_fraction,
            dtype=float,
        )
        self.tasks = [self._generate_task() for _ in range(self.num_devices)]
        return self._get_observations(), {
            "num_devices": self.num_devices,
            "step": self.current_step,
            "message": "Environment reset successfully.",
        }

    def _calculate_local(self, task):
        d = self.config.device
        latency_ms = 1000.0 * task["cpu_cycles_giga"] / d.local_cpu_ghz
        energy_j = d.local_power_w * latency_ms / 1000.0
        return latency_ms, energy_j

    def _calculate_edge(self, task, number_of_edge_tasks):
        d, edge = self.config.device, self.config.edge
        tx_ms = 8000.0 * task["task_size_mb"] / d.uplink_bandwidth_mbps
        capacity = edge.cpu_capacity_gcycles_per_s / max(1, number_of_edge_tasks)
        execution_ms = 1000.0 * task["cpu_cycles_giga"] / capacity
        return (
            tx_ms + d.edge_network_latency_ms + execution_ms,
            d.radio_power_w * tx_ms / 1000.0,
        )

    def _calculate_cloud(self, task, number_of_cloud_tasks):
        d, cloud = self.config.device, self.config.cloud
        tx_ms = 8000.0 * task["task_size_mb"] / d.uplink_bandwidth_mbps
        capacity = cloud.cpu_capacity_gcycles_per_s / max(1, number_of_cloud_tasks)
        execution_ms = 1000.0 * task["cpu_cycles_giga"] / capacity
        return (
            tx_ms + d.edge_network_latency_ms + cloud.cloud_extra_latency_ms + execution_ms,
            d.radio_power_w * tx_ms / 1000.0,
        )

    def _calculate_reward(self, latency_ms, energy_j, deadline_ms, edge_load, battery_fraction=1.0):
        w = self.config.reward
        latency_ratio = min(latency_ms / deadline_ms, LATENCY_RATIO_CAP)
        energy_ratio = min(energy_j / self.config.task.energy_budget_j, ENERGY_RATIO_CAP)
        missed = float(latency_ms > deadline_ms)
        battery_scale = 1.0 + w.low_battery_energy_multiplier * (1.0 - battery_fraction)
        return float(
            1.0 - w.latency * latency_ratio - w.energy * battery_scale * energy_ratio
            - w.deadline_violation * missed - w.edge_load * edge_load
        )

    def step(self, actions: dict[int, int]):
        expected = set(range(self.num_devices))
        if set(actions) != expected:
            raise ValueError(f"Actions must contain exactly device IDs {sorted(expected)}.")
        normalized = {}
        for device_id, action in actions.items():
            try:
                normalized[device_id] = OffloadAction(action)
            except (ValueError, TypeError) as exc:
                raise ValueError(f"Invalid action {action} for device {device_id}.") from exc

        edge_users = [i for i, a in normalized.items() if a == OffloadAction.EDGE]
        cloud_users = [i for i, a in normalized.items() if a == OffloadAction.CLOUD]
        edge_count, cloud_count = max(1, len(edge_users)), max(1, len(cloud_users))
        edge_work = sum(self.tasks[i]["cpu_cycles_giga"] for i in edge_users)
        edge = self.config.edge
        # Average Edge CPU utilization over the configured measurement window:
        # background utilization + (CPU work / available CPU work in the window).
        # Giga-cycles / (Giga-cycles per second * seconds) is dimensionless.
        window_capacity_gcycles = (
            edge.cpu_capacity_gcycles_per_s * edge.measurement_window_s
        )
        workload_utilization = edge_work / window_capacity_gcycles
        self.edge_load_fraction = float(np.clip(
            edge.initial_load_fraction + workload_utilization,
            0.0,
            edge.max_load_fraction,
        ))

        rewards, per_device = {}, {}
        total_latency = total_energy = 0.0
        missed_count = 0
        for i in range(self.num_devices):
            task, action = self.tasks[i], normalized[i]
            if action == OffloadAction.LOCAL:
                latency, energy = self._calculate_local(task)
            elif action == OffloadAction.EDGE:
                latency, energy = self._calculate_edge(task, edge_count)
            else:
                latency, energy = self._calculate_cloud(task, cloud_count)

            missed = latency > task["deadline_ms"]
            battery_fraction = float(np.clip(self.battery[i] / self.config.device.battery_capacity_j, 0.0, 1.0))
            reward = self._calculate_reward(
                latency, energy, task["deadline_ms"], self.edge_load_fraction, battery_fraction
            )
            self.battery[i] = max(0.0, self.battery[i] - energy)
            rewards[i] = reward
            per_device[i] = {
                "action_name": action.name,
                "latency_ms": float(latency),
                "energy_j": float(energy),
                "deadline_met": not missed,
                "deadline_violation": bool(missed),
                "edge_load_fraction": self.edge_load_fraction,
                "reward": reward,
            }
            total_latency += latency
            total_energy += energy
            missed_count += int(missed)

        self.current_step += 1
        terminated = False
        truncated = self.current_step >= self.config.max_steps_per_episode
        metrics = {
            "average_latency_ms": total_latency / self.num_devices,
            "total_energy_j": total_energy,
            "average_energy_j": total_energy / self.num_devices,
            "deadline_violation_rate": missed_count / self.num_devices,
            "edge_utilization": self.edge_load_fraction,
            "edge_tasks_count": len(edge_users),
        }
        info = {"step": self.current_step, "per_device": per_device, "metrics": metrics}
        self.tasks = [self._generate_task() for _ in range(self.num_devices)]
        return self._get_observations(), rewards, terminated, truncated, info
