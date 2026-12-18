"""Tabular Q-Learning implementation for Multi-Device Edge Task Offloading."""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import asdict, dataclass, field
import math
from pathlib import Path
import pickle
from typing import Any, Mapping

import numpy as np

from .env_compat import load_environment_modules

_config_mod, _ = load_environment_modules()
NUM_ACTIONS: int = _config_mod.NUM_ACTIONS
OBSERVATION_FEATURES: tuple[str, ...] = _config_mod.OBSERVATION_FEATURES
OffloadAction = _config_mod.OffloadAction
RANDOM_SEED: int = _config_mod.RANDOM_SEED

DiscreteState = tuple[int, ...]


def default_feature_bin_edges() -> dict[str, tuple[float, ...]]:
    """Return default discretization bin edges for all 9 observation features.

    Features that vary every step (task size, CPU cycles, deadline, and edge load)
    receive finer bins concentrated around decision boundaries, while features that
    are constant or near-constant under DEFAULT_CONFIG use coarse threshold bins so
    they add zero unnecessary state-space growth by default while still adapting if
    environment parameters are changed.
    """
    return {
        "task_size_mb": (0.9, 1.4, 2.0, 3.0, 4.0),
        "cpu_cycles_giga": (0.5, 0.85, 1.2, 1.55),
        "deadline_ms": (350.0, 550.0, 750.0, 950.0),
        "battery_fraction": (0.25, 0.60),
        "local_cpu_ghz": (1.5, 3.0),
        "edge_load_fraction": (0.30, 0.55),
        "edge_network_latency_ms": (15.0, 30.0),
        "uplink_bandwidth_mbps": (10.0, 30.0),
        "cloud_extra_latency_ms": (25.0, 60.0),
    }


@dataclass(frozen=True)
class DiscretizationConfig:
    """Configurable discretization boundaries for continuous observations."""

    bin_edges: dict[str, tuple[float, ...]] = field(
        default_factory=default_feature_bin_edges
    )

    def __post_init__(self) -> None:
        normalized: dict[str, tuple[float, ...]] = {}
        missing = [f for f in OBSERVATION_FEATURES if f not in self.bin_edges]
        if missing:
            raise ValueError(f"Missing discretization edges for features: {missing}")

        for feature in OBSERVATION_FEATURES:
            raw_edges = self.bin_edges[feature]
            edges = tuple(float(x) for x in raw_edges)
            for idx, edge in enumerate(edges):
                if not math.isfinite(edge):
                    raise ValueError(
                        f"Bin edge for '{feature}' must be finite, got {edge}."
                    )
                if idx > 0 and edge <= edges[idx - 1]:
                    raise ValueError(
                        f"Bin edges for '{feature}' must be strictly increasing, "
                        f"got {edges}."
                    )
            normalized[feature] = edges
        object.__setattr__(self, "bin_edges", normalized)

    def to_dict(self) -> dict[str, list[float]]:
        """Serialize bin edges to JSON-compatible lists."""
        return {k: list(v) for k, v in self.bin_edges.items()}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DiscretizationConfig:
        """Reconstruct DiscretizationConfig from serialized dictionary."""
        return cls(bin_edges={k: tuple(float(x) for x in v) for k, v in data.items()})


class StateDiscretizer:
    """Convert continuous 9-feature observation dictionaries into discrete tuples."""

    def __init__(self, config: DiscretizationConfig | None = None) -> None:
        self.config = config if config is not None else DiscretizationConfig()
        self.feature_order: tuple[str, ...] = OBSERVATION_FEATURES
        self._ordered_edges: tuple[tuple[str, tuple[float, ...]], ...] = tuple(
            (feature, self.config.bin_edges[feature]) for feature in self.feature_order
        )

    def discretize_feature(self, feature_name: str, value: float) -> int:
        """Map a single continuous feature value to its discrete bin index."""
        if feature_name not in self.config.bin_edges:
            raise KeyError(f"Unknown observation feature: '{feature_name}'.")
        numeric = float(value)
        if math.isnan(numeric):
            raise ValueError(f"Observation feature '{feature_name}' is NaN.")
        edges = self.config.bin_edges[feature_name]
        return bisect_right(edges, numeric)

    def discretize(self, observation: Mapping[str, float]) -> DiscreteState:
        """Convert an observation dictionary into a hashable discrete state tuple."""
        bins: list[int] = []
        for feature, edges in self._ordered_edges:
            if feature not in observation:
                missing = [f for f in self.feature_order if f not in observation]
                raise KeyError(f"Observation is missing required features: {missing}")
            numeric = float(observation[feature])
            if math.isnan(numeric):
                raise ValueError(f"Observation feature '{feature}' is NaN.")
            bins.append(bisect_right(edges, numeric))
        return tuple(bins)

    def num_bins_per_feature(self) -> dict[str, int]:
        """Return number of discrete bins configured for each observation feature."""
        return {
            feature: len(self.config.bin_edges[feature]) + 1
            for feature in self.feature_order
        }

    def theoretical_state_space_size(self) -> int:
        """Return total Cartesian product of all configured feature bins."""
        total = 1
        for count in self.num_bins_per_feature().values():
            total *= count
        return total


@dataclass(frozen=True)
class QLearningConfig:
    """Hyperparameters for tabular Q-Learning agents."""

    learning_rate: float = 0.05
    discount_factor: float = 0.95
    epsilon_start: float = 1.0
    epsilon_min: float = 0.05
    epsilon_decay: float = 0.998
    initial_q_value: float = 0.0
    num_actions: int = NUM_ACTIONS

    def __post_init__(self) -> None:
        if not (0.0 < self.learning_rate <= 1.0):
            raise ValueError(f"learning_rate must be in (0, 1], got {self.learning_rate}.")
        if not (0.0 <= self.discount_factor <= 1.0):
            raise ValueError(
                f"discount_factor must be in [0, 1], got {self.discount_factor}."
            )
        if not (0.0 <= self.epsilon_min <= self.epsilon_start <= 1.0):
            raise ValueError(
                "Must satisfy 0 <= epsilon_min <= epsilon_start <= 1, "
                f"got min={self.epsilon_min}, start={self.epsilon_start}."
            )
        if not (0.0 < self.epsilon_decay <= 1.0):
            raise ValueError(f"epsilon_decay must be in (0, 1], got {self.epsilon_decay}.")
        if not math.isfinite(self.initial_q_value):
            raise ValueError("initial_q_value must be finite.")
        if self.num_actions < 1:
            raise ValueError(f"num_actions must be >= 1, got {self.num_actions}.")

    def to_dict(self) -> dict[str, Any]:
        """Serialize QLearningConfig to a plain dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> QLearningConfig:
        """Reconstruct QLearningConfig from a dictionary."""
        return cls(**dict(data))


class QLearningAgent:
    """Independent tabular Q-Learning agent with sparse state storage."""

    def __init__(
        self,
        agent_id: int = 0,
        config: QLearningConfig | None = None,
        discretizer: StateDiscretizer | None = None,
        seed: int | None = RANDOM_SEED,
    ) -> None:
        self.agent_id = int(agent_id)
        self.config = config if config is not None else QLearningConfig()
        self.discretizer = discretizer if discretizer is not None else StateDiscretizer()
        self.num_actions = self.config.num_actions
        self.epsilon = float(self.config.epsilon_start)
        self.q_table: dict[DiscreteState, np.ndarray] = {}
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def set_seed(self, seed: int | None) -> None:
        """Reset the agent's random number generator."""
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def discretize_state(self, observation: Mapping[str, float]) -> DiscreteState:
        """Discretize a continuous observation dictionary."""
        return self.discretizer.discretize(observation)

    def _resolve_state(
        self, state_or_obs: DiscreteState | Mapping[str, float]
    ) -> DiscreteState:
        if isinstance(state_or_obs, Mapping):
            return self.discretize_state(state_or_obs)
        if not isinstance(state_or_obs, tuple):
            raise TypeError(
                "State must be a DiscreteState tuple or an observation mapping, "
                f"got {type(state_or_obs).__name__}."
            )
        return state_or_obs

    def _ensure_state(self, state: DiscreteState) -> np.ndarray:
        if state not in self.q_table:
            self.q_table[state] = np.full(
                self.num_actions,
                self.config.initial_q_value,
                dtype=np.float64,
            )
        return self.q_table[state]

    def get_q_values(
        self, state_or_obs: DiscreteState | Mapping[str, float]
    ) -> np.ndarray:
        """Return a copy of Q-values for a state without mutating an unseen state."""
        state = self._resolve_state(state_or_obs)
        if state in self.q_table:
            return self.q_table[state].copy()
        return np.full(self.num_actions, self.config.initial_q_value, dtype=np.float64)

    def select_action(
        self,
        state_or_obs: DiscreteState | Mapping[str, float],
        explore: bool = True,
    ) -> int:
        """Select an action using epsilon-greedy exploration/exploitation."""
        state = self._resolve_state(state_or_obs)
        if explore and float(self.rng.random()) < self.epsilon:
            return int(self.rng.integers(self.num_actions))

        q_values = (
            self.q_table[state]
            if state in self.q_table
            else np.full(self.num_actions, self.config.initial_q_value, dtype=np.float64)
        )
        max_q = float(np.max(q_values))
        best_actions = np.flatnonzero(np.abs(q_values - max_q) <= 1e-12)
        if len(best_actions) == 1:
            return int(best_actions[0])
        return int(self.rng.choice(best_actions))

    def update(
        self,
        state_or_obs: DiscreteState | Mapping[str, float],
        action: int,
        reward: float,
        next_state_or_obs: DiscreteState | Mapping[str, float] | None,
        done: bool,
    ) -> float:
        """Apply the standard Q-Learning Bellman update and return TD error."""
        action_int = int(action)
        if not (0 <= action_int < self.num_actions):
            raise ValueError(
                f"Action {action} out of bounds for num_actions={self.num_actions}."
            )
        reward_val = float(reward)
        if not math.isfinite(reward_val):
            raise ValueError(f"Reward must be finite, got {reward}.")

        state = self._resolve_state(state_or_obs)
        q_values = self._ensure_state(state)

        if done:
            td_target = reward_val
        else:
            if next_state_or_obs is None:
                raise ValueError("next_state_or_obs cannot be None when done=False.")
            next_state = self._resolve_state(next_state_or_obs)
            if next_state in self.q_table:
                next_max_q = float(np.max(self.q_table[next_state]))
            else:
                next_max_q = self.config.initial_q_value
            td_target = reward_val + self.config.discount_factor * next_max_q

        td_error = td_target - float(q_values[action_int])
        q_values[action_int] += self.config.learning_rate * td_error
        return float(td_error)

    def decay_epsilon(self) -> float:
        """Multiplicatively decay exploration rate down to epsilon_min."""
        self.epsilon = max(
            self.config.epsilon_min,
            self.epsilon * self.config.epsilon_decay,
        )
        return float(self.epsilon)

    def num_states_visited(self) -> int:
        """Return the number of distinct discrete states stored in the sparse Q-table."""
        return len(self.q_table)

    def reset_q_table(self) -> None:
        """Clear learned Q-values and reset epsilon to epsilon_start."""
        self.q_table.clear()
        self.epsilon = float(self.config.epsilon_start)

    def to_state_dict(self) -> dict[str, Any]:
        """Export agent state for serialization."""
        return {
            "agent_id": self.agent_id,
            "config": self.config.to_dict(),
            "discretization": self.discretizer.config.to_dict(),
            "epsilon": float(self.epsilon),
            "seed": self.seed,
            "q_table": {state: values.tolist() for state, values in self.q_table.items()},
        }

    @classmethod
    def from_state_dict(cls, payload: Mapping[str, Any]) -> QLearningAgent:
        """Restore a QLearningAgent from a serialized state dictionary."""
        config = QLearningConfig.from_dict(payload["config"])
        disc_config = DiscretizationConfig.from_dict(payload["discretization"])
        agent = cls(
            agent_id=int(payload["agent_id"]),
            config=config,
            discretizer=StateDiscretizer(disc_config),
            seed=payload.get("seed"),
        )
        agent.epsilon = float(payload["epsilon"])
        agent.q_table = {
            tuple(int(x) for x in state): np.asarray(values, dtype=np.float64)
            for state, values in payload["q_table"].items()
        }
        return agent


class MultiAgentQLearningCoordinator:
    """Manage independent Q-Learning agents interacting in a shared environment."""

    def __init__(
        self,
        num_agents: int,
        config: QLearningConfig | None = None,
        discretizer: StateDiscretizer | None = None,
        seed: int = RANDOM_SEED,
    ) -> None:
        if num_agents < 1:
            raise ValueError(f"num_agents must be >= 1, got {num_agents}.")
        self.num_agents = int(num_agents)
        self.config = config if config is not None else QLearningConfig()
        self.discretizer = discretizer if discretizer is not None else StateDiscretizer()
        self.seed = int(seed)
        self.agents: dict[int, QLearningAgent] = {
            device_id: QLearningAgent(
                agent_id=device_id,
                config=self.config,
                discretizer=self.discretizer,
                seed=self.seed + device_id,
            )
            for device_id in range(self.num_agents)
        }

    def discretize_observations(
        self,
        observations: Mapping[int, Mapping[str, float]],
    ) -> dict[int, DiscreteState]:
        """Discretize observations for all devices once per step."""
        return {
            device_id: self.agents[device_id].discretize_state(observations[device_id])
            for device_id in range(self.num_agents)
        }

    def select_actions(
        self,
        observations: Mapping[int, DiscreteState | Mapping[str, float]],
        explore: bool = True,
    ) -> dict[int, int]:
        """Collect independent offloading actions for all devices."""
        return {
            device_id: self.agents[device_id].select_action(
                observations[device_id], explore=explore
            )
            for device_id in range(self.num_agents)
        }

    def update_all(
        self,
        observations: Mapping[int, DiscreteState | Mapping[str, float]],
        actions: Mapping[int, int],
        rewards: Mapping[int, float],
        next_observations: Mapping[int, DiscreteState | Mapping[str, float]],
        done: bool,
    ) -> dict[int, float]:
        """Update each agent independently from its own transition."""
        return {
            device_id: self.agents[device_id].update(
                observations[device_id],
                actions[device_id],
                rewards[device_id],
                next_observations[device_id],
                done=done,
            )
            for device_id in range(self.num_agents)
        }

    def decay_epsilon_all(self) -> float:
        """Decay exploration rate across all agents and return the shared rate."""
        epsilons = [agent.decay_epsilon() for agent in self.agents.values()]
        return float(np.mean(epsilons))

    def average_states_visited(self) -> float:
        """Return average number of discrete states stored across all agents."""
        return float(np.mean([a.num_states_visited() for a in self.agents.values()]))

    def save(self, filepath: str | Path) -> Path:
        """Persist all agents' Q-tables and metadata to a pickle file."""
        return save_agents(self.agents, filepath)

    @classmethod
    def load(cls, filepath: str | Path) -> MultiAgentQLearningCoordinator:
        """Load trained agents into a coordinator from a pickle file."""
        agents = load_agents(filepath)
        if not agents:
            raise ValueError(f"No agents found in {filepath}.")
        first = agents[0]
        coordinator = cls(
            num_agents=len(agents),
            config=first.config,
            discretizer=first.discretizer,
            seed=first.seed if first.seed is not None else RANDOM_SEED,
        )
        coordinator.agents = agents
        return coordinator


def save_agents(agents: Mapping[int, QLearningAgent], filepath: str | Path) -> Path:
    """Save a mapping of device_id -> QLearningAgent to disk via pickle."""
    target = Path(filepath)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": 1,
        "num_agents": len(agents),
        "agents": {
            int(device_id): agent.to_state_dict()
            for device_id, agent in sorted(agents.items())
        },
    }
    with target.open("wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
    return target


def load_agents(filepath: str | Path) -> dict[int, QLearningAgent]:
    """Load a mapping of device_id -> QLearningAgent from disk."""
    source = Path(filepath)
    if not source.is_file():
        raise FileNotFoundError(f"Saved Q-table file not found: {source}")
    with source.open("rb") as handle:
        payload = pickle.load(handle)
    if not isinstance(payload, Mapping) or "agents" not in payload:
        raise ValueError(f"Invalid Q-table file format in {source}.")
    return {
        int(device_id): QLearningAgent.from_state_dict(agent_data)
        for device_id, agent_data in payload["agents"].items()
    }
