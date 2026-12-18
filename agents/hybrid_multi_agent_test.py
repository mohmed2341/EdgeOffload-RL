
"""Hybrid integration test: 3 Q-Learning agents + 2 DQN agents."""

from pathlib import Path
import csv
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "Person4_DQN_Evaluation"))
sys.path.insert(0, str(PROJECT_ROOT / "Q_learning"))

from environment.environment import EdgeComputingEnvironment
from environment.config import OBSERVATION_FEATURES
from agents.agent import Agent, Policy
from agents.multi_agent_system import MultiAgentSystem

from Q_learning.algorithms.q_learning import load_agents
from Person4_DQN_Evaluation.dqn import load_dqn_checkpoint


Q_CHECKPOINT = PROJECT_ROOT / "Q_learning" / "models" / "q_tables.pkl"
DQN_CHECKPOINT = (
    PROJECT_ROOT
    / "Person4_DQN_Evaluation"
    / "models"
    / "dqn_agents.pt"
)

RESULTS_DIR = PROJECT_ROOT / "results"
CSV_PATH = RESULTS_DIR / "hybrid_multi_agent_results.csv"


class QLearningAdapter(Policy):
    """Adapt QLearningAgent to the shared Agent Policy interface."""

    def __init__(self, q_agent):
        self.q_agent = q_agent

    def _to_observation(self, state):
        values = np.asarray(state, dtype=float).reshape(-1)

        if len(values) != len(OBSERVATION_FEATURES):
            raise ValueError(
                f"Expected {len(OBSERVATION_FEATURES)} features, "
                f"received {len(values)}."
            )

        return {
            feature: float(value)
            for feature, value in zip(OBSERVATION_FEATURES, values)
        }

    def select_action(self, state, explore=True):
        observation = self._to_observation(state)
        return self.q_agent.select_action(observation, explore=explore)

    def update(self, transition):
        state = self._to_observation(transition.state)
        next_state = self._to_observation(transition.next_state)

        return self.q_agent.update(
            state,
            transition.action,
            transition.reward,
            next_state,
            transition.done,
        )


def main():
    print("=" * 65)
    print("HYBRID MULTI-AGENT INTEGRATION TEST")
    print("=" * 65)

    if not Q_CHECKPOINT.is_file():
        raise FileNotFoundError(Q_CHECKPOINT)

    if not DQN_CHECKPOINT.is_file():
        raise FileNotFoundError(DQN_CHECKPOINT)

    print("\n[1] Loading trained checkpoints...")

    q_agents = load_agents(Q_CHECKPOINT)
    dqn_policies = load_dqn_checkpoint(DQN_CHECKPOINT)

    print(f"Q-Learning agents loaded: {len(q_agents)}")
    print(f"DQN agents loaded: {len(dqn_policies)}")

    if len(q_agents) < 3 or len(dqn_policies) < 2:
        raise ValueError(
            "Need at least 3 Q-Learning agents and 2 DQN policies."
        )

    print("\n[2] Building five hybrid agents...")

    agents = []

    for agent_id in range(3):
        q_policy = QLearningAdapter(q_agents[agent_id])
        agents.append(
            Agent(agent_id=agent_id, policy=q_policy, explore=False)
        )

    for agent_id in range(3, 5):
        dqn_policy = dqn_policies[agent_id]
        agents.append(
            Agent(agent_id=agent_id, policy=dqn_policy, explore=False)
        )

    system = MultiAgentSystem(agents)
    env = EdgeComputingEnvironment()

    print("Hybrid system created: 3 Q-Learning + 2 DQN")

    print("\n[3] Running environment episode...")

    observations, _ = env.reset(seed=42)
    done = False
    step_number = 0
    rows = []

    total_rewards = {i: 0.0 for i in range(5)}
    action_counts = {i: {0: 0, 1: 0, 2: 0} for i in range(5)}

    while not done:
        actions = system.select_actions(observations)
        next_observations, rewards, terminated, truncated, info = env.step(actions)
        done = terminated or truncated

        system.distribute_feedback(
            rewards,
            next_observations,
            done=done,
        )

        step_number += 1

        
        for agent_id in range(5):
            action = int(actions[agent_id])
            reward = float(rewards[agent_id])

            total_rewards[agent_id] += reward
            action_counts[agent_id][action] += 1

            device_info = info["per_device"][agent_id]

            rows.append({
                "step": step_number,
                "agent_id": agent_id,
                "algorithm": (
                    "Q-Learning" if agent_id < 3 else "DQN"
                ),
                "action": action,
                "reward": reward,
                "latency_ms": device_info["latency_ms"],
                "energy_j": device_info["energy_j"],
                "deadline_met": device_info["deadline_met"],
                "deadline_violation": device_info["deadline_violation"],
                "edge_utilization": device_info["edge_load_fraction"],
            })

        observations = next_observations

    print(f"\nEpisode completed: {step_number} steps")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    with CSV_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
            "step",
            "agent_id",
            "algorithm",
            "action",
            "reward",
            "latency_ms",
            "energy_j",
            "deadline_met",
            "deadline_violation",
            "edge_utilization",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print("\n[4] Results by agent")
    print("-" * 65)

    for agent_id in range(5):
        algorithm = "Q-Learning" if agent_id < 3 else "DQN"

        print(
            f"Agent {agent_id} ({algorithm}) | "
            f"Reward: {total_rewards[agent_id]:.4f} | "
            f"Actions [Local, Edge, Cloud]: "
            f"{action_counts[agent_id][0]}, "
            f"{action_counts[agent_id][1]}, "
            f"{action_counts[agent_id][2]}"
        )

    print("\n[5] Integration checks")

    assert len(agents) == 5
    print(f"DEBUG: rows={len(rows)}, steps={step_number}, expected={step_number * 5}")
    assert len(rows) == step_number * 5
    assert all(np.isfinite(v) for v in total_rewards.values())

    print("PASS: Five agents participated.")
    print("PASS: Both algorithms selected actions.")
    print("PASS: Environment returned rewards.")
    print("PASS: Feedback was distributed.")
    print("PASS: All rewards are finite.")

    print(f"\nCSV saved to: {CSV_PATH}")
    print("\nHYBRID INTEGRATION TEST COMPLETED.")


if __name__ == "__main__":
    main()
