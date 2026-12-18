"""End-to-end demo: task input -> agent decision -> measured outcome.

Loads the trained Q-Learning and DQN agents (3 Q-Learning + 2 DQN devices),
runs a short episode in the shared Edge Computing environment and prints, for
every device and step, the task it received, the offloading action it chose and
the outcome measured by the environment. The same table is written to
``results/end_to_end_demo.md`` as evidence.

Usage:  python demo.py [--steps 5] [--seed 42]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for sub in ("", "Person4_DQN_Evaluation", "Q_learning"):
    sys.path.insert(0, str(ROOT / sub) if sub else str(ROOT))

from agents.agent import Agent  # noqa: E402
from agents.hybrid_multi_agent_test import QLearningAdapter  # noqa: E402
from agents.multi_agent_system import MultiAgentSystem  # noqa: E402
from environment.config import ACTION_NAMES  # noqa: E402
from environment.environment import EdgeComputingEnvironment  # noqa: E402
from Person4_DQN_Evaluation.dqn import load_dqn_checkpoint  # noqa: E402
from Q_learning.algorithms.q_learning import load_agents  # noqa: E402


def build_system() -> MultiAgentSystem:
    q_agents = load_agents(ROOT / "Q_learning" / "models" / "q_tables.pkl")
    dqn = load_dqn_checkpoint(ROOT / "Person4_DQN_Evaluation" / "models" / "dqn_agents.pt")
    agents = []
    for i in range(5):
        policy = QLearningAdapter(q_agents[i]) if i < 3 else dqn[i]
        agents.append(Agent(agent_id=i, policy=policy, explore=False))
    return MultiAgentSystem(agents)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    system, env = build_system(), EdgeComputingEnvironment()
    obs, _ = env.reset(seed=args.seed)
    lines = [
        "# End-to-End Demo: task input -> offloading decision -> measured outcome",
        "",
        f"Seed {args.seed}. Devices 0-2 use Q-Learning, devices 3-4 use DQN (greedy, no exploration).",
        "",
        "| Step | Device | Algo | Task size (MB) | CPU (Gcyc) | Deadline (ms) | Battery | Edge load "
        "| Action | Latency (ms) | Energy (J) | Deadline met | Reward |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for step in range(1, args.steps + 1):
        actions = system.select_actions(obs)
        next_obs, rewards, terminated, truncated, info = env.step(actions)
        for i in range(env.num_devices):
            o, r = obs[i], info["per_device"][i]
            lines.append(
                f"| {step} | {i} | {'Q-Learning' if i < 3 else 'DQN'} | {o['task_size_mb']:.2f} "
                f"| {o['cpu_cycles_giga']:.2f} | {o['deadline_ms']:.0f} | {o['battery_fraction']:.2f} "
                f"| {o['edge_load_fraction']:.2f} | {ACTION_NAMES[actions[i]]} | {r['latency_ms']:.1f} "
                f"| {r['energy_j']:.2f} | {'yes' if r['deadline_met'] else 'NO'} | {rewards[i]:.3f} |"
            )
        m = info["metrics"]
        lines.append(
            f"| {step} | all | - | - | - | - | - | - | edge users={m['edge_tasks_count']} "
            f"| avg {m['average_latency_ms']:.1f} | avg {m['average_energy_j']:.2f} "
            f"| violations {m['deadline_violation_rate']:.0%} | edge util {m['edge_utilization']:.2f} |"
        )
        system.distribute_feedback(rewards, next_obs, done=bool(terminated or truncated))
        obs = next_obs

    text = "\n".join(lines) + "\n"
    print(text)
    out = ROOT / "results" / "end_to_end_demo.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"Saved evidence to {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
