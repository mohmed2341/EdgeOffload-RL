"""Run reproducible multi-agent interaction scenarios and write the real
results to ``results/agent_interaction_results.md``.

Run from the project root:
    python -m agents.run_interaction_scenarios

Every number in the output file comes from actually running the code below
with a fixed seed. Nothing is typed in by hand.
"""
from __future__ import annotations

import csv
import platform
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from agents.agent import Agent, FixedActionPolicy, RandomPolicy
from agents.multi_agent_system import EpisodeLog, MultiAgentSystem, StepResult
from environment.config import DEFAULT_CONFIG, OBSERVATION_FEATURES, OffloadAction, SimulationConfig
from environment.environment import EdgeComputingEnvironment

SEED = 42
PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = PROJECT_ROOT / "results" / "agent_interaction_results.md"
DECISION_LOG_PATH = PROJECT_ROOT / "results" / "agent_decision_log.csv"
Q_CHECKPOINT = PROJECT_ROOT / "Q_learning" / "models" / "q_tables.pkl"
DQN_CHECKPOINT = PROJECT_ROOT / "Person4_DQN_Evaluation" / "models" / "dqn_agents.pt"

DECISION_LOG_COLUMNS: Tuple[str, ...] = (
    "step",
    "agent_id",
    "algorithm",
    *OBSERVATION_FEATURES,
    "action",
    "action_name",
    "reward",
    "latency_ms",
    "energy_j",
    "deadline_met",
    "edge_utilization_after_step",
)


def fixed_system(actions: Sequence[int]) -> MultiAgentSystem:
    """One agent per entry, each always choosing the given action."""
    return MultiAgentSystem(
        [Agent(i, FixedActionPolicy(a)) for i, a in enumerate(actions)]
    )


def random_system(seed: int = SEED, num_agents: int = 5) -> MultiAgentSystem:
    """Agents with independent, seeded random policies."""
    return MultiAgentSystem(
        [Agent(i, RandomPolicy(seed=seed + i)) for i in range(num_agents)]
    )


def one_step(system: MultiAgentSystem) -> Tuple[StepResult, dict]:
    """Run exactly one step on the first task batch for ``SEED``."""
    env = EdgeComputingEnvironment()
    observations, _ = env.reset(seed=SEED)
    return system.step(env, observations), observations


def markdown_table(headers: List[str], rows: List[List[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def scenario_independent_decisions() -> str:
    actions = [1, 0, 2, 1, 0]
    result, _ = one_step(fixed_system(actions))
    rows = []
    for i in range(len(actions)):
        d = result.info["per_device"][i]
        rows.append([
            str(i), d["action_name"], f"{d['latency_ms']:.1f}", f"{d['energy_j']:.2f}",
            "yes" if d["deadline_met"] else "no", f"{d['reward']:.3f}",
        ])
    metrics = result.info["metrics"]
    return "\n".join([
        "## Scenario 1: Independent decisions in one step",
        "",
        f"Each agent has its own fixed choice: `{dict(enumerate(actions))}` "
        "(0=LOCAL, 1=EDGE, 2=CLOUD). One step, seed 42.",
        "",
        markdown_table(["Agent", "Action", "Latency (ms)", "Energy (J)", "Deadline met", "Reward"], rows),
        "",
        f"- Agents that chose EDGE: {result.edge_requests}",
        f"- Edge utilization after the step: {metrics['edge_utilization']:.3f}",
        f"- Average latency: {metrics['average_latency_ms']:.1f} ms",
        f"- Deadline violation rate: {metrics['deadline_violation_rate']:.2f}",
    ])


def scenario_edge_competition() -> str:
    rows = []
    for k in (1, 2, 3, 5):
        actions = [1] * k + [0] * (5 - k)
        result, _ = one_step(fixed_system(actions))
        d0 = result.info["per_device"][0]
        m = result.info["metrics"]
        rows.append([
            str(k), f"{m['edge_utilization']:.3f}", f"{d0['latency_ms']:.1f}",
            f"{m['average_latency_ms']:.1f}", f"{m['deadline_violation_rate']:.2f}",
        ])
    return "\n".join([
        "## Scenario 2: Competition for the shared Edge server",
        "",
        "Agents 0..k-1 choose EDGE and the remaining agents choose LOCAL. "
        "Every row uses the same seed, so the tasks are identical. "
        "The environment (not the agents) shares Edge CPU capacity.",
        "",
        markdown_table(
            ["Agents on EDGE", "Edge utilization", "Agent 0 latency (ms)",
             "Average latency (ms)", "Deadline violation rate"],
            rows,
        ),
    ])


def episode_row(
    name: str,
    system: MultiAgentSystem,
    config: SimulationConfig = DEFAULT_CONFIG,
) -> List[str]:
    s = system.run_episode(EdgeComputingEnvironment(config=config), seed=SEED).summary()
    return [
        name, f"{s['average_latency_ms']:.1f}", f"{s['total_energy_j']:.1f}",
        f"{s['average_energy_j']:.2f}", f"{s['deadline_violation_rate']:.3f}",
        f"{s['average_edge_utilization']:.3f}", f"{s['cumulative_reward']:.1f}",
    ]


def scenario_episode_baselines() -> str:
    rows = [
        episode_row("All LOCAL", fixed_system([0] * 5)),
        episode_row("All EDGE", fixed_system([1] * 5)),
        episode_row("All CLOUD", fixed_system([2] * 5)),
        episode_row("Mixed fixed (1,0,2,1,0)", fixed_system([1, 0, 2, 1, 0])),
        episode_row("Random (seeded)", random_system()),
    ]
    best = max(rows, key=lambda row: float(row[-1]))
    return "\n".join([
        "## Scenario 3: Full-episode baselines (100 steps, seed 42)",
        "",
        "These are non-learning baselines, one episode each (not multi-episode averages). "
        "They give Q-Learning and DQN something to be compared against.",
        "",
        markdown_table(
            ["Policy", "Avg latency (ms)", "Total energy (J)", "Avg energy (J)",
             "Deadline violation rate", "Avg Edge utilization", "Cumulative reward (all agents)"],
            rows,
        ),
        "",
        f"Highest cumulative reward among these baselines: **{best[0]}**.",
    ])


def scenario_reproducibility() -> str:
    first = random_system().run_episode(EdgeComputingEnvironment(), seed=SEED)
    second = random_system().run_episode(EdgeComputingEnvironment(), seed=SEED)
    other = random_system().run_episode(EdgeComputingEnvironment(), seed=SEED + 1)
    same_actions = [s.actions for s in first.steps] == [s.actions for s in second.steps]
    return "\n".join([
        "## Scenario 4: Reproducibility",
        "",
        f"- Same seed, run twice: identical summaries = {first.summary() == second.summary()}, "
        f"identical action sequences = {same_actions}",
        f"- Different seed: summaries differ = {first.summary() != other.summary()}",
    ])


def scenario_observation_timing() -> str:
    result, first_obs = one_step(random_system())
    state_ok = next_ok = True
    for i, transition in result.transitions.items():
        state_ok &= bool(np.array_equal(transition.state, Agent.vectorize(first_obs[i])))
        next_ok &= bool(np.array_equal(
            transition.next_state, Agent.vectorize(result.next_observations[i])))
    reward_ok = all(
        abs(result.transitions[i].reward - result.rewards[i]) < 1e-12 for i in result.rewards
    )
    before = first_obs[0]["edge_load_fraction"]
    after = result.next_observations[0]["edge_load_fraction"]
    return "\n".join([
        "## Scenario 5: Observation and reward timing",
        "",
        "The environment returns the reward for the task just executed together with the "
        "observation of the NEXT task. Each agent must pair the reward with the state it acted on.",
        "",
        f"- Transition state equals the observation the agent acted on (all agents): {state_ok}",
        f"- Transition next_state equals the observation returned by `step()` (all agents): {next_ok}",
        f"- Transition reward equals the reward returned by `step()` (all agents): {reward_ok}",
        f"- Agent 0 saw edge_load_fraction {before:.3f} before the step and {after:.3f} after it "
        f"(random policies, {result.edge_requests} agent(s) chose EDGE)",
    ])


def collect_episode_decisions(
    system: MultiAgentSystem,
    env: EdgeComputingEnvironment,
    algorithms: Mapping[int, str],
    seed: int = SEED,
    update_policies: bool = False,
) -> Tuple[EpisodeLog, List[List[object]]]:
    """Run one episode and record one row per step per agent.

    Each row stores the observation the agent actually acted on (before
    ``env.step``) in the ``OBSERVATION_FEATURES`` columns, plus the resulting
    outcome fields (including the post-step Edge utilization as
    ``edge_utilization_after_step``). When ``update_policies`` is ``False``
    (default), policies are kept frozen for evaluation and
    ``distribute_feedback`` is not called.
    """
    system.reset_episode()
    observations, _ = env.reset(seed=seed)
    log = EpisodeLog(seed=seed)
    rows: List[List[object]] = []
    step_number = 0
    while True:
        acted_observations = observations
        if update_policies:
            result = system.step(env, acted_observations)
        else:
            actions = system.select_actions(acted_observations)
            next_obs, rewards, terminated, truncated, info = env.step(actions)
            result = StepResult(
                actions=actions,
                rewards=dict(rewards),
                next_observations=dict(next_obs),
                transitions={},
                terminated=bool(terminated),
                truncated=bool(truncated),
                info=info,
                edge_requests=sum(1 for a in actions.values() if a == OffloadAction.EDGE),
            )
        log.steps.append(result)
        step_number += 1
        for agent_id in sorted(system.agents):
            obs = acted_observations[agent_id]
            device_info = result.info["per_device"][agent_id]
            rows.append([
                step_number,
                agent_id,
                algorithms[agent_id],
                *(float(obs[name]) for name in OBSERVATION_FEATURES),
                int(result.actions[agent_id]),
                device_info["action_name"],
                float(result.rewards[agent_id]),
                float(device_info["latency_ms"]),
                float(device_info["energy_j"]),
                bool(device_info["deadline_met"]),
                float(device_info["edge_load_fraction"]),
            ])
        observations = result.next_observations
        if result.terminated or result.truncated:
            break
    return log, rows


def write_decision_log(
    rows: Sequence[Sequence[object]],
    path: Path = DECISION_LOG_PATH,
) -> Path:
    """Write decision-log rows to CSV using ``DECISION_LOG_COLUMNS``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(DECISION_LOG_COLUMNS)
        writer.writerows(rows)
    return path


def _display_path(path: Path) -> str:
    try:
        return path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)


def build_hybrid_system() -> Tuple[Optional[MultiAgentSystem], Optional[Dict[int, str]], Optional[str]]:
    """Build the trained 3 Q-Learning + 2 DQN greedy system (like ``demo.py``).

    Returns ``(system, algorithms, skip_reason)``. If checkpoints or required
    dependencies (such as ``torch``) are unavailable, ``system`` is ``None`` and
    ``skip_reason`` explains why the scenario was skipped.
    """
    missing_files = [
        _display_path(path)
        for path in (Q_CHECKPOINT, DQN_CHECKPOINT)
        if not path.is_file()
    ]
    if missing_files:
        return None, None, f"missing checkpoint file(s): {', '.join(missing_files)}"

    try:
        import torch  # noqa: F401
        from agents.hybrid_multi_agent_test import QLearningAdapter
        from Person4_DQN_Evaluation.dqn import load_dqn_checkpoint
        from Q_learning.algorithms.q_learning import load_agents
    except ImportError as exc:
        return None, None, f"missing dependency: {exc}"

    q_agents = load_agents(Q_CHECKPOINT)
    dqn_policies = load_dqn_checkpoint(DQN_CHECKPOINT)
    if not all(i in q_agents for i in range(3)) or not all(i in dqn_policies for i in range(3, 5)):
        return None, None, "checkpoints do not contain agents 0-2 (Q-Learning) and 3-4 (DQN)"

    agents = []
    algorithms: Dict[int, str] = {}
    for i in range(5):
        policy = QLearningAdapter(q_agents[i]) if i < 3 else dqn_policies[i]
        agents.append(Agent(agent_id=i, policy=policy, explore=False))
        algorithms[i] = "Q-Learning" if i < 3 else "DQN"
    return MultiAgentSystem(agents), algorithms, None


def scenario_hybrid_trained(decision_log_path: Path = DECISION_LOG_PATH) -> str:
    system, algorithms, skip_reason = build_hybrid_system()
    heading = "## Scenario 6: Trained hybrid multi-agent system (100 steps, seed 42)"
    if system is None or algorithms is None:
        return "\n".join([
            heading,
            "",
            f"Skipped trained hybrid scenario: {skip_reason}.",
        ])

    log, rows = collect_episode_decisions(
        system, EdgeComputingEnvironment(), algorithms, seed=SEED, update_policies=False
    )
    write_decision_log(rows, decision_log_path)

    num_steps = len(log.steps)
    per_agent_rewards = log.cumulative_rewards()
    agent_rows: List[List[str]] = []
    for agent_id in sorted(system.agents):
        counts = {0: 0, 1: 0, 2: 0}
        for step in log.steps:
            counts[int(step.actions[agent_id])] += 1
        agent_rows.append([
            str(agent_id),
            algorithms[agent_id],
            f"{100.0 * counts[0] / num_steps:.1f}%",
            f"{100.0 * counts[1] / num_steps:.1f}%",
            f"{100.0 * counts[2] / num_steps:.1f}%",
            f"{per_agent_rewards[agent_id]:.3f}",
        ])

    summary = log.summary()
    avg_edge_agents = sum(step.edge_requests for step in log.steps) / num_steps
    display_log_path = _display_path(decision_log_path)
    return "\n".join([
        heading,
        "",
        "Agents 0-2 run trained Q-Learning (`QLearningAdapter`) and agents 3-4 run trained "
        "DQN (`load_dqn_checkpoint`), all greedy (`explore=False`, policies frozen without online updates), "
        f"matching `demo.py build_system()`. One {num_steps}-step episode, seed {SEED}.",
        "",
        markdown_table(
            ["Agent", "Algorithm", "LOCAL", "EDGE", "CLOUD", "Cumulative reward"],
            agent_rows,
        ),
        "",
        f"- Average agents choosing EDGE per step: {avg_edge_agents:.2f}",
        f"- Average Edge utilization: {summary['average_edge_utilization']:.3f}",
        f"- Average latency: {summary['average_latency_ms']:.1f} ms",
        f"- Deadline violation rate: {summary['deadline_violation_rate']:.3f}",
        f"- Total cumulative reward (all agents): {summary['cumulative_reward']:.3f}",
        f"- Decision log written to `{display_log_path}` ({len(rows)} rows).",
    ])


def _run_condition_scenario(
    heading: str,
    description: str,
    config: SimulationConfig,
    takeaway_fn,
) -> str:
    policies = [
        ("All LOCAL", fixed_system([0] * 5)),
        ("All EDGE", fixed_system([1] * 5)),
        ("All CLOUD", fixed_system([2] * 5)),
        ("Random (seeded)", random_system()),
    ]
    summaries: Dict[str, Dict[str, float]] = {}
    rows: List[List[str]] = []
    for name, system in policies:
        summary = system.run_episode(EdgeComputingEnvironment(config=config), seed=SEED).summary()
        summaries[name] = summary
        rows.append([
            name,
            f"{summary['average_latency_ms']:.1f}",
            f"{summary['total_energy_j']:.1f}",
            f"{summary['deadline_violation_rate']:.3f}",
            f"{summary['average_edge_utilization']:.3f}",
            f"{summary['cumulative_reward']:.1f}",
        ])
    return "\n".join([
        heading,
        "",
        description,
        "",
        markdown_table(
            ["Policy", "Avg latency (ms)", "Total energy (J)",
             "Deadline violation rate", "Avg Edge utilization", "Cumulative reward (all agents)"],
            rows,
        ),
        "",
        takeaway_fn(summaries),
    ])


def scenario_high_edge_load() -> str:
    config = replace(
        DEFAULT_CONFIG,
        edge=replace(DEFAULT_CONFIG.edge, initial_load_fraction=0.8),
    )

    def takeaway(s: Dict[str, Dict[str, float]]) -> str:
        best = max(s, key=lambda name: s[name]["cumulative_reward"])
        return (
            f"Under high background Edge load (`initial_load_fraction=0.8`), **{best}** achieved "
            f"the highest cumulative reward ({s[best]['cumulative_reward']:.1f}), while All EDGE "
            f"had average Edge utilization {s['All EDGE']['average_edge_utilization']:.3f} and "
            f"reward {s['All EDGE']['cumulative_reward']:.1f}. "
            "Edge latency is unchanged because background load does not affect latency."
        )

    return _run_condition_scenario(
        "## Scenario 7: High Edge load (`EdgeConfig.initial_load_fraction = 0.8`, 100 steps, seed 42)",
        "Same four baseline policies under heavy background Edge load "
        "(`SimulationConfig` created via `dataclasses.replace` on `DEFAULT_CONFIG`).",
        config,
        takeaway,
    )


def scenario_low_battery() -> str:
    config = replace(
        DEFAULT_CONFIG,
        device=replace(DEFAULT_CONFIG.device, initial_battery_fraction=0.2),
    )

    def takeaway(s: Dict[str, Dict[str, float]]) -> str:
        best = max(s, key=lambda name: s[name]["cumulative_reward"])
        return (
            f"With low starting battery (`initial_battery_fraction=0.2`), **{best}** achieved "
            f"the highest cumulative reward ({s[best]['cumulative_reward']:.1f}), whereas "
            f"energy-intensive All LOCAL dropped to reward {s['All LOCAL']['cumulative_reward']:.1f} "
            f"({s['All LOCAL']['total_energy_j']:.1f} J total energy)."
        )

    return _run_condition_scenario(
        "## Scenario 8: Low battery (`DeviceConfig.initial_battery_fraction = 0.2`, 100 steps, seed 42)",
        "Same four baseline policies when devices start at 20% battery, where the "
        "battery-scaled energy penalty increases the cost of local execution "
        "(`SimulationConfig` created via `dataclasses.replace` on `DEFAULT_CONFIG`).",
        config,
        takeaway,
    )


def scenario_tight_deadlines() -> str:
    config = replace(
        DEFAULT_CONFIG,
        task=replace(DEFAULT_CONFIG.task, min_deadline_ms=150.0, max_deadline_ms=400.0),
    )

    def takeaway(s: Dict[str, Dict[str, float]]) -> str:
        ranked = sorted(s, key=lambda name: s[name]["cumulative_reward"], reverse=True)
        best, second = ranked[0], ranked[1]
        margin = s[best]["cumulative_reward"] - s[second]["cumulative_reward"]
        return (
            f"Under tight deadlines (`150-400 ms`), violation rates rose sharply across all "
            f"policies (lowest: {min(v['deadline_violation_rate'] for v in s.values()):.3f}), "
            f"and **{best}** had the highest cumulative reward ({s[best]['cumulative_reward']:.1f}, "
            f"violation rate {s[best]['deadline_violation_rate']:.3f}). "
            f"Its margin over the second-best policy (**{second}**, "
            f"{s[second]['cumulative_reward']:.1f}) is {margin:.1f} reward units in this single episode."
        )

    return _run_condition_scenario(
        "## Scenario 9: Tight deadlines (`TaskConfig: 150-400 ms`, 100 steps, seed 42)",
        "Same four baseline policies when task deadlines are restricted to 150–400 ms "
        "(`SimulationConfig` created via `dataclasses.replace` on `DEFAULT_CONFIG`).",
        config,
        takeaway,
    )


def build_report() -> str:
    header = "\n".join([
        "# Multi-Agent Interaction Results",
        "",
        "Generated by `agents/run_interaction_scenarios.py`. All values come from actual runs.",
        "",
        f"- Seed: {SEED}",
        f"- Python {platform.python_version()}, NumPy {np.__version__}",
        "- Environment: `environment/environment.py` with the default configuration "
        "(except Scenarios 7–9, which override individual config fields with `dataclasses.replace`)",
        "- Agents: 5, one per device. The final system uses 3 Q-Learning agents and 2 DQN agents "
        "(`agents/hybrid_multi_agent_test.py`, `results/hybrid_multi_agent_results.csv`, and "
        "Scenario 6 below); the fixed and seeded random policies in Scenarios 1–5 and 7–9 are baselines.",
        "- One-step scenarios use the first task batch for seed 42. Episode scenarios are a "
        "single 100-step episode, not statistical averages.",
        "- Latency, energy and Edge utilization depend on the environment's modeling assumptions "
        "(device-side energy only, model-based Edge utilization).",
    ])
    sections = [
        scenario_independent_decisions(),
        scenario_edge_competition(),
        scenario_episode_baselines(),
        scenario_reproducibility(),
        scenario_observation_timing(),
        scenario_hybrid_trained(),
        scenario_high_edge_load(),
        scenario_low_battery(),
        scenario_tight_deadlines(),
    ]
    return header + "\n\n" + "\n\n".join(sections) + "\n"


def main() -> None:
    report = build_report()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(report, encoding="utf-8")
    print(report)
    print(f"Saved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()