"""Unit tests for Agent and MultiAgentSystem.

Run from the project root:
    python -m unittest agents.agent_tests -v
"""
import csv
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from agents.agent import Agent, FixedActionPolicy, Policy, RandomPolicy, Transition
from agents.multi_agent_system import MultiAgentSystem
from agents.run_interaction_scenarios import (
    DECISION_LOG_COLUMNS,
    collect_episode_decisions,
    scenario_hybrid_trained,
    write_decision_log,
)
from environment.config import OBSERVATION_FEATURES, OffloadAction
from environment.environment import EdgeComputingEnvironment


class RecordingPolicy(Policy):
    """Test helper: returns a fixed action and records everything it sees."""

    def __init__(self, action: int = 0) -> None:
        self.action = action
        self.seen_states = []
        self.updates = []

    def select_action(self, state, explore=True):
        self.seen_states.append(state.copy())
        return self.action

    def update(self, transition):
        self.updates.append(transition)


def make_observation(offset: float = 0.0) -> dict:
    """A valid observation dict whose values differ per ``offset``."""
    return {name: float(i) + offset for i, name in enumerate(OBSERVATION_FEATURES)}


def make_system(kind) -> MultiAgentSystem:
    if kind == "random":
        return MultiAgentSystem([Agent(i, RandomPolicy(seed=i)) for i in range(5)])
    return MultiAgentSystem([Agent(i, FixedActionPolicy(kind)) for i in range(5)])


class TestAgent(unittest.TestCase):
    def test_vectorize_uses_shared_feature_order(self):
        vector = Agent.vectorize(make_observation())
        self.assertEqual(vector.shape, (len(OBSERVATION_FEATURES),))
        np.testing.assert_array_equal(vector, np.arange(len(OBSERVATION_FEATURES)))

    def test_vectorize_missing_feature_raises(self):
        obs = make_observation()
        del obs["deadline_ms"]
        with self.assertRaises(ValueError):
            Agent.vectorize(obs)

    def test_act_returns_valid_action_and_gives_policy_the_state(self):
        policy = RecordingPolicy(action=OffloadAction.EDGE)
        agent = Agent(0, policy)
        action = agent.act(make_observation())
        self.assertEqual(action, 1)
        np.testing.assert_array_equal(policy.seen_states[0], Agent.vectorize(make_observation()))

    def test_invalid_policy_action_raises(self):
        agent = Agent(0, RecordingPolicy(action=7))
        with self.assertRaises(ValueError):
            agent.act(make_observation())

    def test_feedback_before_act_raises(self):
        agent = Agent(0, RecordingPolicy())
        with self.assertRaises(RuntimeError):
            agent.receive_feedback(0.5, make_observation())

    def test_transition_pairs_reward_with_previous_state(self):
        policy = RecordingPolicy(action=2)
        agent = Agent(0, policy)
        agent.act(make_observation(0.0))
        transition = agent.receive_feedback(0.7, make_observation(10.0), done=False)
        self.assertIsInstance(transition, Transition)
        self.assertEqual(transition.action, 2)
        self.assertAlmostEqual(transition.reward, 0.7)
        np.testing.assert_array_equal(transition.state, Agent.vectorize(make_observation(0.0)))
        np.testing.assert_array_equal(transition.next_state, Agent.vectorize(make_observation(10.0)))
        self.assertEqual(policy.updates, [transition])

    def test_cumulative_reward_and_reset_episode(self):
        agent = Agent(0, RecordingPolicy())
        for reward in (0.5, 0.25):
            agent.act(make_observation())
            agent.receive_feedback(reward, make_observation())
        self.assertAlmostEqual(agent.cumulative_reward, 0.75)
        self.assertEqual(agent.steps, 2)
        agent.reset_episode()
        self.assertEqual(agent.cumulative_reward, 0.0)
        self.assertEqual(agent.steps, 0)

    def test_random_policy_is_reproducible(self):
        state = np.zeros(len(OBSERVATION_FEATURES))
        first = [RandomPolicy(seed=3).select_action(state) for _ in range(1)]
        second = [RandomPolicy(seed=3).select_action(state) for _ in range(1)]
        self.assertEqual(first, second)
        policy_a, policy_b = RandomPolicy(seed=5), RandomPolicy(seed=5)
        self.assertEqual(
            [policy_a.select_action(state) for _ in range(20)],
            [policy_b.select_action(state) for _ in range(20)],
        )

    def test_fixed_policy_rejects_invalid_action(self):
        with self.assertRaises(ValueError):
            FixedActionPolicy(7)


class TestMultiAgentSystemSetup(unittest.TestCase):
    def test_needs_at_least_two_agents(self):
        with self.assertRaises(ValueError):
            MultiAgentSystem([Agent(0, FixedActionPolicy(0))])

    def test_agent_ids_must_be_contiguous_from_zero(self):
        with self.assertRaises(ValueError):
            MultiAgentSystem([Agent(0, FixedActionPolicy(0)), Agent(2, FixedActionPolicy(0))])

    def test_duplicate_agent_ids_rejected(self):
        with self.assertRaises(ValueError):
            MultiAgentSystem([Agent(0, FixedActionPolicy(0)), Agent(0, FixedActionPolicy(0))])

    def test_five_agents(self):
        self.assertEqual(make_system(0).num_agents, 5)


class TestMultiAgentSystemDecisions(unittest.TestCase):
    def test_each_agent_gets_only_its_own_observation(self):
        policies = [RecordingPolicy(action=i % 3) for i in range(5)]
        system = MultiAgentSystem([Agent(i, policies[i]) for i in range(5)])
        observations = {i: make_observation(offset=100.0 * i) for i in range(5)}
        actions = system.select_actions(observations)
        for i in range(5):
            np.testing.assert_array_equal(
                policies[i].seen_states[0], Agent.vectorize(observations[i])
            )
        self.assertEqual(actions, {0: 0, 1: 1, 2: 2, 3: 0, 4: 1})

    def test_independent_decisions_in_one_dictionary(self):
        agents = [Agent(i, FixedActionPolicy(a)) for i, a in enumerate([1, 0, 2, 1, 0])]
        env = EdgeComputingEnvironment()
        observations, _ = env.reset(seed=42)
        result = MultiAgentSystem(agents).step(env, observations)
        self.assertEqual(result.actions, {0: 1, 1: 0, 2: 2, 3: 1, 4: 0})
        self.assertEqual(result.edge_requests, 2)

    def test_missing_observation_raises(self):
        system = make_system(0)
        with self.assertRaises(ValueError):
            system.select_actions({0: make_observation()})


class TestMultiAgentSystemWithEnvironment(unittest.TestCase):
    def test_feedback_matches_environment_output(self):
        env = EdgeComputingEnvironment()
        observations, _ = env.reset(seed=42)
        result = make_system("random").step(env, observations)
        for i in range(5):
            transition = result.transitions[i]
            self.assertAlmostEqual(transition.reward, result.rewards[i])
            np.testing.assert_array_equal(
                transition.state, Agent.vectorize(observations[i])
            )
            np.testing.assert_array_equal(
                transition.next_state, Agent.vectorize(result.next_observations[i])
            )
            self.assertEqual(transition.action, result.actions[i])

    def test_edge_resource_competition(self):
        """More agents choosing EDGE -> higher shared Edge load and latency."""
        one_edge = [1, 0, 0, 0, 0]
        all_edge = [1, 1, 1, 1, 1]
        results = []
        for choice in (one_edge, all_edge):
            env = EdgeComputingEnvironment()
            observations, _ = env.reset(seed=42)
            system = MultiAgentSystem(
                [Agent(i, FixedActionPolicy(a)) for i, a in enumerate(choice)]
            )
            results.append(system.step(env, observations))
        few, many = results
        self.assertEqual(few.edge_requests, 1)
        self.assertEqual(many.edge_requests, 5)
        self.assertGreater(
            many.info["metrics"]["edge_utilization"],
            few.info["metrics"]["edge_utilization"],
        )
        self.assertGreater(
            many.info["per_device"][0]["latency_ms"],
            few.info["per_device"][0]["latency_ms"],
        )

    def test_all_agents_see_same_edge_load_next_step(self):
        env = EdgeComputingEnvironment()
        observations, _ = env.reset(seed=42)
        result = make_system(1).step(env, observations)
        loads = {obs["edge_load_fraction"] for obs in result.next_observations.values()}
        self.assertEqual(len(loads), 1)
        self.assertAlmostEqual(
            loads.pop(), result.info["metrics"]["edge_utilization"], places=12
        )


class TestEpisodes(unittest.TestCase):
    def test_episode_runs_until_truncation(self):
        log = make_system("random").run_episode(EdgeComputingEnvironment(), seed=42)
        self.assertEqual(len(log.steps), 100)
        self.assertTrue(log.steps[-1].truncated)
        self.assertTrue(all(t.done for t in log.steps[-1].transitions.values()))

    def test_max_steps_limits_episode(self):
        log = make_system(0).run_episode(EdgeComputingEnvironment(), seed=42, max_steps=7)
        self.assertEqual(len(log.steps), 7)

    def test_same_seed_is_reproducible(self):
        first = make_system("random").run_episode(EdgeComputingEnvironment(), seed=7)
        second = make_system("random").run_episode(EdgeComputingEnvironment(), seed=7)
        self.assertEqual(first.summary(), second.summary())
        self.assertEqual(
            [s.actions for s in first.steps], [s.actions for s in second.steps]
        )

    def test_different_seed_changes_results(self):
        first = make_system(0).run_episode(EdgeComputingEnvironment(), seed=1)
        second = make_system(0).run_episode(EdgeComputingEnvironment(), seed=2)
        self.assertNotEqual(first.summary(), second.summary())

    def test_summary_has_shared_metrics(self):
        summary = make_system(0).run_episode(EdgeComputingEnvironment(), seed=42).summary()
        for key in (
            "average_latency_ms", "total_energy_j", "average_energy_j",
            "deadline_violation_rate", "average_edge_utilization", "cumulative_reward",
        ):
            self.assertIn(key, summary)
            self.assertTrue(np.isfinite(summary[key]))

    def test_cumulative_reward_matches_agents(self):
        system = make_system("random")
        log = system.run_episode(EdgeComputingEnvironment(), seed=42)
        for agent_id, agent in system.agents.items():
            self.assertAlmostEqual(
                agent.cumulative_reward, log.cumulative_rewards()[agent_id]
            )
            self.assertEqual(agent.steps, 100)


class TestDecisionLog(unittest.TestCase):
    def test_decision_log_columns_match_contract(self):
        expected = (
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
        self.assertEqual(DECISION_LOG_COLUMNS, expected)
        self.assertEqual(len(DECISION_LOG_COLUMNS), 19)

    def test_decision_log_columns_are_unique_and_keep_observation_features(self):
        self.assertEqual(len(DECISION_LOG_COLUMNS), len(set(DECISION_LOG_COLUMNS)))
        obs_start = 3
        obs_end = obs_start + len(OBSERVATION_FEATURES)
        self.assertEqual(
            list(DECISION_LOG_COLUMNS[obs_start:obs_end]),
            list(OBSERVATION_FEATURES),
        )

    def test_collect_episode_decisions_500_rows_and_acted_observations(self):
        policies = [RecordingPolicy(action=OffloadAction.EDGE) for _ in range(5)]
        system = MultiAgentSystem([Agent(i, policies[i], explore=False) for i in range(5)])
        algorithms = {i: ("Q-Learning" if i < 3 else "DQN") for i in range(5)}
        log, rows = collect_episode_decisions(
            system, EdgeComputingEnvironment(), algorithms, seed=42
        )
        self.assertEqual(len(log.steps), 100)
        self.assertEqual(len(rows), 500)

        obs_start = 3
        obs_end = obs_start + len(OBSERVATION_FEATURES)
        obs_edge_load_idx = obs_start + OBSERVATION_FEATURES.index("edge_load_fraction")
        for step_idx in range(100):
            for agent_id in range(5):
                row = rows[step_idx * 5 + agent_id]
                self.assertEqual(row[0], step_idx + 1)
                self.assertEqual(row[1], agent_id)
                self.assertEqual(row[2], algorithms[agent_id])
                np.testing.assert_allclose(
                    row[obs_start:obs_end],
                    policies[agent_id].seen_states[step_idx],
                )
                post_step_edge_load = log.steps[step_idx].info["per_device"][agent_id][
                    "edge_load_fraction"
                ]
                self.assertAlmostEqual(row[-1], post_step_edge_load)
                if step_idx == 0:
                    self.assertNotAlmostEqual(row[obs_edge_load_idx], row[-1])

    def test_collect_episode_decisions_frozen_by_default(self):
        policies = [RecordingPolicy(action=OffloadAction.LOCAL) for _ in range(5)]
        system = MultiAgentSystem([Agent(i, policies[i], explore=False) for i in range(5)])
        algorithms = {i: "Fixed" for i in range(5)}
        collect_episode_decisions(system, EdgeComputingEnvironment(), algorithms, seed=42)
        for policy in policies:
            self.assertEqual(policy.updates, [])

    def test_write_decision_log_writes_header_and_rows(self):
        system = make_system(0)
        algorithms = {i: ("Q-Learning" if i < 3 else "DQN") for i in range(5)}
        _, rows = collect_episode_decisions(
            system, EdgeComputingEnvironment(), algorithms, seed=42
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "agent_decision_log.csv"
            write_decision_log(rows, csv_path)
            with csv_path.open("r", newline="", encoding="utf-8") as handle:
                parsed = list(csv.reader(handle))
        self.assertEqual(tuple(parsed[0]), DECISION_LOG_COLUMNS)
        self.assertEqual(len(parsed) - 1, 500)

    def test_hybrid_scenario_skips_when_checkpoint_missing(self):
        missing = Path("/nonexistent/path/q_tables.pkl")
        with mock.patch("agents.run_interaction_scenarios.Q_CHECKPOINT", missing):
            text = scenario_hybrid_trained()
        self.assertIn("Skipped trained hybrid scenario", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)