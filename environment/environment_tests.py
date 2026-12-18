import unittest
from dataclasses import replace
import numpy as np
from environment.config import DEFAULT_CONFIG, OBSERVATION_FEATURES
from environment.environment import EdgeComputingEnvironment

class TestEdgeComputingEnvironment(unittest.TestCase):
    def setUp(self):
        self.env = EdgeComputingEnvironment()
        self.observations, _ = self.env.reset(seed=42)

    def test_reset_creates_five_devices(self):
        self.assertEqual(len(self.observations), 5)

    def test_observation_feature_order(self):
        for obs in self.observations.values():
            self.assertEqual(tuple(obs.keys()), OBSERVATION_FEATURES)

    def test_observations_are_finite(self):
        for obs in self.observations.values():
            for value in obs.values():
                self.assertTrue(np.isfinite(value))

    def test_reset_is_reproducible(self):
        first, _ = self.env.reset(seed=123)
        second, _ = self.env.reset(seed=123)
        self.assertEqual(first, second)

    def test_rewards_for_all_devices(self):
        _, rewards, _, _, _ = self.env.step({i: i % 3 for i in range(5)})
        self.assertEqual(set(rewards), set(range(5)))

    def test_required_metrics(self):
        _, _, _, _, info = self.env.step({i: i % 3 for i in range(5)})
        required = {"average_latency_ms", "total_energy_j", "average_energy_j",
                    "deadline_violation_rate", "edge_utilization", "edge_tasks_count"}
        self.assertTrue(required.issubset(info["metrics"]))
        for value in info["metrics"].values():
            self.assertTrue(np.isfinite(value))

    def test_invalid_action(self):
        with self.assertRaises(ValueError):
            self.env.step({0: 7, 1: 0, 2: 0, 3: 0, 4: 0})

    def test_missing_action(self):
        with self.assertRaises(ValueError):
            self.env.step({0: 0, 1: 1})

    def test_edge_utilization_matches_configured_window_formula(self):
        config = DEFAULT_CONFIG
        env = EdgeComputingEnvironment(config)
        env.reset(seed=42)
        expected_work = sum(task["cpu_cycles_giga"] for task in env.tasks)
        expected = min(
            config.edge.max_load_fraction,
            config.edge.initial_load_fraction
            + expected_work / (
                config.edge.cpu_capacity_gcycles_per_s
                * config.edge.measurement_window_s
            ),
        )
        _, _, _, _, info = env.step({i: 1 for i in range(env.num_devices)})
        self.assertAlmostEqual(info["metrics"]["edge_utilization"], expected, places=12)

    def test_edge_utilization_stays_at_background_when_no_edge_tasks(self):
        _, _, _, _, info = self.env.step({i: 0 for i in range(self.env.num_devices)})
        self.assertAlmostEqual(
            info["metrics"]["edge_utilization"],
            DEFAULT_CONFIG.edge.initial_load_fraction,
            places=12,
        )

    def test_edge_utilization_is_capped_at_capacity(self):
        config = replace(
            DEFAULT_CONFIG,
            edge=replace(
                DEFAULT_CONFIG.edge,
                cpu_capacity_gcycles_per_s=0.1,
                measurement_window_s=0.01,
            ),
        )
        env = EdgeComputingEnvironment(config)
        env.reset(seed=42)
        _, _, _, _, info = env.step({i: 1 for i in range(env.num_devices)})
        self.assertEqual(info["metrics"]["edge_utilization"], config.edge.max_load_fraction)

    def test_invalid_edge_measurement_window(self):
        config = replace(
            DEFAULT_CONFIG,
            edge=replace(DEFAULT_CONFIG.edge, measurement_window_s=0.0),
        )
        with self.assertRaises(ValueError):
            EdgeComputingEnvironment(config)

    def test_edge_competition(self):
        one, many = EdgeComputingEnvironment(), EdgeComputingEnvironment()
        one.reset(seed=42)
        many.reset(seed=42)
        result_one = one.step({0: 1, 1: 0, 2: 0, 3: 0, 4: 0})
        result_many = many.step({i: 1 for i in range(5)})
        self.assertGreaterEqual(
            result_many[4]["metrics"]["edge_utilization"],
            result_one[4]["metrics"]["edge_utilization"])
        self.assertGreater(
            result_many[4]["per_device"][0]["latency_ms"],
            result_one[4]["per_device"][0]["latency_ms"])

    def test_episode_truncation(self):
        config = replace(DEFAULT_CONFIG, max_steps_per_episode=2)
        env = EdgeComputingEnvironment(config)
        env.reset(seed=42)
        actions = {i: 0 for i in range(5)}
        self.assertFalse(env.step(actions)[3])
        self.assertTrue(env.step(actions)[3])

    def test_battery_decreases(self):
        initial = self.env.battery.copy()
        self.env.step({i: 0 for i in range(5)})
        self.assertTrue(np.all(self.env.battery <= initial))

    def test_battery_visibly_drains_under_local_execution(self):
        """The battery feature must carry information over an episode."""
        self.env.reset(seed=7)
        for _ in range(100):
            obs, *_ = self.env.step({i: 0 for i in range(5)})
        self.assertLess(obs[0]["battery_fraction"], 0.6)
        self.assertGreaterEqual(obs[0]["battery_fraction"], 0.0)

    def test_low_battery_makes_energy_more_costly(self):
        full = self.env._calculate_reward(300.0, 2.0, 600.0, 0.2, battery_fraction=1.0)
        empty = self.env._calculate_reward(300.0, 2.0, 600.0, 0.2, battery_fraction=0.0)
        self.assertLess(empty, full)

    def test_reward_without_battery_argument_matches_full_battery(self):
        self.assertAlmostEqual(
            self.env._calculate_reward(300.0, 2.0, 600.0, 0.2),
            self.env._calculate_reward(300.0, 2.0, 600.0, 0.2, battery_fraction=1.0),
        )

    def test_most_tasks_are_feasible_and_no_action_always_wins(self):
        """Config sanity: deadlines are reachable and Local/Edge/Cloud all matter."""
        env = EdgeComputingEnvironment()
        env.reset(seed=1)
        n, feasible, best = 3000, 0, np.zeros(3)
        for _ in range(n):
            t = env._generate_task()
            lat = [env._calculate_local(t)[0], env._calculate_edge(t, 2)[0], env._calculate_cloud(t, 1)[0]]
            ok = [i for i in range(3) if lat[i] <= t["deadline_ms"]]
            if ok:
                feasible += 1
                best[min(ok, key=lambda i: lat[i])] += 1
        self.assertGreater(feasible / n, 0.80)
        self.assertTrue(np.all(best / n > 0.10), f"best-action shares: {best / n}")

    def test_step_info_contains_per_device_outcome(self):
        _, _, _, _, info = self.env.step({i: i % 3 for i in range(5)})
        for outcome in info["per_device"].values():
            for key in ("action_name", "latency_ms", "energy_j", "deadline_met", "reward"):
                self.assertIn(key, outcome)

if __name__ == "__main__":
    unittest.main(verbosity=2)
