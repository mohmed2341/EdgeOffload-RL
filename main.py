"""Run the whole EdgeOffload-RL pipeline with one command.

    python main.py            # tests -> evaluation -> hybrid test -> demo -> XAI
    python main.py --train    # additionally retrain Q-Learning and DQN first
    python main.py --quick    # skip the (slow) unit-test of DQN and use fewer eval episodes

Every stage is a separate script; this file only runs them in order, with the
right PYTHONPATH, and stops on the first failure.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable
ENV = {
    **os.environ,
    "PYTHONPATH": os.pathsep.join(
        [str(ROOT), str(ROOT / "Person4_DQN_Evaluation"), str(ROOT / "Q_learning")]
    ),
    "MPLBACKEND": "Agg",
}


def run(title: str, *cmd: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}\n$ {' '.join(cmd)}", flush=True)
    start = time.time()
    result = subprocess.run(cmd, cwd=ROOT, env=ENV)
    if result.returncode != 0:
        sys.exit(f"\nFAILED: {title} (exit code {result.returncode})")
    print(f"-- done in {time.time() - start:.1f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--train", action="store_true", help="retrain Q-Learning and DQN first")
    parser.add_argument("--episodes", type=int, default=2500, help="training episodes (with --train)")
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--quick", action="store_true", help="skip DQN unit tests and use at most 10 evaluation episodes")
    args = parser.parse_args()
    if args.quick:
        args.eval_episodes = min(args.eval_episodes, 10)

    if args.train:
        run("Train Q-Learning", PY, "Q_learning/training/q_learning_training.py",
            "--episodes", str(args.episodes), "--project-root", "Q_learning")
        run("Train DQN", PY, "Person4_DQN_Evaluation/dqn_training.py", "--episodes", str(args.episodes))

    run("Unit tests (environment, agents, Q-Learning, DQN)", PY, "-m", "unittest",
        "environment.environment_tests", "agents.agent_tests",
        "Q_learning.tests.q_learning_tests",
        *( () if args.quick else ("Person4_DQN_Evaluation.dqn_tests",) ))
    run("Evaluation: Q-Learning vs DQN vs baselines + significance tests", PY,
        "Person4_DQN_Evaluation/evaluation.py", "--episodes", str(args.eval_episodes), "--seed-base", "10000")
    run("Multi-agent interaction scenarios", PY, "-m", "agents.run_interaction_scenarios")
    run("Hybrid multi-agent integration test (3 Q-Learning + 2 DQN)", PY, "agents/hybrid_multi_agent_test.py")
    run("End-to-end demo (task -> action -> outcome)", PY, "demo.py")
    run("XAI: collect real decisions", PY, "XAI/xai_examples.py")
    run("XAI: SHAP", PY, "XAI/xai_shap.py")
    run("XAI: LIME", PY, "XAI/xai_lime.py")
    run("XAI: write results report", PY, "XAI/generate_xai_report.py")
    print("\nAll stages finished successfully. Results are in results/, XAI/ and Person4_DQN_Evaluation/.")


if __name__ == "__main__":
    main()
