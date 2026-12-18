
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from Person4_DQN_Evaluation.dqn import load_dqn_checkpoint
from environment.config import OBSERVATION_FEATURES


# Paths
XAI_DIR = Path(__file__).resolve().parent

CSV_PATH = XAI_DIR / "xai_decisions.csv"

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "Person4_DQN_Evaluation"
    / "models"
    / "dqn_agents.pt"
)

OUTPUT_PATH = XAI_DIR / "shap_explanation.png"

# Settings
AGENT_ID = 0
BACKGROUND_SIZE = 40
EXPLAIN_SIZE = 60
NSAMPLES = 100

ACTION_NAMES = ["Local", "Edge", "Cloud"]


def main():

    print("Loading decision dataset...")

    df = pd.read_csv(CSV_PATH)

    # Use only decisions belonging to Agent 0
    agent_data = df[df["device_id"] == AGENT_ID].copy()

    if len(agent_data) < BACKGROUND_SIZE + EXPLAIN_SIZE:
        raise ValueError("Not enough observations for SHAP analysis.")

    X = agent_data[list(OBSERVATION_FEATURES)].to_numpy(
        dtype=np.float32
    )

    # Reproducible sampling
    rng = np.random.default_rng(42)

    background_indices = rng.choice(
        len(X),
        size=BACKGROUND_SIZE,
        replace=False
    )

    background = X[background_indices]

    remaining_indices = np.setdiff1d(
        np.arange(len(X)),
        background_indices
    )

    explain_indices = rng.choice(
        remaining_indices,
        size=EXPLAIN_SIZE,
        replace=False
    )

    X_explain = X[explain_indices]

    print("Loading DQN checkpoint...")

    policies = load_dqn_checkpoint(
        CHECKPOINT_PATH,
        device="cpu"
    )

    policy = policies[AGENT_ID]
    policy.online_network.eval()

    def predict_q_values(data):

        data = np.asarray(data, dtype=np.float32)

        return np.vstack([
            policy.get_q_values(row)
            for row in data
        ])

    print("Starting SHAP analysis...")

    mean_importance = {}

    for action_index, action_name in enumerate(ACTION_NAMES):

        print(f"Explaining Q({action_name})...")

        def predict_action_q(data):
            return predict_q_values(data)[:, action_index]

        explainer = shap.KernelExplainer(
            predict_action_q,
            background
        )

        shap_values = explainer.shap_values(
            X_explain,
            nsamples=NSAMPLES
        )

        shap_values = np.asarray(shap_values)

        shap_values = np.squeeze(shap_values)

        if shap_values.shape != X_explain.shape:
            raise ValueError(
                f"Unexpected SHAP shape for {action_name}: "
                f"{shap_values.shape}"
            )

        mean_importance[action_name] = np.mean(
            np.abs(shap_values),
            axis=0
        )

    pd.DataFrame(
        [
            {"action_value": f"Q({a})", "feature": f, "mean_abs_shap": float(v)}
            for a in ACTION_NAMES
            for f, v in zip(OBSERVATION_FEATURES, mean_importance[a])
        ]
    ).to_csv(XAI_DIR / "shap_importance.csv", index=False)

    print("Creating SHAP visualization...")

    fig, axes = plt.subplots(
        1, 3,
        figsize=(20, 8)
    )

    for index, action_name in enumerate(ACTION_NAMES):

        importance = mean_importance[action_name]

        order = np.argsort(importance)

        axes[index].barh(
            np.array(OBSERVATION_FEATURES)[order],
            importance[order]
        )

        axes[index].set_title(
            f"Feature Importance - Q({action_name})"
        )

        axes[index].set_xlabel("Mean Absolute SHAP Value")

    fig.suptitle(
        f"SHAP Analysis - DQN Agent {AGENT_ID}",
        fontsize=16
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_PATH,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("\nSHAP analysis completed!")
    print("Saved visualization:", OUTPUT_PATH)

    for action_name in ACTION_NAMES:

        print(f"\nTop features for Q({action_name}):")

        importance = mean_importance[action_name]

        ranking = np.argsort(importance)[::-1]

        for i in ranking[:5]:
            print(
                f"{OBSERVATION_FEATURES[i]}: "
                f"{importance[i]:.6f}"
            )


if __name__ == "__main__":
    main()
