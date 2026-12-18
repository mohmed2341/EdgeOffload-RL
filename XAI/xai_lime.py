
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from lime.lime_tabular import LimeTabularExplainer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from Person4_DQN_Evaluation.dqn import load_dqn_checkpoint
from environment.config import OBSERVATION_FEATURES

XAI_DIR = Path(__file__).resolve().parent

CSV_PATH = XAI_DIR / "xai_decisions.csv"
CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "Person4_DQN_Evaluation"
    / "models"
    / "dqn_agents.pt"
)

OUTPUT_PATH = XAI_DIR / "lime_explanation.png"

AGENT_ID = 0

ACTION_NAMES = ["Local", "Edge", "Cloud"]


def main():

    print("Loading decision dataset...")

    df = pd.read_csv(CSV_PATH)

    agent_data = df[df["device_id"] == AGENT_ID].copy()

    X = agent_data[list(OBSERVATION_FEATURES)].to_numpy(
        dtype=np.float32
    )

    print("Loading trained DQN model...")

    policies = load_dqn_checkpoint(
        CHECKPOINT_PATH,
        device="cpu"
    )

    policy = policies[AGENT_ID]
    policy.online_network.eval()

    print("Calculating model decisions...")

    q_values = np.vstack([
        policy.get_q_values(state)
        for state in X
    ])

    predicted_actions = np.argmax(q_values, axis=1)

    # Select a real decision with the largest gap
    # between the chosen action and its best alternative.

    margins = []

    for i, action in enumerate(predicted_actions):

        other_q_values = np.delete(q_values[i], action)

        margin = (
            q_values[i, action]
            - np.max(other_q_values)
        )

        margins.append(margin)

    selected_index = int(np.argmax(margins))

    selected_state = X[selected_index]
    selected_action = predicted_actions[selected_index]

    print("\nSelected real decision:")
    print("Agent:", AGENT_ID)
    print("Action:", ACTION_NAMES[selected_action])
    print("Q-values:", q_values[selected_index])
    print("Decision margin:", margins[selected_index])

    # Explain why this action beats the alternatives.

    def predict_margin(data):

        data = np.asarray(data, dtype=np.float32)

        predictions = np.vstack([
            policy.get_q_values(state)
            for state in data
        ])

        chosen_q = predictions[:, selected_action]

        other_q = np.delete(
            predictions,
            selected_action,
            axis=1
        )

        return chosen_q - np.max(other_q, axis=1)

    print("\nStarting LIME explanation...")

    explainer = LimeTabularExplainer(
        training_data=X,
        feature_names=list(OBSERVATION_FEATURES),
        mode="regression",
        discretize_continuous=True,
        random_state=42
    )

    explanation = explainer.explain_instance(
        data_row=selected_state,
        predict_fn=predict_margin,
        num_features=len(OBSERVATION_FEATURES),
        num_samples=3000
    )

    print("\nCreating LIME visualization...")

    fig = explanation.as_pyplot_figure()

    fig.set_size_inches(11, 7)

    plt.title(
        f"LIME Explanation - Agent {AGENT_ID} - "
        f"Decision: {ACTION_NAMES[selected_action]}"
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_PATH,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("\nLIME analysis completed!")

    print("Saved visualization:", OUTPUT_PATH)

    print("\nFeature contributions:")

    for feature, weight in explanation.as_list():
        print(f"{feature}: {weight:.6f}")

    # Persist the explanation together with the real outcome of that decision.
    import json

    row = agent_data.iloc[selected_index]
    pd.DataFrame(
        [{"condition": f, "contribution": float(w)} for f, w in explanation.as_list()]
    ).to_csv(XAI_DIR / "lime_contributions.csv", index=False)
    (XAI_DIR / "lime_selected_decision.json").write_text(
        json.dumps(
            {
                "agent_id": AGENT_ID,
                "episode": int(row["episode"]),
                "step": int(row["step"]),
                "selected_action": ACTION_NAMES[int(selected_action)],
                "q_values": {n: float(q_values[selected_index][i]) for i, n in enumerate(ACTION_NAMES)},
                "decision_margin": float(margins[selected_index]),
                "state": {f: float(row[f]) for f in OBSERVATION_FEATURES},
                "outcome": {
                    "latency_ms": float(row["latency_ms"]),
                    "energy_j": float(row["energy_j"]),
                    "deadline_met": bool(row["deadline_met"]),
                    "reward": float(row["reward"]),
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
