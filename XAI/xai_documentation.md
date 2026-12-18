# XAI Documentation

## 1. Overview

This module applies Explainable AI (XAI) to real decisions made by trained Deep Q-Network (DQN) agents in the Edge Computing environment.

Two explanation methods are implemented:

- SHAP (SHapley Additive exPlanations).
- LIME (Local Interpretable Model-agnostic Explanations).

## 2. Model and Environment

- Model: Trained DQN agents.
- Checkpoint: `Person4_DQN_Evaluation/models/dqn_agents.pt`
- Agent analyzed: Agent 0.
- Number of observation features: 9.
- Available actions:
  - 0: Local
  - 1: Edge
  - 2: Cloud

### Observation Features

1. task_size_mb
2. cpu_cycles_giga
3. deadline_ms
4. battery_fraction
5. local_cpu_ghz
6. edge_load_fraction
7. edge_network_latency_ms
8. uplink_bandwidth_mbps
9. cloud_extra_latency_ms

## 3. Decision Data Collection

The script `xai_examples.py` collects actual decisions from DQN agents while interacting with the environment.

Configuration:

- Episodes: 10
- Starting seed: 42
- Devices per episode: 5
- Total recorded decisions: 5,000

### Latest Action Distribution

| Action | Decisions | Percentage |
|---|---:|---:|
| Local | 3,599 | 71.98% |
| Edge | 826 | 16.52% |
| Cloud | 575 | 11.50% |
| **Total** | **5,000** | **100%** |

Output:

- `xai_decisions.csv`

The recorded data includes observations, selected actions, Q-values, latency, energy consumption, deadline outcomes, and rewards.

## 4. SHAP Explanation

The script `xai_shap.py` uses KernelExplainer to analyze the contribution of input features to the DQN action-value outputs.

Configuration:

- Background samples: 40
- Explained samples: 60
- Agent: 0
- Outputs explained: Q(Local), Q(Edge), and Q(Cloud)

### Latest SHAP Results

| Action Value | Most Important Feature | Mean Absolute SHAP |
|---|---|---:|
| Q(Local) | cpu_cycles_giga | 0.440311 |
| Q(Local) | deadline_ms | 0.355733 |
| Q(Edge) | task_size_mb | 0.428009 |
| Q(Edge) | deadline_ms | 0.207429 |
| Q(Cloud) | task_size_mb | 0.401274 |
| Q(Cloud) | deadline_ms | 0.184922 |

Mean absolute SHAP values estimate feature importance magnitude across the sampled decisions. They do not indicate the direction of a feature's effect.

Output:

- `shap_explanation.png`

## 5. LIME Explanation

The script `xai_lime.py` uses LimeTabularExplainer to explain an individual real decision.

Configuration:

- Agent: 0
- Regression-based local explanation
- Number of samples: 3,000
- Random state: 42

### Latest Selected Decision

- Selected action: Local
- Q(Local): 2.6717844
- Q(Edge): 1.0384725
- Q(Cloud): 1.0394101
- Decision margin: 1.6323743

### Main Feature Contributions

| Feature Condition | Contribution |
|---|---:|
| edge_load_fraction <= 0.20 | +0.369244 |
| task_size_mb > 3.92 | +0.282047 |
| cpu_cycles_giga <= 0.59 | +0.165130 |
| 0.99 < battery_fraction <= 1.00 | +0.018593 |
| 298.06 < deadline_ms <= 532.40 | +0.007257 |

These contributions explain the selected decision within the specific LIME local approximation.

Output:

- `lime_explanation.png`

## 6. How to Run

Run the following commands from the project parent directory:

```powershell
py .\EdgeOffload-RL-main\XAI\xai_examples.py
py .\EdgeOffload-RL-main\XAI\xai_shap.py
py .\EdgeOffload-RL-main\XAI\xai_lime.py
```

The scripts were executed successfully in the current project environment.

**Note:** Running `xai_examples.py` regenerates `xai_decisions.csv`. Running SHAP and LIME regenerates their respective visualization files. The results documentation should be updated whenever a new collection or analysis run changes the reported values.

## 7. Scope and Limitations

- The current XAI analysis explains DQN Agent 0, not all agents.
- SHAP and LIME analyze actual DQN decisions recorded in the environment.
- SHAP importance indicates contribution magnitude, not whether a feature increases or decreases a Q-value.
- LIME provides a local approximation for the selected decision.
- Explanations describe model behavior and do not establish causality.
- Results should be interpreted within the tested environment and sampled decisions.