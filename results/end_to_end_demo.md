# End-to-End Demo: task input -> offloading decision -> measured outcome

Seed 42. Devices 0-2 use Q-Learning, devices 3-4 use DQN (greedy, no exploration).

| Step | Device | Algo | Task size (MB) | CPU (Gcyc) | Deadline (ms) | Battery | Edge load | Action | Latency (ms) | Energy (J) | Deadline met | Reward |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0 | Q-Learning | 3.98 | 0.99 | 1052 | 1.00 | 0.20 | Cloud | 468.1 | 0.60 | yes | 0.756 |
| 1 | 1 | Q-Learning | 3.64 | 0.37 | 1174 | 1.00 | 0.20 | Local | 184.8 | 0.55 | yes | 0.874 |
| 1 | 2 | Q-Learning | 3.93 | 1.61 | 285 | 1.00 | 0.20 | Cloud | 474.8 | 0.59 | NO | -0.733 |
| 1 | 3 | DQN | 2.53 | 0.87 | 1123 | 1.00 | 0.20 | Edge | 306.0 | 0.38 | yes | 0.839 |
| 1 | 4 | DQN | 3.40 | 1.68 | 616 | 1.00 | 0.20 | Edge | 433.8 | 0.51 | yes | 0.658 |
| 1 | all | - | - | - | - | - | - | edge users=2 | avg 373.5 | avg 0.53 | violations 20% | edge util 0.26 |
| 2 | 0 | Q-Learning | 1.52 | 1.20 | 217 | 1.00 | 0.26 | Cloud | 238.2 | 0.23 | NO | -0.476 |
| 2 | 1 | Q-Learning | 4.22 | 1.34 | 946 | 1.00 | 0.26 | Cloud | 512.5 | 0.63 | yes | 0.720 |
| 2 | 2 | Q-Learning | 2.10 | 1.95 | 1088 | 1.00 | 0.26 | Cloud | 318.0 | 0.31 | yes | 0.841 |
| 2 | 3 | DQN | 4.00 | 0.55 | 640 | 1.00 | 0.26 | Local | 275.2 | 0.83 | yes | 0.752 |
| 2 | 4 | DQN | 0.70 | 0.48 | 867 | 1.00 | 0.26 | Edge | 91.7 | 0.10 | yes | 0.930 |
| 2 | all | - | - | - | - | - | - | edge users=1 | avg 287.1 | avg 0.42 | violations 20% | edge util 0.21 |
| 3 | 0 | Q-Learning | 3.85 | 1.94 | 492 | 1.00 | 0.21 | Cloud | 454.6 | 0.58 | yes | 0.562 |
| 3 | 1 | Q-Learning | 2.17 | 1.05 | 349 | 0.99 | 0.21 | Edge | 331.2 | 0.33 | yes | 0.569 |
| 3 | 2 | Q-Learning | 1.08 | 1.06 | 388 | 1.00 | 0.21 | Edge | 224.1 | 0.16 | yes | 0.729 |
| 3 | 3 | DQN | 3.51 | 0.99 | 1024 | 0.99 | 0.21 | Edge | 460.1 | 0.53 | yes | 0.755 |
| 3 | 4 | DQN | 3.65 | 0.76 | 1024 | 1.00 | 0.21 | Edge | 451.3 | 0.55 | yes | 0.757 |
| 3 | all | - | - | - | - | - | - | edge users=4 | avg 384.3 | avg 0.43 | violations 0% | edge util 0.30 |
| 4 | 0 | Q-Learning | 4.12 | 0.90 | 453 | 0.99 | 0.30 | Local | 448.7 | 1.35 | yes | 0.489 |
| 4 | 1 | Q-Learning | 3.57 | 0.45 | 360 | 0.99 | 0.30 | Local | 225.8 | 0.68 | yes | 0.679 |
| 4 | 2 | Q-Learning | 0.53 | 1.62 | 848 | 0.99 | 0.30 | Cloud | 119.5 | 0.08 | yes | 0.914 |
| 4 | 3 | DQN | 3.67 | 1.61 | 632 | 0.99 | 0.30 | Edge | 417.5 | 0.55 | yes | 0.674 |
| 4 | 4 | DQN | 3.06 | 0.45 | 270 | 0.99 | 0.30 | Local | 225.8 | 0.68 | yes | 0.596 |
| 4 | all | - | - | - | - | - | - | edge users=1 | avg 287.5 | avg 0.67 | violations 0% | edge util 0.24 |
| 5 | 0 | Q-Learning | 3.51 | 1.05 | 743 | 0.99 | 0.24 | Cloud | 421.7 | 0.53 | yes | 0.716 |
| 5 | 1 | Q-Learning | 3.94 | 1.34 | 731 | 0.99 | 0.24 | Cloud | 471.1 | 0.59 | yes | 0.680 |
| 5 | 2 | Q-Learning | 3.02 | 0.75 | 182 | 0.99 | 0.24 | Local | 373.6 | 1.12 | NO | -0.897 |
| 5 | 3 | DQN | 2.47 | 0.59 | 579 | 0.99 | 0.24 | Local | 293.1 | 0.88 | yes | 0.716 |
| 5 | 4 | DQN | 4.34 | 0.62 | 211 | 0.99 | 0.24 | Edge | 459.6 | 0.65 | NO | -0.866 |
| 5 | all | - | - | - | - | - | - | edge users=1 | avg 403.8 | avg 0.75 | violations 40% | edge util 0.22 |
