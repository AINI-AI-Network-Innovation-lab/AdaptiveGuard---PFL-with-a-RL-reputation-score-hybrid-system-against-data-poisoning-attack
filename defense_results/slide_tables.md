
# Final Experimental Results for Slides
Data from seed-42 benchmark in `defense_results/temp`

---

## All Scenarios: Macro F1-Score
| Method | Benign | Label Flipping | Model Scaling | Delayed Activation |
|--------|--------|----------------|---------------|--------------------|
| FedAvg | 0.7057 | 0.6988         | 0.5523        | 0.8073             |
| Krum | **0.7463** | **0.7333** | 0.6053        | **0.8654**         |
| Multi-Krum | 0.7433 | 0.7327 | **0.7215** | 0.7724 |
| pFL-IDS | 0.7345 | **0.7346** | 0.7166 | 0.8355 |
| AdaptiveGuard | 0.7154 | 0.7314 | 0.6970 | 0.8603 |

---

## All Scenarios: Weighted F1-Score
| Method | Benign | Label Flipping | Model Scaling | Delayed Activation |
|--------|--------|----------------|---------------|--------------------|
| FedAvg | 0.9473 | 0.9480         | 0.9300        | 0.9590             |
| Krum | 0.9561 | 0.9550         | 0.9350        | 0.9652             |
| Multi-Krum | 0.9575 | 0.9555 | 0.9498 | 0.9580 |
| pFL-IDS | 0.9550 | 0.9556 | 0.9517 | 0.9603 |
| AdaptiveGuard | 0.9500 | 0.9559 | 0.9428 | 0.9641 |

---

## All Scenarios: Attack Success Rate (ASR) - Lower is Better
| Method | Benign | Label Flipping | Model Scaling | Delayed Activation |
|--------|--------|----------------|---------------|--------------------|
| FedAvg | 0.0106 | 0.0135         | 0.0266        | 0.0077             |
| Krum | 0.0116 | **0.0110**     | 0.0247        | 0.0080             |
| Multi-Krum | 0.0137 | 0.0152 | **0.0123** | 0.0150 |
| pFL-IDS | 0.0128 | 0.0126 | 0.0170 | 0.0127 |
| AdaptiveGuard | 0.0217 | 0.0139 | 0.0197 | **0.0078** |
