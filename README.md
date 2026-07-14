## Key Features

1. **Personalized Representation Learning**: Split-model architecture with shared encoders and client-specific heads
2. **UCB-Based Client Selection**: Optimizes exploration-exploitation trade-off
3. **RL-Enhanced Reputation Aggregation**: EMA-based adaptive Byzantine defense

## Installation

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```





## Experiment Results

- `round_metrics.csv`: Global model performance per round
- `client_metrics.csv`: Per-client statistics
- `reputation_updates.csv`: Reputation score evolution
- `attack_detection.csv`: Byzantine detection metrics

## Output Metrics

- **F1-score**: Model classification performance
- **ASR**: Attack Success Rate (lower is better)
- **Accuracy**: Overall classification accuracy
- **Detection Rate**: Fraction of correctly identified Byzantine clients

**Authors**: Bao Hung Dinh, Huy Hieu Nguyen, Hai Anh Tran, Abdelhamid Mellouk
