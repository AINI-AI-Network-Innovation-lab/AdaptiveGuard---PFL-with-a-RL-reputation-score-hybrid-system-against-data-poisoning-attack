Key Features
Personalized Representation Learning: Split-model architecture with shared encoders and client-specific heads
UCB-Based Client Selection: Optimizes exploration-exploitation trade-off
RL-Enhanced Reputation Aggregation: EMA-based adaptive Byzantine defense

Installation
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt


Experiment Results
round_metrics.csv: Global model performance per round
client_metrics.csv: Per-client statistics
reputation_updates.csv: Reputation score evolution
attack_detection.csv: Byzantine detection metrics
Output Metrics
F1-score: Model classification performance
ASR: Attack Success Rate (lower is better)
Accuracy: Overall classification accuracy
Detection Rate: Fraction of correctly identified Byzantine clients
