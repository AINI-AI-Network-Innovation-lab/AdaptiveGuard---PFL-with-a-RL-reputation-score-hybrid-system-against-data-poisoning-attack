import csv
import logging
import os
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np
import pandas as pd
logger = logging.getLogger(__name__)

class MetricsTracker:
    """Centralized metrics tracking for FL experiments.
    
    Tracks per-round and per-client metrics:
    - Round metrics: global_f1, global_asr, global_accuracy, num_clients_selected
    - Client metrics: reputation, local_f1, local_asr, local_accuracy, is_attacker
    """

    def __init__(self, log_dir: str='logs'):
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        self.round_log_path = os.path.join(log_dir, 'round_metrics.csv')
        self._init_round_log()
        self.client_log_path = os.path.join(log_dir, 'client_metrics.csv')
        self._init_client_log()
        self.attack_log_path = os.path.join(log_dir, 'attack_detection.csv')
        self._init_attack_log()
        self.reputation_log_path = os.path.join(log_dir, 'reputation_updates.csv')
        self._init_reputation_log()

    def _init_round_log(self):
        """Initialize round metrics log."""
        if not os.path.exists(self.round_log_path):
            with open(self.round_log_path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['round', 'global_f1', 'global_asr', 'global_accuracy', 'num_clients_selected', 'num_attackers_detected', 'avg_reputation', 'min_reputation', 'max_reputation', 'avg_weight_divergence', 'max_weight_divergence'])

    def _init_client_log(self):
        """Initialize client metrics log."""
        if not os.path.exists(self.client_log_path):
            with open(self.client_log_path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['round', 'client_id', 'reputation', 'local_f1', 'local_asr', 'local_accuracy', 'is_attacker', 'selection_count', 'total_reward', 'weight_divergence'])

    def _init_attack_log(self):
        """Initialize attack detection log."""
        if not os.path.exists(self.attack_log_path):
            with open(self.attack_log_path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['round', 'true_attackers', 'detected_attackers', 'missed_attackers', 'false_positives', 'detection_rate'])

    def _init_reputation_log(self):
        """Initialize detailed reputation update log."""
        if not os.path.exists(self.reputation_log_path):
            with open(self.reputation_log_path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['round', 'client_id', 'selected', 'q_before', 'q_after', 'reward', 'cos_sim', 'gain', 'clamped_gain', 'client_asr', 'asr_penalty', 'cos_component', 'gain_component', 'is_byzantine', 'detection_score', 'combined_score'])

    def log_round(self, round_num: int, global_f1: float, global_asr: float, global_accuracy: float, num_clients: int, num_attackers_detected: int, reputations: List[float], weight_divergences: Optional[List[float]]=None):
        """Log round-level metrics."""
        with open(self.round_log_path, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([round_num, f'{global_f1:.4f}', f'{global_asr:.4f}', f'{global_accuracy:.4f}', num_clients, num_attackers_detected, f'{np.mean(reputations):.4f}' if reputations else '0.0', f'{np.min(reputations):.4f}' if reputations else '0.0', f'{np.max(reputations):.4f}' if reputations else '0.0', f'{np.mean(weight_divergences):.6f}' if weight_divergences else '0.0', f'{np.max(weight_divergences):.6f}' if weight_divergences else '0.0'])

    def log_client(self, round_num: int, client_id: int, reputation: float, local_f1: float, local_asr: float, local_accuracy: float, is_attacker: bool, selection_count: int=0, total_reward: float=0.0, weight_divergence: float=0.0):
        """Log client-level metrics."""
        with open(self.client_log_path, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([round_num, client_id, f'{reputation:.4f}', f'{local_f1:.4f}', f'{local_asr:.4f}', f'{local_accuracy:.4f}', 1 if is_attacker else 0, selection_count, f'{total_reward:.4f}', f'{weight_divergence:.6f}'])

    def log_reputation_update(self, round_num: int, client_id: int, selected: bool, q_before: float, q_after: float, reward: float, cos_sim: float, gain: float, clamped_gain: float, client_asr: float, asr_penalty: float, cos_component: float, gain_component: float, is_byzantine: bool, detection_score: float, combined_score: float):
        """Log detailed per-client reputation update trace."""
        with open(self.reputation_log_path, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([round_num, client_id, 1 if selected else 0, f'{q_before:.6f}', f'{q_after:.6f}', f'{reward:.6f}', f'{cos_sim:.6f}', f'{gain:.6f}', f'{clamped_gain:.6f}', f'{client_asr:.6f}', f'{asr_penalty:.6f}', f'{cos_component:.6f}', f'{gain_component:.6f}', 1 if is_byzantine else 0, f'{detection_score:.6f}', f'{combined_score:.6f}'])

    def log_attack_detection(self, round_num: int, true_attackers: List[int], detected_attackers: List[int]):
        """Log attack detection metrics."""
        true_set = set(true_attackers)
        detected_set = set(detected_attackers)
        missed = true_set - detected_set
        false_positives = detected_set - true_set
        detection_rate = len(detected_set & true_set) / len(true_set) if true_set else 0.0
        with open(self.attack_log_path, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([round_num, len(true_attackers), len(detected_attackers), len(missed), len(false_positives), f'{detection_rate:.4f}'])

    def get_summary(self) -> Dict:
        """Get experiment summary."""
        round_df = pd.read_csv(self.round_log_path) if os.path.exists(self.round_log_path) else None
        client_df = pd.read_csv(self.client_log_path) if os.path.exists(self.client_log_path) else None
        summary = {}
        if round_df is not None and len(round_df) > 0:
            summary['total_rounds'] = len(round_df)
            summary['avg_f1'] = round_df['global_f1'].mean()
            summary['avg_asr'] = round_df['global_asr'].mean()
            summary['final_accuracy'] = round_df['global_accuracy'].iloc[-1]
            summary['best_f1_round'] = round_df['global_f1'].idxmax() + 1
            summary['best_f1'] = round_df['global_f1'].max()
        if client_df is not None and len(client_df) > 0:
            low_rep = client_df[client_df['reputation'] < 0.3]
            summary['potential_attackers'] = low_rep['client_id'].unique().tolist()
        return summary

def load_metrics(log_dir: str='logs') -> Dict:
    """Load all metrics from log files."""
    tracker = MetricsTracker(log_dir)
    return tracker.get_summary()
