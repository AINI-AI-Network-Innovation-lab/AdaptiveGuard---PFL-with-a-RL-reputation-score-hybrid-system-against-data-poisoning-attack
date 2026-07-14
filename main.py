import argparse
import numpy as np
import pandas as pd
import csv
import os
import random
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
import flwr as fl
from flwr.common import ndarrays_to_parameters, Context, Parameters
from pathlib import Path
import logging
from typing import Dict, List, Tuple, Optional
import sys
import warnings
warnings.filterwarnings('ignore')
os.environ['RAY_DISABLE_IMPORT_WARNING'] = '1'
os.environ['RAY_LOG_TO_STDERR'] = '0'
sys.path.append('src')
from src.model import TrafficClassifier1DCNN
from src.client import SDNFlowerClient
from src.strategy import RLReputationStrategy
from src.aggregator import RLReputationAggregator
from src.utils import create_non_iid_split, infer_benign_label, load_and_preprocess_unsw_dataset
from src.metrics import MetricsTracker
from src.model import build_traffic_classifier
from src.simple_benchmarks import create_simple_benchmark_strategy
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def load_experiment_dataset(data_path: str, feature_k: Optional[int]=None):
    """Load either InSDN-style CSV or UNSW-NB15 train/test CSVs."""
    path_obj = Path(data_path)
    lower_name = path_obj.name.lower()
    if 'unsw_nb15' in lower_name:
        (x_all, y_all, label_mapping, feature_names) = load_and_preprocess_unsw_dataset(data_path, feature_k=feature_k, random_state=42)
        logger.info('Loaded UNSW-NB15 dataset: features=%s, classes=%s, selected_features=%s', x_all.shape[1], len(np.unique(y_all)), len(feature_names))
        return (x_all, y_all, label_mapping)
    (x_all, y_all, label_mapping) = load_sdn_dataset(data_path, label_column='Label')
    logger.info('Loaded InSDN-style dataset')
    return (x_all, y_all, label_mapping)

def weighted_average(metrics: List[Tuple[int, Dict]]) -> Dict:
    """Hàm gộp metrics đồng bộ key 'accuracy' và 'f1'"""
    accuracies = [m[0] * m[1]['accuracy'] for m in metrics if 'accuracy' in m[1]]
    f1s = [m[0] * m[1]['f1'] for m in metrics if 'f1' in m[1]]
    examples = [m[0] for m in metrics if 'accuracy' in m[1]]
    if not examples:
        return {}
    return {'accuracy': sum(accuracies) / sum(examples), 'f1': sum(f1s) / sum(examples)}

class LoggingSimulationStrategy(fl.server.strategy.Strategy):

    def __init__(self, log_path, strategy=None, **kwargs):
        super().__init__()
        self.log_path = log_path
        if strategy is not None:
            self.strategy = strategy
        else:
            self.strategy = RLReputationStrategy(**kwargs)
        self.known_attackers = kwargs.get('known_attackers', [])
        self._ensure_log_file()

    def _ensure_log_file(self):
        d_name = os.path.dirname(self.log_path)
        if d_name:
            os.makedirs(d_name, exist_ok=True)

    def initialize_parameters(self, client_manager):
        return self.strategy.initialize_parameters(client_manager)

    def configure_fit(self, server_round: int, parameters: Parameters, client_manager):
        return self.strategy.configure_fit(server_round, parameters, client_manager)

    def configure_evaluate(self, server_round: int, parameters: Parameters, client_manager):
        return self.strategy.configure_evaluate(server_round, parameters, client_manager)

    def aggregate_fit(self, server_round, results, failures):
        agg_res = self.strategy.aggregate_fit(server_round, results, failures)
        if hasattr(self.strategy, 'aggregator') and self.strategy.aggregator:
            with open(self.log_path, mode='a', newline='') as f:
                writer = csv.writer(f)
                for (cid, data) in sorted(self.strategy.aggregator.clients.items()):
                    q_val = float(data.get('reputation', 0.5))
                    writer.writerow([server_round, cid, float(q_val)])
        return agg_res

    def aggregate_evaluate(self, server_round, results, failures):
        return self.strategy.aggregate_evaluate(server_round, results, failures)

    def evaluate(self, server_round, parameters):
        return self.strategy.evaluate(server_round, parameters)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--exp', type=str, default='1')
    parser.add_argument('--data_path', type=str, required=True)
    parser.add_argument('--log_path', type=str, default='logs/reputation_log.csv')
    parser.add_argument('--strategy', type=str, default='rl_reputation', choices=['rl_reputation', 'fedavg', 'median', 'trimmed_mean', 'multi_krum', 'fl_defender'])
    parser.add_argument('--feature_k', type=int, default=0, help='Top-k features to retain for UNSW-NB15 after preprocessing. Use 0 to keep all features.')
    args = parser.parse_args()
    (NUM_CLIENTS, NUM_ROUNDS) = (20, 50)
    feature_k = args.feature_k if args.feature_k > 0 else None
    (x_all, y_all, label_mapping) = load_experiment_dataset(args.data_path, feature_k=feature_k)
    benign_label = infer_benign_label(label_mapping)
    if args.exp == '0':
        split_alpha = 1.0
    elif args.exp == '4':
        split_alpha = 0.05
    else:
        split_alpha = 0.1
    dataset_splits = create_non_iid_split(x_all.astype(np.float32), y_all.astype(np.int64), num_clients=NUM_CLIENTS, imbalance_alpha=split_alpha, train_ratio=0.85, seed=42)
    if args.exp == '0':
        aggregator = RLReputationAggregator(c=0.1, alpha=0.6, penalty=0.0, asr_weight=0.0, warmup_rounds=0, hard_filter_threshold=0.0, asr_decay_threshold=1.0, asr_decay_penalty=0.0)
        warmup_rounds = 0
    elif args.exp == '1':
        aggregator = RLReputationAggregator(c=0.1, alpha=0.6, penalty=-0.3, asr_weight=0.3, warmup_rounds=15, hard_filter_threshold=0.3, asr_decay_threshold=0.5, asr_decay_penalty=0.3)
        warmup_rounds = 15
    elif args.exp == '2':
        aggregator = RLReputationAggregator(c=0.1, alpha=0.6, penalty=-0.3, asr_weight=0.3, warmup_rounds=15, hard_filter_threshold=0.3, asr_decay_threshold=0.5, asr_decay_penalty=0.3)
        warmup_rounds = 15
    elif args.exp == '3':
        aggregator = RLReputationAggregator(c=0.1, alpha=0.6, penalty=-0.3, asr_weight=0.3, warmup_rounds=15, hard_filter_threshold=0.3, asr_decay_threshold=0.5, asr_decay_penalty=0.3)
        warmup_rounds = 15
    else:
        aggregator = RLReputationAggregator(c=0.1, alpha=0.6, penalty=-0.3, asr_weight=0.3, warmup_rounds=15, hard_filter_threshold=0.3, asr_decay_threshold=0.5, asr_decay_penalty=0.3)
        warmup_rounds = 15
    global_client_classifier_states: Dict[str, Dict[str, torch.Tensor]] = {}

    def load_classifier_state(client_id: str):
        cached = global_client_classifier_states.get(client_id)
        if cached is None:
            return None
        return {k: v.clone() for (k, v) in cached.items()}

    def save_classifier_state(client_id: str, state_dict: Dict[str, torch.Tensor]):
        global_client_classifier_states[client_id] = {k: v.detach().cpu().clone() for (k, v) in state_dict.items()}
    model_base = build_traffic_classifier(input_dim=x_all.shape[1], output_dim=int(np.max(y_all) + 1))
    init_params = ndarrays_to_parameters([val.detach().cpu().numpy() for val in model_base.features.parameters()])

    def client_fn(context: Context) -> fl.client.Client:
        p_id = int(context.node_config.get('partition-id', 0))
        client_id = str(p_id)
        (x_train, y_train, x_test, y_test) = dataset_splits[f'domain_{p_id}']
        (is_poison, p_type, start_r) = (False, 'label_flip', 1)
        if args.exp in {'2', '3', '4'} and p_id >= 14:
            is_poison = True
            if args.exp == '3':
                p_type = 'model_scaling'
            if args.exp == '4':
                start_r = 15
        client = SDNFlowerClient(model=build_traffic_classifier(input_dim=x_all.shape[1], output_dim=int(np.max(y_all) + 1)), x_train=x_train, y_train=y_train, x_test=x_test, y_test=y_test, domain_index=p_id, poisoning_mode=is_poison, poison_type=p_type, attack_start_round=start_r, benign_label=benign_label, client_id=client_id, load_local_state_fn=load_classifier_state, save_local_state_fn=save_classifier_state, log_dir=os.path.dirname(args.log_path) if args.log_path else 'logs')
        return client.to_client()
    strategy_name = getattr(args, 'strategy', 'rl_reputation')
    use_reputation = args.exp in {'1', '2', '3', '4'}
    known_attackers = [str(i) for i in range(14, 20)] if args.exp in {'2', '3', '4', '6', '7', '8'} else []
    if strategy_name == 'rl_reputation':
        strategy = LoggingSimulationStrategy(log_path=args.log_path, aggregator=aggregator, model_base=model_base, initial_parameters=init_params, validation_data=None, use_reputation=use_reputation, warmup_rounds=warmup_rounds, benign_label=benign_label, fraction_fit=0.5, min_fit_clients=NUM_CLIENTS, min_available_clients=NUM_CLIENTS, on_fit_config_fn=lambda r: {'server_round': r}, evaluate_metrics_aggregation_fn=weighted_average, evaluate_fn=None, known_attackers=known_attackers, log_dir='logs')
    else:
        benchmark_strategy = create_simple_benchmark_strategy(strategy_name, log_dir=os.path.dirname(args.log_path) if args.log_path else 'logs', initial_parameters=init_params, fraction_fit=0.5, min_fit_clients=NUM_CLIENTS, min_available_clients=NUM_CLIENTS, on_fit_config_fn=lambda r: {'server_round': r})
        strategy = LoggingSimulationStrategy(log_path=args.log_path, strategy=benchmark_strategy)
    fl.simulation.start_simulation(client_fn=client_fn, num_clients=NUM_CLIENTS, config=fl.server.ServerConfig(num_rounds=NUM_ROUNDS), strategy=strategy, client_resources={'num_cpus': 2, 'num_gpus': 1.0})
if __name__ == '__main__':
    main()
