import argparse
import csv
import logging
import os
from typing import Callable, Dict, List, Optional, Sequence, Tuple
import flwr as fl
from flwr.common import ndarrays_to_parameters, parameters_to_ndarrays
import numpy as np
import torch
from src.aggregator import RLReputationAggregator
from src.model import build_traffic_classifier
from src.strategy import RLReputationStrategy
from src.utils import load_sdn_dataset
logger = logging.getLogger(__name__)

class LoggingRLUcbStrategy(RLReputationStrategy):

    def __init__(self, log_path, aggregator, model_base, **kwargs):
        super().__init__(aggregator=aggregator, model_base=model_base, **kwargs)
        self.log_path = log_path
        self._ensure_log_file()

    def _ensure_log_file(self):
        d_name = os.path.dirname(self.log_path)
        if d_name:
            os.makedirs(d_name, exist_ok=True)
        if not os.path.exists(self.log_path):
            with open(self.log_path, 'w') as f:
                f.write('round,client_id,reputation\n')

    def aggregate_fit(self, server_round, results, failures):
        agg_res = super().aggregate_fit(server_round, results, failures)
        self._log_reputations(server_round)
        return agg_res

    def _log_reputations(self, server_round):
        with open(self.log_path, mode='a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            for (cid, data) in sorted(self.aggregator.clients.items()):
                q_val = data['total_reward'] / data['selection_count'] if data['selection_count'] > 0 else 0.0
                writer.writerow([server_round, cid, float(q_val)])

def split_validation_data(x, y, val_frac=0.15, seed=42):
    rng = np.random.default_rng(seed)
    idx = np.arange(x.shape[0])
    rng.shuffle(idx)
    split = int(x.shape[0] * (1.0 - val_frac))
    return (x[idx[:split]], y[idx[:split]], x[idx[split:]], y[idx[split:]])

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-path', type=str, required=True)
    parser.add_argument('--log-path', type=str, default='logs/reputation_log.csv')
    parser.add_argument('--num-domains', type=int, default=20)
    parser.add_argument('--num-rounds', type=int, default=50)
    parser.add_argument('--server-address', type=str, default='0.0.0.0:8080')
    parser.add_argument('--val-frac', type=float, default=0.15)
    return parser.parse_args()

def main():
    logging.basicConfig(level=logging.INFO)
    args = parse_args()
    (x, y, _) = load_sdn_dataset(args.data_path)
    num_classes = int(np.max(y)) + 1
    input_dim = x.shape[1]
    (_, _, x_val, y_val) = split_validation_data(x, y, val_frac=args.val_frac)
    aggregator = RLReputationAggregator(alpha=0.7, penalty=-2.0)
    model_base = build_traffic_classifier(input_dim=input_dim, output_dim=num_classes)
    initial_params = ndarrays_to_parameters([val.cpu().numpy() for val in model_base.parameters()])

    def fit_config(server_round: int):
        return {'server_round': server_round}
    strategy = LoggingRLUcbStrategy(log_path=args.log_path, aggregator=aggregator, model_base=model_base, initial_parameters=initial_params, validation_data=(x_val.astype(np.float32), y_val.astype(np.int64)), fraction_fit=0.5, min_fit_clients=int(args.num_domains * 0.7), min_available_clients=args.num_domains, on_fit_config_fn=fit_config)
    logger.info(f'Starting SDN FL Server on {args.server_address}')
    fl.server.start_server(server_address=args.server_address, config=fl.server.ServerConfig(num_rounds=args.num_rounds), strategy=strategy)
if __name__ == '__main__':
    main()
