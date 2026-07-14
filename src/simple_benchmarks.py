"""
Simple benchmark strategies using Flower's proper parameter handling
Key: Use parameters_to_ndarrays() from flwr.common (same as strategy.py)
"""
import numpy as np
from typing import List, Tuple, Dict, Any, Union, Optional
import flwr as fl
from flwr.common import Parameters, ndarrays_to_parameters, parameters_to_ndarrays, FitRes
from flwr.server.client_proxy import ClientProxy
from flwr.server.strategy import FedAvg
from .metrics import MetricsTracker
import logging
logger = logging.getLogger(__name__)

class SimpleMedianStrategy(FedAvg):
    """Median aggregation strategy - robust against outliers"""

    def __init__(self, log_dir: str='logs', **kwargs):
        super().__init__(**kwargs)
        self.name = 'Median'
        self.metrics_tracker = MetricsTracker(log_dir)
        self.last_client_metrics = {}

    def aggregate_fit(self, server_round: int, results: List[Tuple[ClientProxy, FitRes]], failures: List[Union[Tuple[ClientProxy, FitRes], BaseException]]) -> Tuple[Optional[Parameters], Dict[str, Any]]:
        if not results:
            return (None, {})
        self.last_client_metrics = {r[0].cid: {'accuracy': float(r[1].metrics.get('local_accuracy', r[1].metrics.get('accuracy', 0.0))), 'f1': float(r[1].metrics.get('local_f1', r[1].metrics.get('f1', 0.0))), 'asr': float(r[1].metrics.get('local_asr', r[1].metrics.get('asr', 0.0))), 'num_samples': int(r[1].metrics.get('num_samples', 0))} for r in results}
        weights_list = [[np.asarray(w, dtype=np.float32) for w in parameters_to_ndarrays(fit_res.parameters)] for (_, fit_res) in results]
        num_layers = len(weights_list[0])
        median_weights = []
        for layer_idx in range(num_layers):
            layer_params = np.stack([w[layer_idx] for w in weights_list])
            median_param = np.median(layer_params, axis=0)
            median_weights.append(median_param.astype(np.float32))
        self._log_metrics(server_round, len(results))
        self._save_model(server_round, ndarrays_to_parameters(median_weights))
        return (ndarrays_to_parameters(median_weights), {})

    def _save_model(self, server_round: int, parameters: Parameters):
        """Save model parameters to file."""
        import os
        import pickle
        model_dir = os.path.join(self.metrics_tracker.log_dir, 'models')
        os.makedirs(model_dir, exist_ok=True)
        model_path = os.path.join(model_dir, f'model_round_{server_round}.pkl')
        with open(model_path, 'wb') as f:
            pickle.dump(parameters, f)

    def _log_metrics(self, server_round: int, num_clients: int):
        """Log round metrics to CSV."""
        if not self.last_client_metrics:
            return
        total_samples = sum((m['num_samples'] for m in self.last_client_metrics.values()))
        if total_samples == 0:
            total_samples = len(self.last_client_metrics)
        global_f1 = sum((m['f1'] * m['num_samples'] for m in self.last_client_metrics.values())) / total_samples
        global_asr = sum((m['asr'] * m['num_samples'] for m in self.last_client_metrics.values())) / total_samples
        global_acc = sum((m['accuracy'] * m['num_samples'] for m in self.last_client_metrics.values())) / total_samples
        self.metrics_tracker.log_round(round_num=server_round, global_f1=global_f1, global_asr=global_asr, global_accuracy=global_acc, num_clients=num_clients, num_attackers_detected=0, reputations=[0.5] * num_clients)

class SimpleTrimmedMeanStrategy(FedAvg):
    """Trimmed Mean aggregation strategy - removes extreme values"""

    def __init__(self, trim_ratio: float=0.1, log_dir: str='logs', **kwargs):
        super().__init__(**kwargs)
        self.trim_ratio = trim_ratio
        self.name = 'TrimmedMean'
        self.metrics_tracker = MetricsTracker(log_dir)
        self.last_client_metrics = {}

    def aggregate_fit(self, server_round: int, results: List[Tuple[ClientProxy, FitRes]], failures: List[Union[Tuple[ClientProxy, FitRes], BaseException]]) -> Tuple[Optional[Parameters], Dict[str, Any]]:
        if not results:
            return (None, {})
        self.last_client_metrics = {r[0].cid: {'accuracy': float(r[1].metrics.get('local_accuracy', r[1].metrics.get('accuracy', 0.0))), 'f1': float(r[1].metrics.get('local_f1', r[1].metrics.get('f1', 0.0))), 'asr': float(r[1].metrics.get('local_asr', r[1].metrics.get('asr', 0.0))), 'num_samples': int(r[1].metrics.get('num_samples', 0))} for r in results}
        weights_list = [[np.asarray(w, dtype=np.float32) for w in parameters_to_ndarrays(fit_res.parameters)] for (_, fit_res) in results]
        num_clients = len(weights_list)
        num_layers = len(weights_list[0])
        trim_count = max(1, int(num_clients * self.trim_ratio))
        trimmed_weights = []
        for layer_idx in range(num_layers):
            flattened = [weights_list[i][layer_idx].flatten() for i in range(num_clients)]
            mean_param = np.mean(flattened, axis=0)
            distances = [np.linalg.norm(p - mean_param) for p in flattened]
            sorted_idx = np.argsort(distances)
            keep_idx = sorted_idx[trim_count:num_clients - trim_count]
            if len(keep_idx) == 0:
                keep_idx = sorted_idx
            kept = [weights_list[i][layer_idx] for i in keep_idx]
            trimmed_weights.append(np.mean(kept, axis=0).astype(np.float32))
        self._log_metrics(server_round, len(results))
        self._save_model(server_round, ndarrays_to_parameters(trimmed_weights))
        return (ndarrays_to_parameters(trimmed_weights), {})

    def _save_model(self, server_round: int, parameters: Parameters):
        """Save model parameters to file."""
        import os
        import pickle
        model_dir = os.path.join(self.metrics_tracker.log_dir, 'models')
        os.makedirs(model_dir, exist_ok=True)
        model_path = os.path.join(model_dir, f'model_round_{server_round}.pkl')
        with open(model_path, 'wb') as f:
            pickle.dump(parameters, f)

    def _log_metrics(self, server_round: int, num_clients: int):
        """Log round metrics to CSV."""
        if not self.last_client_metrics:
            return
        total_samples = sum((m['num_samples'] for m in self.last_client_metrics.values()))
        if total_samples == 0:
            total_samples = len(self.last_client_metrics)
        global_f1 = sum((m['f1'] * m['num_samples'] for m in self.last_client_metrics.values())) / total_samples
        global_asr = sum((m['asr'] * m['num_samples'] for m in self.last_client_metrics.values())) / total_samples
        global_acc = sum((m['accuracy'] * m['num_samples'] for m in self.last_client_metrics.values())) / total_samples
        self.metrics_tracker.log_round(round_num=server_round, global_f1=global_f1, global_asr=global_asr, global_accuracy=global_acc, num_clients=num_clients, num_attackers_detected=0, reputations=[0.5] * num_clients)

class SimpleMultiKrumStrategy(FedAvg):
    """Multi-Krum aggregation strategy - robust against Byzantine failures"""

    def __init__(self, num_byzantine: int=6, log_dir: str='logs', **kwargs):
        super().__init__(**kwargs)
        self.num_byzantine = num_byzantine
        self.name = 'MultiKrum'
        self.metrics_tracker = MetricsTracker(log_dir)
        self.last_client_metrics = {}

    def aggregate_fit(self, server_round: int, results: List[Tuple[ClientProxy, FitRes]], failures: List[Union[Tuple[ClientProxy, FitRes], BaseException]]) -> Tuple[Optional[Parameters], Dict[str, Any]]:
        if not results:
            return (None, {})
        self.last_client_metrics = {r[0].cid: {'accuracy': float(r[1].metrics.get('local_accuracy', r[1].metrics.get('accuracy', 0.0))), 'f1': float(r[1].metrics.get('local_f1', r[1].metrics.get('f1', 0.0))), 'asr': float(r[1].metrics.get('local_asr', r[1].metrics.get('asr', 0.0))), 'num_samples': int(r[1].metrics.get('num_samples', 0))} for r in results}
        weights_list = [[np.asarray(w, dtype=np.float32) for w in parameters_to_ndarrays(fit_res.parameters)] for (_, fit_res) in results]
        num_clients = len(weights_list)
        num_selected = max(1, num_clients - self.num_byzantine - 1)
        flattened = [np.concatenate([w.flatten() for w in weights]) for weights in weights_list]
        distances = np.zeros((num_clients, num_clients))
        for i in range(num_clients):
            for j in range(num_clients):
                if i != j:
                    distances[i, j] = np.linalg.norm(flattened[i] - flattened[j])
        krum_scores = []
        for i in range(num_clients):
            sorted_d = np.sort(distances[i])
            score = np.sum(sorted_d[1:num_selected + 1])
            krum_scores.append(score)
        best_idx = np.argmin(krum_scores)
        best_weights = weights_list[best_idx]
        self._log_metrics(server_round, len(results))
        self._save_model(server_round, ndarrays_to_parameters(best_weights))
        return (ndarrays_to_parameters(best_weights), {})

    def _save_model(self, server_round: int, parameters: Parameters):
        """Save model parameters to file."""
        import os
        import pickle
        model_dir = os.path.join(self.metrics_tracker.log_dir, 'models')
        os.makedirs(model_dir, exist_ok=True)
        model_path = os.path.join(model_dir, f'model_round_{server_round}.pkl')
        with open(model_path, 'wb') as f:
            pickle.dump(parameters, f)

    def _log_metrics(self, server_round: int, num_clients: int):
        """Log round metrics to CSV."""
        if not self.last_client_metrics:
            return
        total_samples = sum((m['num_samples'] for m in self.last_client_metrics.values()))
        if total_samples == 0:
            total_samples = len(self.last_client_metrics)
        global_f1 = sum((m['f1'] * m['num_samples'] for m in self.last_client_metrics.values())) / total_samples
        global_asr = sum((m['asr'] * m['num_samples'] for m in self.last_client_metrics.values())) / total_samples
        global_acc = sum((m['accuracy'] * m['num_samples'] for m in self.last_client_metrics.values())) / total_samples
        self.metrics_tracker.log_round(round_num=server_round, global_f1=global_f1, global_asr=global_asr, global_accuracy=global_acc, num_clients=num_clients, num_attackers_detected=0, reputations=[0.5] * num_clients)

class SimpleFLDefenderStrategy(FedAvg):
    """Simple FL-Defender strategy"""

    def __init__(self, reputation_threshold: float=0.3, log_dir: str='logs', **kwargs):
        super().__init__(**kwargs)
        self.reputation_threshold = reputation_threshold
        self.reputation_scores = {}
        self.name = 'FLDefender'
        self.metrics_tracker = MetricsTracker(log_dir)
        self.last_client_metrics = {}

    def aggregate_fit(self, server_round: int, results: List[Tuple[ClientProxy, FitRes]], failures: List[Union[Tuple[ClientProxy, FitRes], BaseException]]) -> Tuple[Optional[Parameters], Dict[str, Any]]:
        """Aggregate using FL-Defender approach"""
        if not results:
            return (None, {})
        self.last_client_metrics = {r[0].cid: {'accuracy': float(r[1].metrics.get('local_accuracy', r[1].metrics.get('accuracy', 0.0))), 'f1': float(r[1].metrics.get('local_f1', r[1].metrics.get('f1', 0.0))), 'asr': float(r[1].metrics.get('local_asr', r[1].metrics.get('asr', 0.0))), 'num_samples': int(r[1].metrics.get('num_samples', 0))} for r in results}
        for (client_proxy, _) in results:
            client_id = str(client_proxy.cid)
            if client_id not in self.reputation_scores:
                self.reputation_scores[client_id] = 0.5
        filtered_results = []
        for (client_proxy, fit_res) in results:
            client_id = str(client_proxy.cid)
            if self.reputation_scores[client_id] >= self.reputation_threshold:
                filtered_results.append((client_proxy, fit_res))
        if not filtered_results:
            filtered_results = results
        self._log_metrics(server_round, len(results))
        result = super().aggregate_fit(server_round, filtered_results, failures)
        if result[0] is not None:
            self._save_model(server_round, result[0])
        return result

    def _save_model(self, server_round: int, parameters: Parameters):
        """Save model parameters to file."""
        import os
        import pickle
        model_dir = os.path.join(self.metrics_tracker.log_dir, 'models')
        os.makedirs(model_dir, exist_ok=True)
        model_path = os.path.join(model_dir, f'model_round_{server_round}.pkl')
        with open(model_path, 'wb') as f:
            pickle.dump(parameters, f)

    def _log_metrics(self, server_round: int, num_clients: int):
        """Log round metrics to CSV."""
        if not self.last_client_metrics:
            return
        total_samples = sum((m['num_samples'] for m in self.last_client_metrics.values()))
        if total_samples == 0:
            total_samples = len(self.last_client_metrics)
        global_f1 = sum((m['f1'] * m['num_samples'] for m in self.last_client_metrics.values())) / total_samples
        global_asr = sum((m['asr'] * m['num_samples'] for m in self.last_client_metrics.values())) / total_samples
        global_acc = sum((m['accuracy'] * m['num_samples'] for m in self.last_client_metrics.values())) / total_samples
        self.metrics_tracker.log_round(round_num=server_round, global_f1=global_f1, global_asr=global_asr, global_accuracy=global_acc, num_clients=num_clients, num_attackers_detected=0, reputations=[0.5] * num_clients)

class SimpleFedAvgStrategy(FedAvg):
    """Standard FedAvg with metrics logging for baseline comparison"""

    def __init__(self, log_dir: str='logs', **kwargs):
        super().__init__(**kwargs)
        self.name = 'FedAvg'
        self.metrics_tracker = MetricsTracker(log_dir)
        self.last_client_metrics = {}

    def aggregate_fit(self, server_round: int, results: List[Tuple[ClientProxy, FitRes]], failures: List[Union[Tuple[ClientProxy, FitRes], BaseException]]) -> Tuple[Optional[Parameters], Dict[str, Any]]:
        if not results:
            return (None, {})
        self.last_client_metrics = {r[0].cid: {'accuracy': float(r[1].metrics.get('local_accuracy', r[1].metrics.get('accuracy', 0.0))), 'f1': float(r[1].metrics.get('local_f1', r[1].metrics.get('f1', 0.0))), 'asr': float(r[1].metrics.get('local_asr', r[1].metrics.get('asr', 0.0))), 'num_samples': int(r[1].metrics.get('num_samples', 0))} for r in results}
        result = super().aggregate_fit(server_round, results, failures)
        self._log_metrics(server_round, len(results))
        if result[0] is not None:
            self._save_model(server_round, result[0])
        return result

    def _save_model(self, server_round: int, parameters: Parameters):
        """Save model parameters to file."""
        import os
        import pickle
        model_dir = os.path.join(self.metrics_tracker.log_dir, 'models')
        os.makedirs(model_dir, exist_ok=True)
        model_path = os.path.join(model_dir, f'model_round_{server_round}.pkl')
        with open(model_path, 'wb') as f:
            pickle.dump(parameters, f)

    def _log_metrics(self, server_round: int, num_clients: int):
        """Log round metrics to CSV."""
        if not self.last_client_metrics:
            return
        total_samples = sum((m['num_samples'] for m in self.last_client_metrics.values()))
        if total_samples == 0:
            total_samples = len(self.last_client_metrics)
        global_f1 = sum((m['f1'] * m['num_samples'] for m in self.last_client_metrics.values())) / total_samples
        global_asr = sum((m['asr'] * m['num_samples'] for m in self.last_client_metrics.values())) / total_samples
        global_acc = sum((m['accuracy'] * m['num_samples'] for m in self.last_client_metrics.values())) / total_samples
        self.metrics_tracker.log_round(round_num=server_round, global_f1=global_f1, global_asr=global_asr, global_accuracy=global_acc, num_clients=num_clients, num_attackers_detected=0, reputations=[0.5] * num_clients)

def create_simple_benchmark_strategy(strategy_name: str, **kwargs) -> FedAvg:
    """Create simple benchmark strategy by name"""
    strategies = {'fedavg': SimpleFedAvgStrategy, 'median': SimpleMedianStrategy, 'trimmed_mean': SimpleTrimmedMeanStrategy, 'multi_krum': SimpleMultiKrumStrategy, 'fl_defender': SimpleFLDefenderStrategy}
    if strategy_name.lower() not in strategies:
        raise ValueError(f'Unknown strategy: {strategy_name}. Available: {list(strategies.keys())}')
    return strategies[strategy_name.lower()](**kwargs)
