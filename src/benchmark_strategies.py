"""
Benchmark aggregation strategies for comparison with PFL-IDS+RL
Implementations of Median, Trimmed Mean, and Multi-Krum
"""
import numpy as np
from typing import List, Tuple, Dict, Any, Union, Optional
import flwr as fl
from flwr.common import Parameters, ndarrays_to_parameters, FitRes
from flwr.server.client_proxy import ClientProxy
from flwr.server.strategy import FedAvg
import logging
logger = logging.getLogger(__name__)

def _extract_parameters(fit_res) -> List[np.ndarray]:
    """Extract parameters from Flower FitRes, handling serialized numpy arrays"""
    weights = []
    for param in fit_res.parameters.tensors:
        if isinstance(param, bytes):
            try:
                import io
                param_array = np.load(io.BytesIO(param), allow_pickle=True)
                if isinstance(param_array, np.ndarray):
                    weights.append(param_array.astype(np.float32))
                else:
                    weights.append(np.asarray(param_array, dtype=np.float32))
            except:
                try:
                    param_array = np.frombuffer(param, dtype=np.float32)
                    weights.append(param_array)
                except:
                    weights.append(np.asarray(param, dtype=np.float32))
        else:
            weights.append(np.asarray(param, dtype=np.float32))
    return weights

class MedianStrategy(FedAvg):
    """Median aggregation strategy - robust against outliers"""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.name = 'Median'

    def aggregate_fit(self, server_round: int, results: List[Tuple[ClientProxy, FitRes]], failures: List[Union[Tuple[ClientProxy, FitRes], BaseException]]) -> Tuple[Optional[Parameters], Dict[str, Any]]:
        """Aggregate using median of parameter values"""
        if not results:
            return (None, {})
        weights_results = [(_extract_parameters(fit_res), fit_res.num_examples) for (_, fit_res) in results]
        aggregated_weights = self._median_aggregate(weights_results)
        parameters = ndarrays_to_parameters(aggregated_weights)
        return (parameters, {})

    def _median_aggregate(self, weights_results: List[Tuple[List[np.ndarray], int]]) -> List[np.ndarray]:
        """Compute element-wise median across all clients"""
        if not weights_results:
            return []
        num_layers = len(weights_results[0][0])
        aggregated_weights = []
        for layer_idx in range(num_layers):
            layer_params = np.stack([weights[0][layer_idx] for weights in weights_results])
            median_param = np.median(layer_params, axis=0)
            aggregated_weights.append(median_param)
        return aggregated_weights

class TrimmedMeanStrategy(FedAvg):
    """Trimmed Mean aggregation strategy - removes extreme values"""

    def __init__(self, trim_ratio: float=0.1, **kwargs):
        super().__init__(**kwargs)
        self.trim_ratio = trim_ratio
        self.name = 'TrimmedMean'

    def aggregate_fit(self, server_round: int, results: List[Tuple[ClientProxy, FitRes]], failures: List[Union[Tuple[ClientProxy, FitRes], BaseException]]) -> Tuple[Optional[Parameters], Dict[str, Any]]:
        """Aggregate using trimmed mean"""
        if not results:
            return (None, {})
        weights_results = [(_extract_parameters(fit_res), fit_res.num_examples) for (_, fit_res) in results]
        aggregated_weights = self._trimmed_mean_aggregate(weights_results)
        parameters = ndarrays_to_parameters(aggregated_weights)
        return (parameters, {})

    def _trimmed_mean_aggregate(self, weights_results: List[Tuple[List[np.ndarray], int]]) -> List[np.ndarray]:
        """Compute trimmed mean across all clients"""
        if not weights_results:
            return []
        num_clients = len(weights_results)
        num_layers = len(weights_results[0][0])
        aggregated_weights = []
        trim_count = max(1, int(num_clients * self.trim_ratio))
        for layer_idx in range(num_layers):
            layer_params = [weights[0][layer_idx] for weights in weights_results]
            flattened_params = [param.flatten() for param in layer_params]
            mean_param = np.mean(flattened_params, axis=0)
            distances = [np.linalg.norm(param - mean_param) for param in flattened_params]
            sorted_indices = np.argsort(distances)
            keep_indices = sorted_indices[trim_count:num_clients - trim_count]
            kept_params = [layer_params[i] for i in keep_indices]
            trimmed_mean = np.mean(kept_params, axis=0)
            aggregated_weights.append(trimmed_mean)
        return aggregated_weights

class MultiKrumStrategy(FedAvg):
    """Multi-Krum aggregation strategy - robust against Byzantine failures"""

    def __init__(self, num_byzantine: int=6, **kwargs):
        super().__init__(**kwargs)
        self.num_byzantine = num_byzantine
        self.name = 'MultiKrum'

    def aggregate_fit(self, server_round: int, results: List[Tuple[ClientProxy, FitRes]], failures: List[Union[Tuple[ClientProxy, FitRes], BaseException]]) -> Tuple[Optional[Parameters], Dict[str, Any]]:
        """Aggregate using Multi-Krum"""
        if not results:
            return (None, {})
        weights_results = [(_extract_parameters(fit_res), fit_res.num_examples) for (_, fit_res) in results]
        aggregated_weights = self._multi_krum_aggregate(weights_results)
        parameters = ndarrays_to_parameters(aggregated_weights)
        return (parameters, {})

    def _multi_krum_aggregate(self, weights_results: List[Tuple[List[np.ndarray], int]]) -> List[np.ndarray]:
        """Compute Multi-Krum aggregation"""
        if not weights_results:
            return []
        num_clients = len(weights_results)
        num_layers = len(weights_results[0][0])
        num_selected = num_clients - self.num_byzantine - 1
        flattened_params = []
        for (weights, _) in weights_results:
            flattened = np.concatenate([param.flatten() for param in weights])
            flattened_params.append(flattened)
        distances = np.zeros((num_clients, num_clients))
        for i in range(num_clients):
            for j in range(num_clients):
                if i != j:
                    distances[i, j] = np.linalg.norm(flattened_params[i] - flattened_params[j])
        krum_scores = []
        for i in range(num_clients):
            sorted_distances = np.sort(distances[i])
            score = np.sum(sorted_distances[:num_selected])
            krum_scores.append(score)
        best_client_idx = np.argmin(krum_scores)
        best_weights = weights_results[best_client_idx][0]
        return best_weights

class FLDefenderStrategy(FedAvg):
    """FL-Defender strategy - simple reputation-based defense"""

    def __init__(self, reputation_threshold: float=0.3, **kwargs):
        super().__init__(**kwargs)
        self.reputation_threshold = reputation_threshold
        self.reputation_scores = {}
        self.name = 'FLDefender'

    def aggregate_fit(self, server_round: int, results: List[Tuple[ClientProxy, FitRes]], failures: List[Union[Tuple[ClientProxy, FitRes], BaseException]]) -> Tuple[Optional[Parameters], Dict[str, Any]]:
        """Aggregate using FL-Defender approach"""
        if not results:
            return (None, {})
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
        return super().aggregate_fit(server_round, filtered_results, failures)

    def _update_reputation_simple(self, client_id: str, performance_score: float):
        """Simple reputation update based on performance"""
        if client_id not in self.reputation_scores:
            self.reputation_scores[client_id] = 0.5
        momentum = 0.1
        self.reputation_scores[client_id] = (1 - momentum) * self.reputation_scores[client_id] + momentum * performance_score
        self.reputation_scores[client_id] = np.clip(self.reputation_scores[client_id], 0.0, 1.0)

def create_benchmark_strategy(strategy_name: str, **kwargs) -> FedAvg:
    """Create benchmark strategy by name"""
    strategies = {'median': MedianStrategy, 'trimmed_mean': TrimmedMeanStrategy, 'multi_krum': MultiKrumStrategy, 'fl_defender': FLDefenderStrategy}
    if strategy_name.lower() not in strategies:
        raise ValueError(f'Unknown strategy: {strategy_name}. Available: {list(strategies.keys())}')
    return strategies[strategy_name.lower()](**kwargs)
