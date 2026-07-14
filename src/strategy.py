import os
import pickle
import numpy as np
import torch
from typing import Dict, List, Optional, Tuple
from flwr.common import FitIns, Parameters, ndarrays_to_parameters, parameters_to_ndarrays
from flwr.server.strategy import FedAvg
from .utils import attack_success_rate_mp, f1_score
from .metrics import MetricsTracker

class RLReputationStrategy(FedAvg):

    def __init__(self, aggregator, model_base, validation_data=None, use_reputation=True, warmup_rounds=10, benign_label: int=0, log_dir: str='logs', known_attackers: Optional[List[str]]=None, **kwargs):
        fedavg_kwargs = {}
        valid_fedavg_params = ['fraction_fit', 'fraction_evaluate', 'min_fit_clients', 'min_evaluate_clients', 'min_available_clients', 'evaluate_fn', 'on_fit_config_fn', 'on_evaluate_config_fn', 'accept_failures', 'initial_parameters', 'fit_metrics_aggregation_fn', 'evaluate_metrics_aggregation_fn']
        for (key, value) in kwargs.items():
            if key in valid_fedavg_params:
                fedavg_kwargs[key] = value
        super().__init__(**fedavg_kwargs)
        self.aggregator = aggregator
        self.model = model_base
        self.validation_data = validation_data
        self.benign_label = int(benign_label)
        self.use_reputation = use_reputation
        self.warmup_rounds = warmup_rounds
        self.previous_f1 = 0.0
        self.previous_asr = 0.0
        self.current_global_weights = None
        self.log_dir = log_dir
        self.known_attackers = set((str(cid) for cid in known_attackers or []))
        self.metrics_tracker = MetricsTracker(log_dir)
        self.last_selected_client_ids: List[str] = []
        self.proxy_to_client_id: Dict[str, str] = {}
        self.client_attack_flags: Dict[str, bool] = {}

    def _select_detected_attackers_for_metrics(self, client_records: List[Dict[str, float]], server_round: int) -> List[str]:
        """Choose suspicious clients for detection-rate logging.

        The aggregation path already uses conservative hard filtering to avoid
        collapsing under non-IID drift. Detection metrics, however, should
        reflect which clients look suspicious in the current round, using the
        signals we actually log: local ASR, local F1, and relative combined
        score within the selected cohort.
        """
        if server_round <= self.warmup_rounds or len(client_records) < 4:
            return []
        combined_scores = np.asarray([float(record['combined_score']) for record in client_records], dtype=np.float32)
        detection_scores = np.asarray([float(record['detection_score']) for record in client_records], dtype=np.float32)
        combined_threshold = float(np.quantile(combined_scores, 0.6))
        detection_threshold = float(np.quantile(detection_scores, 0.5))
        asr_trigger = float(getattr(self.aggregator, 'asr_decay_threshold', 0.5))
        detected: List[str] = []
        for record in client_records:
            local_asr = float(record['local_asr'])
            local_f1 = float(record['local_f1'])
            low_combined = float(record['combined_score']) <= combined_threshold
            low_detection = float(record['detection_score']) <= detection_threshold
            high_asr = local_asr >= asr_trigger
            very_low_f1 = local_f1 <= 0.05
            if low_combined and (high_asr or (very_low_f1 and low_detection)):
                detected.append(str(record['proxy_cid']))
        return detected

    def configure_fit(self, server_round, parameters, client_manager):
        self.current_global_weights = parameters_to_ndarrays(parameters)
        available_clients = client_manager.all()
        if not available_clients:
            return []
        for cid in available_clients:
            self.aggregator._ensure_client(cid)
        config = self.on_fit_config_fn(server_round) if self.on_fit_config_fn else {}
        if self.use_reputation:
            num_sel = min(len(available_clients), max(self.min_fit_clients, int(self.fraction_fit * len(available_clients))))
            selected_ids = self.aggregator.select_clients(num_sel)
            proxies = [available_clients[cid] for cid in selected_ids if cid in available_clients]
            self.last_selected_client_ids = [str(p.cid) for p in proxies]
            return [(p, FitIns(parameters, config)) for p in proxies]
        else:
            instructions = super().configure_fit(server_round, parameters, client_manager)
            self.last_selected_client_ids = [str(proxy.cid) for (proxy, _) in instructions]
            return instructions

    def aggregate_fit(self, server_round, results, failures):
        if not results:
            return (None, {})
        updates = [(r[0].cid, parameters_to_ndarrays(r[1].parameters)) for r in results]
        result_metrics = {str(r[0].cid): r[1].metrics for r in results}
        for (proxy_cid, metrics) in result_metrics.items():
            actual_cid = str(metrics.get('client_id', proxy_cid))
            self.proxy_to_client_id[proxy_cid] = actual_cid
            self.client_attack_flags[proxy_cid] = bool(int(metrics.get('is_attacker', 0)))
        agg_result = self.aggregator.aggregate(updates, base_weights=self.current_global_weights)
        if isinstance(agg_result, tuple) and len(agg_result) == 2:
            (agg_w, detected_attackers) = agg_result
        else:
            agg_w = agg_result
            detected_attackers = []
        if agg_w is None:
            self.current_global_weights = self.current_global_weights
            return (None, {})
        base_w = self.current_global_weights
        selected_ids = [str(r[0].cid) for r in results]
        weight_divergences = []
        total_samples = 0
        weighted_f1 = 0.0
        weighted_asr = 0.0
        weighted_acc = 0.0
        metric_detection_records: List[Dict[str, float]] = []
        for (cid, w) in updates:
            metrics = result_metrics[str(cid)]
            actual_cid = self.proxy_to_client_id.get(str(cid), str(cid))
            num_samples = int(metrics.get('num_samples', 0))
            local_f1 = float(metrics.get('local_f1', metrics.get('f1', 0.5)))
            local_asr = float(metrics.get('local_asr', metrics.get('asr', 0.0)))
            local_acc = float(metrics.get('local_accuracy', metrics.get('accuracy', 0.0)))
            cos_sim = self.aggregator._compute_cosine_similarity(w, base_w) if base_w is not None else 0.5
            rep_info = self.aggregator.update_reputation(cid, cos_sim, local_f1, local_asr)
            detection_score = float(self.aggregator.last_detection_scores.get(cid, 1.0))
            combined_score = float(self.aggregator.last_combined_scores.get(cid, 1.0))
            divergence = 0.0
            if base_w is not None:
                divergence = float(np.linalg.norm(self.aggregator._serialize(w) - self.aggregator._serialize(base_w)))
            weight_divergences.append(divergence)
            metric_detection_records.append({'proxy_cid': str(cid), 'client_id': actual_cid, 'local_f1': local_f1, 'local_asr': local_asr, 'detection_score': detection_score, 'combined_score': combined_score})
            total_samples += num_samples
            weighted_f1 += local_f1 * num_samples
            weighted_asr += local_asr * num_samples
            weighted_acc += local_acc * num_samples
            self.metrics_tracker.log_reputation_update(round_num=server_round, client_id=int(actual_cid), selected=True, q_before=rep_info['q_before'], q_after=rep_info['q_after'], reward=rep_info['reward'], cos_sim=rep_info['cos_sim'], gain=rep_info['gain'], clamped_gain=rep_info['clamped_gain'], client_asr=rep_info['client_asr'], asr_penalty=rep_info['asr_penalty'], cos_component=rep_info['cos_component'], gain_component=rep_info['gain_component'], is_byzantine=rep_info['is_byzantine'], detection_score=detection_score, combined_score=combined_score)
        if total_samples == 0:
            total_samples = len(results)
        round_global_f1 = weighted_f1 / total_samples if total_samples else 0.0
        round_global_asr = weighted_asr / total_samples if total_samples else 0.0
        round_global_acc = weighted_acc / total_samples if total_samples else 0.0
        reputations = []
        sorted_clients = sorted(self.aggregator.clients.items(), key=lambda x: int(self.proxy_to_client_id.get(str(x[0]), str(x[0]))))
        for (cid, client_data) in sorted_clients:
            reputations.append(float(client_data.get('reputation', 0.5)))
            selected = str(cid) in selected_ids
            actual_cid = self.proxy_to_client_id.get(str(cid), str(cid))
            if selected:
                metrics = result_metrics[str(cid)]
                local_f1 = float(metrics.get('local_f1', metrics.get('f1', 0.0)))
                local_asr = float(metrics.get('local_asr', metrics.get('asr', 0.0)))
                local_acc = float(metrics.get('local_accuracy', metrics.get('accuracy', 0.0)))
                divergence = weight_divergences[selected_ids.index(str(cid))]
            else:
                local_f1 = 0.0
                local_asr = 0.0
                local_acc = 0.0
                divergence = 0.0
            self.metrics_tracker.log_client(round_num=server_round, client_id=int(actual_cid), reputation=float(client_data.get('reputation', 0.5)), local_f1=local_f1, local_asr=local_asr, local_accuracy=local_acc, is_attacker=self.client_attack_flags.get(str(cid), False), selection_count=int(client_data.get('selection_count', 0)), total_reward=float(client_data.get('total_reward', 0.0)), weight_divergence=divergence)
        metric_detected_proxy_ids = set((str(cid) for cid in detected_attackers))
        metric_detected_proxy_ids.update(self._select_detected_attackers_for_metrics(metric_detection_records, server_round=server_round))
        true_attackers = [int(self.proxy_to_client_id.get(cid, cid)) for cid in selected_ids if self.client_attack_flags.get(cid, False)]
        detected_attackers = [int(self.proxy_to_client_id.get(str(cid), str(cid))) for cid in metric_detected_proxy_ids if str(cid) in self.proxy_to_client_id]
        self.metrics_tracker.log_attack_detection(round_num=server_round, true_attackers=true_attackers, detected_attackers=detected_attackers)
        self.metrics_tracker.log_round(round_num=server_round, global_f1=round_global_f1, global_asr=round_global_asr, global_accuracy=round_global_acc, num_clients=len(results), num_attackers_detected=len(detected_attackers), reputations=reputations, weight_divergences=weight_divergences)
        self._save_model(server_round, ndarrays_to_parameters(agg_w))
        self.current_global_weights = agg_w
        return (ndarrays_to_parameters(agg_w), {})

    def _save_model(self, server_round: int, parameters: Parameters):
        model_dir = os.path.join(self.log_dir, 'models')
        os.makedirs(model_dir, exist_ok=True)
        model_path = os.path.join(model_dir, f'model_round_{server_round}.pkl')
        with open(model_path, 'wb') as f:
            pickle.dump(parameters, f)

    def _compute_validation_gain(self, weights):
        """
        Compute gain/reward matching the experimental design
        """
        if self.validation_data is None:
            return 0.0
        feature_params = list(self.model.features.parameters())
        if len(feature_params) != len(weights):
            print(f'DEBUG: Params mismatch! Feature params: {len(feature_params)}, Weights: {len(weights)}')
            return 0.0
        for (p, w) in zip(feature_params, weights):
            p.data = torch.from_numpy(w).to(p.device)
        self.model.eval()
        (x_val, y_val) = self.validation_data
        x_tensor = torch.from_numpy(x_val).float()
        with torch.no_grad():
            outputs = self.model(x_tensor)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
        curr_f1 = f1_score(y_val, preds, average='macro')
        TARGET_LABEL_BENIGN = self.benign_label
        poison_check_idx = np.where(y_val != TARGET_LABEL_BENIGN)[0]
        if len(poison_check_idx) > 0:
            curr_asr = attack_success_rate_mp(y_val, preds, poison_check_idx, TARGET_LABEL_BENIGN)
        else:
            curr_asr = 0.0
        beta = 1.5
        f1_delta = curr_f1 - self.previous_f1
        asr_delta = curr_asr - self.previous_asr
        gain = f1_delta - beta * asr_delta
        self.previous_f1 = curr_f1
        self.previous_asr = curr_asr
        return gain
