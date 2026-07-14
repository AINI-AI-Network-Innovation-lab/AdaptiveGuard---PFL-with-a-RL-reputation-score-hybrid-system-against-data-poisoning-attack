import math
import numpy as np
from typing import Dict, List, Tuple, Union, Optional

class RLReputationAggregator:

    def __init__(self, c=0.1, alpha=0.7, penalty=-0.5, asr_weight: float=0.3, warmup_rounds: int=15, hard_filter_threshold: float=0.3, asr_decay_threshold: float=0.5, asr_decay_penalty: float=0.3):
        """Initialize aggregator with configurable ASR weight and hard filter.
        
        Args:
            c: UCB exploration constant
            alpha: Weight for cosine similarity in reward (1-alpha for gain)
            penalty: Penalty for Byzantine attacks
            asr_weight: Weight for ASR in reward calculation (0-1)
            warmup_rounds: Number of rounds before hard filter activation
            hard_filter_threshold: Threshold for hard filtering clients
            asr_decay_threshold: ASR threshold for triggering decay
            asr_decay_penalty: Penalty amount for ASR-triggered decay
        """
        (self.c, self.alpha, self.penalty) = (c, alpha, penalty)
        self.asr_weight = asr_weight
        self.warmup_rounds = warmup_rounds
        self.hard_filter_threshold = hard_filter_threshold
        self.asr_decay_threshold = asr_decay_threshold
        self.asr_decay_penalty = asr_decay_penalty
        self.total_rounds = 0
        self.clients = {}
        self.previous_global_weights = None
        self.last_detection_scores = {}
        self.last_combined_scores = {}
        self.reputation_momentum = 0.1
        self.reputation_threshold = 0.3
        self.min_reputation = 0.0
        self.similarity_weight = 0.6
        self.f1_weight = 0.4
        self.high_asr_consecutive_rounds = {}

    def _ensure_client(self, cid):
        if cid not in self.clients:
            self.clients[cid] = {'total_reward': 0.0, 'selection_count': 0, 'reputation': 0.5, 'latest_asr': [], 'high_asr_count': 0}

    def _serialize(self, w):
        return np.concatenate([v.flatten() for v in w])

    def _clip_update(self, client_weights, base_weights=None, max_l2_norm=10.0):
        """Clip the update delta, not the absolute client weights."""
        if base_weights is None:
            return client_weights
        delta = [np.asarray(client_weights[i], dtype=np.float32) - np.asarray(base_weights[i], dtype=np.float32) for i in range(len(base_weights))]
        flat_delta = self._serialize(delta)
        l2_norm = np.linalg.norm(flat_delta)
        if l2_norm > max_l2_norm:
            scaling_factor = max_l2_norm / (l2_norm + 1e-12)
            delta = [layer * scaling_factor for layer in delta]
            return [np.asarray(base_weights[i], dtype=np.float32) + delta[i] for i in range(len(base_weights))]
        return client_weights

    def _compute_cosine_similarity(self, w1, w2):
        """Compute cosine similarity between two weight vectors."""
        flat1 = self._serialize(w1)
        flat2 = self._serialize(w2)
        norm1 = np.linalg.norm(flat1) + 1e-09
        norm2 = np.linalg.norm(flat2) + 1e-09
        return np.dot(flat1, flat2) / (norm1 * norm2)

    def _two_step_poison_detection(self, updates, base_weights):
        """Two-step poison detection using client update directions.

        The previous implementation compared absolute weights against the
        previous global model. That makes benign clients look inconsistent
        because cosine similarity on near-identical absolute tensors is not a
        stable proxy for update direction. Here we operate directly on deltas:

        1. Compare each client update to the mean update.
        2. Build a centroid from the most consistent half of clients.
        3. Re-score each client against that centroid.
        """
        if not updates or base_weights is None:
            return ({cid: 1.0 for (cid, _) in updates}, [cid for (cid, _) in updates])
        deltas = []
        for (cid, client_weights) in updates:
            delta = [np.asarray(client_weights[i], dtype=np.float32) - np.asarray(base_weights[i], dtype=np.float32) for i in range(len(base_weights))]
            deltas.append((cid, delta))
        flat_deltas = [self._serialize(delta) for (_, delta) in deltas]
        mean_flat = np.mean(np.stack(flat_deltas, axis=0), axis=0)
        if np.linalg.norm(mean_flat) < 1e-09:
            return ({cid: 1.0 for (cid, _) in updates}, [cid for (cid, _) in updates])
        mean_update = []
        for layer_idx in range(len(base_weights)):
            layer_sum = np.zeros_like(base_weights[layer_idx], dtype=np.float32)
            for (_, delta) in deltas:
                layer_sum += delta[layer_idx]
            mean_update.append(layer_sum / len(deltas))
        first_similarities = {}
        delta_norms = {}
        for (cid, delta) in deltas:
            delta_norms[cid] = float(np.linalg.norm(self._serialize(delta)))
            first_similarities[cid] = float(self._compute_cosine_similarity(delta, mean_update))
        sim_values = list(first_similarities.values())
        median_similarity = float(np.median(sim_values))
        normal_clients = [cid for (cid, sim) in first_similarities.items() if sim >= median_similarity - 1e-06]
        if len(normal_clients) < max(2, len(deltas) // 2):
            ranked = sorted(first_similarities.items(), key=lambda x: x[1], reverse=True)
            normal_clients = [cid for (cid, _) in ranked[:max(2, len(deltas) // 2)]]
        centroid = []
        for layer_idx in range(len(base_weights)):
            layer_sum = np.zeros_like(base_weights[layer_idx], dtype=np.float32)
            count = 0
            for (cid, delta) in deltas:
                if cid in normal_clients:
                    layer_sum += delta[layer_idx]
                    count += 1
            centroid.append(layer_sum / max(count, 1))
        second_similarities = {}
        for (cid, delta) in deltas:
            second_similarities[cid] = float(self._compute_cosine_similarity(delta, centroid))
        median_norm = float(np.median(list(delta_norms.values()))) if delta_norms else 0.0
        combined_scores = {}
        for cid in first_similarities:
            sim1 = float(np.clip(first_similarities[cid], -1.0, 1.0))
            sim2 = float(np.clip(second_similarities[cid], -1.0, 1.0))
            normalized_similarity = ((sim1 + 1.0) / 2.0 + (sim2 + 1.0) / 2.0) / 2.0
            norm = delta_norms.get(cid, 0.0)
            if median_norm > 1e-09:
                norm_deviation = abs(norm - median_norm) / (median_norm + 1e-09)
                norm_score = float(np.exp(-norm_deviation))
            else:
                norm_score = 1.0
            reputation = float(self.clients.get(cid, {}).get('reputation', 0.5))
            combined_scores[cid] = float(np.clip(0.7 * normalized_similarity + 0.2 * norm_score + 0.1 * reputation, 0.0, 1.0))
        return (combined_scores, normal_clients)

    def select_clients(self, num):
        self.total_rounds += 1
        scores = {}
        for (cid, data) in self.clients.items():
            count = data['selection_count']
            if count == 0:
                scores[cid] = 1000000000.0
            else:
                q = data['reputation']
                exploration = self.c * math.sqrt(2.0 * math.log(self.total_rounds) / count)
                scores[cid] = q + exploration
        return [k for (k, v) in sorted(scores.items(), key=lambda x: x[1], reverse=True)[:num]]

    def aggregate(self, updates, base_weights=None):
        """Enhanced aggregation with proper attack detection and reputation updates."""
        if not updates:
            return None
        clipped_updates = []
        for (cid, client_weights) in updates:
            clipped_weights = self._clip_update(client_weights, base_weights=base_weights, max_l2_norm=10.0)
            clipped_updates.append((cid, clipped_weights))
        updates = clipped_updates
        (detection_scores, normal_clients) = self._two_step_poison_detection(updates, base_weights)
        valid_updates = []
        q_vals = []
        self.last_detection_scores = detection_scores.copy()
        self.last_combined_scores = {}
        self._apply_asr_triggered_decay(updates)
        detected_attackers = []
        filtered_clients = []
        for (cid, client_weights) in updates:
            d = self.clients[cid]
            reputation_score = float(d.get('reputation', 0.5))
            detection_score = detection_scores.get(cid, 1.0)
            is_warmup_phase = self.total_rounds <= self.warmup_rounds
            if is_warmup_phase:
                combined_score = 0.8 * reputation_score + 0.2 * detection_score
            else:
                combined_score = 0.5 * reputation_score + 0.5 * detection_score
            if base_weights is not None:
                cosine_sim = self._compute_cosine_similarity(client_weights, base_weights)
                if cosine_sim < 0:
                    combined_score *= 1.0 + cosine_sim
                else:
                    combined_score *= 1.0 + 0.3 * cosine_sim
            combined_score = float(np.clip(combined_score, 0.0, 1.0))
            self.last_combined_scores[cid] = combined_score
            is_warmup_phase = self.total_rounds <= self.warmup_rounds
            passes_reputation_filter = reputation_score >= self.reputation_threshold
            passes_hard_filter = combined_score >= self.hard_filter_threshold
            is_attacker = detection_score < 0.05 and reputation_score < self.reputation_threshold
            if is_attacker and (not is_warmup_phase):
                detected_attackers.append(cid)
            should_include = is_warmup_phase and passes_reputation_filter
            should_include = should_include or (not is_warmup_phase and passes_hard_filter)
            if should_include:
                valid_updates.append((cid, client_weights))
                q_vals.append(combined_score)
            else:
                filtered_clients.append(cid)
        minimum_honest_quorum = max(1, len(updates) - int(math.ceil(len(updates) * 0.3)))
        if len(valid_updates) < minimum_honest_quorum:
            valid_updates = list(updates)
            q_vals = [max(0.1, float(self.clients[cid].get('reputation', 0.5))) for (cid, _) in valid_updates]
            detected_attackers = []
        elif not valid_updates:
            valid_updates = list(updates)
            q_vals = [max(0.1, float(self.clients[cid].get('reputation', 0.5))) for (cid, _) in valid_updates]
        t_q = sum(q_vals)
        res = None
        for (i, (cid, up)) in enumerate(valid_updates):
            weight = np.float32(q_vals[i] / t_q if t_q > 0 else 1.0 / len(valid_updates))
            scaled = [np.asarray(v, dtype=np.float32) * weight for v in up]
            if res is None:
                res = scaled
            else:
                res = [a + b for (a, b) in zip(res, scaled)]
        res = [np.asarray(w, dtype=np.float32) for w in res]
        return (res, detected_attackers)

    def update_reputation(self, cid, cosine_similarity: float, local_f1: float, client_asr: float=0.0):
        """Update reputation with EMA using cosine similarity and local F1."""
        self._ensure_client(cid)
        q_before = float(self.clients[cid].get('reputation', 0.5))
        cos_sim = float(np.clip(cosine_similarity, -1.0, 1.0))
        cos_component = (cos_sim + 1.0) / 2.0
        f1_component = float(np.clip(local_f1, 0.0, 1.0))
        asr_penalty = float(self.asr_weight * np.clip(client_asr, 0.0, 1.0))
        current_reward = self.similarity_weight * cos_component + self.f1_weight * f1_component - asr_penalty
        current_reward = float(np.clip(current_reward, 0.0, 1.0))
        is_byzantine = cos_sim < -0.1
        if is_byzantine:
            current_reward = float(np.clip(current_reward + self.penalty, 0.0, 1.0))
        self.clients[cid]['total_reward'] += current_reward
        self.clients[cid]['selection_count'] += 1
        updated_reputation = (1.0 - self.reputation_momentum) * q_before + self.reputation_momentum * current_reward
        updated_reputation = float(np.clip(updated_reputation, self.min_reputation, 1.0))
        self.clients[cid]['reputation'] = updated_reputation
        q_after = updated_reputation
        if 'latest_asr' not in self.clients[cid]:
            self.clients[cid]['latest_asr'] = []
        self.clients[cid]['latest_asr'].append(client_asr)
        if len(self.clients[cid]['latest_asr']) > 5:
            self.clients[cid]['latest_asr'] = self.clients[cid]['latest_asr'][-5:]
        return {'q_before': float(q_before), 'q_after': float(q_after), 'reward': float(current_reward), 'cos_sim': float(cos_sim), 'gain': float(local_f1), 'clamped_gain': float(local_f1), 'client_asr': float(client_asr), 'asr_penalty': float(asr_penalty), 'cos_component': float(cos_component), 'gain_component': float(f1_component), 'is_byzantine': bool(is_byzantine)}

    def get_client_asr(self, cid) -> float:
        """Get smoothed ASR for a client."""
        if cid not in self.clients or 'latest_asr' not in self.clients[cid]:
            return 0.0
        asr_list = self.clients[cid]['latest_asr']
        return np.mean(asr_list) if asr_list else 0.0

    def _apply_asr_triggered_decay(self, updates):
        """Apply reputation decay based on consecutive high ASR values."""
        for (cid, _) in updates:
            if cid not in self.clients:
                continue
            client_data = self.clients[cid]
            latest_asr = self.get_client_asr(cid)
            if latest_asr > self.asr_decay_threshold:
                client_data['high_asr_count'] += 1
            else:
                client_data['high_asr_count'] = 0
            if client_data['high_asr_count'] >= 2:
                current_reputation = float(client_data.get('reputation', 0.5))
                decayed_reputation = current_reputation * (1.0 - self.asr_decay_penalty)
                decayed_reputation = float(np.clip(decayed_reputation, self.min_reputation, 1.0))
                client_data['reputation'] = decayed_reputation
                client_data['high_asr_count'] = 0
