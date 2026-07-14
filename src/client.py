import logging
import os
from typing import Callable, Dict, Optional, Sequence, Tuple, List
import flwr as fl
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from src.utils import f1_score
logger = logging.getLogger(__name__)

class SDNFlowerClient(fl.client.NumPyClient):

    def __init__(self, model: nn.Module, x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray, y_test: np.ndarray, domain_index: int, poisoning_mode: bool=False, poison_type: str='label_flip', poison_ratio: float=0.8, noise_std: float=0.05, attack_start_round: int=1, benign_label: int=0, client_id: Optional[str]=None, load_local_state_fn: Optional[Callable[[str], Optional[Dict[str, torch.Tensor]]]]=None, save_local_state_fn: Optional[Callable[[str, Dict[str, torch.Tensor]], None]]=None, log_dir: Optional[str]=None) -> None:
        self.model = model
        self.x_train = x_train.astype(np.float32)
        self.y_train = y_train.astype(np.int64)
        self.x_test = x_test.astype(np.float32)
        self.y_test = y_test.astype(np.int64)
        self.domain_index = domain_index
        self.poisoning_mode = poisoning_mode
        self.poison_type = poison_type
        self.poison_ratio = poison_ratio
        self.noise_std = noise_std
        self.attack_start_round = attack_start_round
        self.benign_label = int(benign_label)
        self.client_id = str(client_id) if client_id is not None else str(domain_index)
        self.cid = self.client_id
        self.load_local_state_fn = load_local_state_fn
        self.save_local_state_fn = save_local_state_fn
        self.log_dir = log_dir
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        self._restore_local_head()

    def get_parameters(self, config: Dict[str, str]) -> List[np.ndarray]:
        self._restore_local_head()
        return [val.detach().cpu().numpy() for val in self.model.features.parameters()]

    def set_parameters(self, parameters: List[np.ndarray]) -> None:
        self._restore_local_head()
        params = list(self.model.features.parameters())
        for (param, new_val) in zip(params, parameters):
            param.data = torch.tensor(new_val, dtype=param.data.dtype, device=self.device)

    def fit(self, parameters: List[np.ndarray], config: Dict[str, str]) -> Tuple[List[np.ndarray], int, Dict]:
        self._restore_local_head()
        self.set_parameters(parameters)
        num_samples = len(self.x_train)
        if num_samples == 0:
            return (self.get_parameters(config), 0, {'accuracy': 0.0, 'f1': 0.0})
        current_round = int(config.get('server_round', 1))
        is_attacking_now = self.poisoning_mode and current_round >= self.attack_start_round
        dataset = self._build_dataset(poison_labels=is_attacking_now and self.poison_type == 'label_flip')
        dataloader = DataLoader(dataset, batch_size=64, shuffle=True, drop_last=True)
        num_classes = self.model.classifier[-1].out_features
        unique_labels = np.unique(self.y_train)
        label_counts = np.bincount(self.y_train, minlength=num_classes)
        label_freq = label_counts / (label_counts.sum() + 1e-12)
        tau = 1.0
        logit_adj = torch.tensor([tau * np.log(freq + 1e-12) for freq in label_freq], dtype=torch.float32)
        criterion = nn.CrossEntropyLoss()
        lr = 0.005
        optimizer_features = optim.Adam(self.model.parameters(), lr=lr)
        self.model.train()
        for epoch in range(4):
            for (features, labels) in dataloader:
                (features, labels) = (features.float().to(self.device), labels.to(self.device))
                optimizer_features.zero_grad()
                outputs = self.model(features)
                logits_adjusted = outputs + logit_adj.to(outputs.device)
                loss = criterion(logits_adjusted, labels)
                if torch.isnan(loss) or torch.isinf(loss):
                    continue
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer_features.step()
        for param in self.model.features.parameters():
            param.requires_grad = False
        optimizer_classifier = optim.Adam(self.model.classifier.parameters(), lr=lr)
        for epoch in range(4):
            for (features, labels) in dataloader:
                (features, labels) = (features.float().to(self.device), labels.to(self.device))
                optimizer_classifier.zero_grad()
                outputs = self.model(features)
                loss = criterion(outputs, labels)
                if torch.isnan(loss) or torch.isinf(loss):
                    continue
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.classifier.parameters(), max_norm=1.0)
                optimizer_classifier.step()
        for param in self.model.features.parameters():
            param.requires_grad = True
        weights = self.get_parameters(config)
        if is_attacking_now:
            if self.poison_type == 'weight_noise':
                weights = self._poison_weights(weights)
            elif self.poison_type == 'model_scaling':
                weights = [w * -1.0 for w in weights]
        (acc, f1, asr) = self._compute_internal_stats()
        metrics = {'client_id': self.client_id, 'local_accuracy': float(acc), 'local_f1': float(f1), 'local_asr': float(asr), 'accuracy': float(acc), 'f1': float(f1), 'asr': float(asr), 'num_samples': num_samples, 'is_attacker': 1 if is_attacking_now else 0}
        self._persist_local_head()
        return (weights, num_samples, metrics)

    def evaluate(self, parameters: List[np.ndarray], config: Dict[str, str]):
        self._restore_local_head()
        self.set_parameters(parameters)
        if len(self.x_train) == 0:
            return (0.0, 0, {'accuracy': 0.0, 'f1': 0.0})
        self._personalize_classifier_head(epochs=1, lr=0.001)
        self._persist_local_head()
        self.model.eval()
        eval_x = self.x_test if len(self.x_test) > 0 else self.x_train
        eval_y = self.y_test if len(self.y_test) > 0 else self.y_train
        x_tensor = torch.from_numpy(eval_x).float().to(self.device)
        y_tensor = torch.from_numpy(eval_y).to(self.device)
        with torch.no_grad():
            outputs = self.model(x_tensor)
            loss = nn.CrossEntropyLoss()(outputs, y_tensor)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
        f1 = float(f1_score(eval_y, preds, average='macro'))
        acc = float(np.mean(preds == eval_y))
        return (float(loss.item()), len(eval_x), {'accuracy': acc, 'f1': f1})

    def _compute_internal_stats(self) -> Tuple[float, float, float]:
        if len(self.x_test) == 0:
            return (0.0, 0.0, 0.0)
        self.model.eval()
        x_t = torch.from_numpy(self.x_test).float().to(self.device)
        with torch.no_grad():
            out = self.model(x_t)
            preds = torch.argmax(out, dim=1).cpu().numpy()
        acc = np.mean(preds == self.y_test)
        f1 = f1_score(self.y_test, preds, average='macro')
        TARGET_LABEL_BENIGN = self.benign_label
        attack_indices = np.where(self.y_test != TARGET_LABEL_BENIGN)[0]
        benign_indices = np.where(self.y_test == TARGET_LABEL_BENIGN)[0]
        if len(attack_indices) > 0 and len(benign_indices) > 0:
            attack_preds = preds[attack_indices]
            benign_preds = preds[benign_indices]
            fp = np.sum(benign_preds != TARGET_LABEL_BENIGN)
            fn = np.sum(attack_preds == TARGET_LABEL_BENIGN)
            total_samples = len(self.y_test)
            asr_mp = (fp + fn) / total_samples
            if self.poison_type == 'label_flip':
                successful_flips = fn
                asr_lf = successful_flips / len(attack_indices)
                asr = max(asr_mp, asr_lf)
            else:
                asr = asr_mp
        else:
            asr = 0.0
        return (acc, f1, asr)

    def _build_dataset(self, poison_labels: bool=False) -> TensorDataset:
        x = self.x_train.copy()
        y = self.y_train.copy()
        if poison_labels:
            y = self._flip_labels(y)
        return TensorDataset(torch.from_numpy(x), torch.from_numpy(y))

    def _flip_labels(self, labels: np.ndarray) -> np.ndarray:
        """Targeted label flipping: only flip attack labels into the benign class."""
        flipped = labels.copy()
        target_label = self.benign_label
        attack_indices = np.where(flipped != target_label)[0]
        if len(attack_indices) == 0:
            return flipped
        num_flip = int(self.poison_ratio * len(attack_indices))
        if num_flip <= 0:
            return flipped
        indices = np.random.choice(attack_indices, size=num_flip, replace=False)
        flipped[indices] = target_label
        return flipped

    def _poison_weights(self, weights: List[np.ndarray]) -> List[np.ndarray]:
        return [w + np.random.normal(scale=self.noise_std, size=w.shape).astype(w.dtype) for w in weights]

    def _personalize_classifier_head(self, epochs: int=1, lr: float=0.001) -> None:
        if len(self.x_train) == 0:
            return
        for param in self.model.features.parameters():
            param.requires_grad = False
        optimizer = optim.Adam(self.model.classifier.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()
        dataset = TensorDataset(torch.from_numpy(self.x_train.astype(np.float32)), torch.from_numpy(self.y_train.astype(np.int64)))
        dataloader = DataLoader(dataset, batch_size=64, shuffle=True, drop_last=False)
        self.model.train()
        for _ in range(max(1, epochs)):
            for (features, labels) in dataloader:
                features = features.float().to(self.device)
                labels = labels.to(self.device)
                optimizer.zero_grad()
                outputs = self.model(features)
                loss = criterion(outputs, labels)
                if torch.isnan(loss) or torch.isinf(loss):
                    continue
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.classifier.parameters(), max_norm=1.0)
                optimizer.step()
        for param in self.model.features.parameters():
            param.requires_grad = True

    def _restore_local_head(self) -> None:
        """Restore personalized classifier state for this client if available."""
        saved_state = None
        if self.load_local_state_fn is not None:
            saved_state = self.load_local_state_fn(self.client_id)
        if not saved_state:
            saved_state = self._load_local_head_from_disk()
        if not saved_state:
            return
        restored_state = {k: v.detach().to(device=self.device, dtype=self.model.classifier.state_dict()[k].dtype) for (k, v) in saved_state.items()}
        self.model.classifier.load_state_dict(restored_state, strict=True)

    def _persist_local_head(self) -> None:
        """Persist personalized classifier state after local training."""
        state = {k: v.detach().cpu().clone() for (k, v) in self.model.classifier.state_dict().items()}
        if self.save_local_state_fn is not None:
            self.save_local_state_fn(self.client_id, state)
        self._save_local_head_to_disk(state)

    def _local_head_path(self) -> Optional[str]:
        if not self.log_dir:
            return None
        head_dir = os.path.join(self.log_dir, 'local_heads')
        os.makedirs(head_dir, exist_ok=True)
        return os.path.join(head_dir, f'client_{self.client_id}.pt')

    def _save_local_head_to_disk(self, state: Dict[str, torch.Tensor]) -> None:
        path = self._local_head_path()
        if not path:
            return
        torch.save(state, path)

    def _load_local_head_from_disk(self) -> Optional[Dict[str, torch.Tensor]]:
        path = self._local_head_path()
        if not path or not os.path.exists(path):
            return None
        state = torch.load(path, map_location='cpu')
        if not isinstance(state, dict):
            return None
        return {k: v.detach().cpu().clone() if isinstance(v, torch.Tensor) else torch.tensor(v) for (k, v) in state.items()}
