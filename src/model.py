import torch
import torch.nn as nn
from typing import List, Optional

class TrafficClassifier1DCNN(nn.Module):
    """A 1D CNN for network traffic classification in SDN intrusion detection.
    Separated into shared features and local classifier head for PFL.
    Architecture based on paper: 3 conv layers with 256, 128, 64 filters."""

    def __init__(self, input_dim: int=76, num_classes: int=10, dropout: float=0.2) -> None:
        super().__init__()
        self.features = nn.Sequential(nn.Conv1d(1, 64, kernel_size=3, padding=1), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2), nn.Conv1d(64, 32, kernel_size=3, padding=1), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2), nn.Conv1d(32, 16, kernel_size=3, padding=1), nn.BatchNorm1d(16), nn.ReLU(), nn.MaxPool1d(2))
        feature_size = input_dim // 8 * 16
        self.classifier = nn.Sequential(nn.Linear(feature_size, 32), nn.ReLU(), nn.Dropout(dropout), nn.Linear(32, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(1)
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def get_shared_params(self) -> dict:
        """Return only shared feature extractor parameters."""
        return {k: v.cpu().numpy() for (k, v) in self.features.state_dict().items()}

    def get_local_params(self) -> dict:
        """Return only local classifier head parameters."""
        return {k: v.cpu().numpy() for (k, v) in self.classifier.state_dict().items()}

    def set_shared_params(self, state_dict: dict) -> None:
        """Set only shared feature extractor parameters."""
        self.features.load_state_dict(state_dict)

    def set_local_params(self, state_dict: dict) -> None:
        """Set only local classifier head parameters."""
        self.classifier.load_state_dict(state_dict)

def build_traffic_classifier(input_dim: int=76, hidden_layers: Optional[List[int]]=None, output_dim: int=10, dropout: float=0.2) -> nn.Module:
    """Factory helper to build a traffic classification model (1D CNN).
    Default dropout=0.2 as per paper."""
    return TrafficClassifier1DCNN(input_dim=input_dim, num_classes=output_dim, dropout=dropout)
