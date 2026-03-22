"""
model.py - 2-hidden-layer ReLU MLP for sparse parity learning.

Deliberately simple: 2 hidden layers, ReLU activations, Xavier init.
The model is intentionally overparameterized relative to the training set
(~76k params vs 1000 training samples) to create the memorization vs
generalization tension that drives grokking.

Architecture choice:
  - MLP not transformer: sparse parity has no sequential structure to exploit
  - 2 hidden layers: enough depth to represent the XOR boolean function
  - Width 256: wide enough to overfit 1000 samples, but still tiny (fast training)
  - No BatchNorm: keeps the model simple and reinit-compatible

Input:  binary vector of length n (float32, values 0.0 or 1.0)
Output: 2 logits (binary classification, use CrossEntropyLoss)
"""

import torch
import torch.nn as nn


class ParityMLP(nn.Module):
    """2-hidden-layer ReLU MLP for sparse parity."""

    def __init__(self, input_dim=40, hidden_dim=256, num_classes=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim,  hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes),
        )
        # Xavier uniform initialization
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x)

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
