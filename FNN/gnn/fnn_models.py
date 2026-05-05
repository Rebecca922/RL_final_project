"""Soft-label FNN/MLP model for L2RPN topology-action imitation learning.

This is the ablation baseline for SoftGNN: it removes the graph encoder and
maps a flat Grid2Op observation vector directly to 2030 action logits.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class SoftFNN(nn.Module):
    """Plain feed-forward network for soft-label IL.

    Args:
        config: dictionary with keys:
            input_dim: flattened observation dimension, e.g. 4295 for WCCI 2022 obs.to_vect().
            output_dim: action-space size, usually 2030.
            hidden_layers: list of hidden layer widths.
            dropout: global dropout value or per-layer via layer_dropouts.
            activation: relu / elu / gelu / tanh.
            loss: if KLDivLoss, forward returns log_softmax; otherwise raw logits.
    """

    def __init__(self, config: Optional[Dict] = None):
        super().__init__()
        if config is None:
            config = {}
        self.config = config
        self.input_dim = int(config.get("input_dim", 4295))
        self.output_dim = int(config.get("output_dim", config.get("num_output", 2030)))
        self.hidden_layers: List[int] = list(config.get("hidden_layers", [1024, 1024, 512]))
        self.dropout = float(config.get("dropout", 0.2))
        self.layer_dropouts = list(config.get("layer_dropouts", [self.dropout] * len(self.hidden_layers)))
        self.loss = config.get("loss", nn.KLDivLoss(reduction="batchmean"))

        activation_name = str(config.get("activation", "relu")).lower()
        self.activation_name = activation_name

        dims = [self.input_dim] + self.hidden_layers + [self.output_dim]
        self.layers = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(len(dims) - 1)])
        self.norms = nn.ModuleList()
        use_layer_norm = bool(config.get("layer_norm", True))
        for width in self.hidden_layers:
            self.norms.append(nn.LayerNorm(width) if use_layer_norm else nn.Identity())

    def _activation(self, x: torch.Tensor) -> torch.Tensor:
        if self.activation_name == "elu":
            return F.elu(x)
        if self.activation_name == "gelu":
            return F.gelu(x)
        if self.activation_name == "tanh":
            return torch.tanh(x)
        return F.relu(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not torch.is_floating_point(x):
            x = x.float()
        if x.dim() > 2:
            x = x.view(x.size(0), -1)

        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i == len(self.layers) - 1:
                break
            x = self.norms[i](x)
            x = self._activation(x)
            p = float(self.layer_dropouts[i]) if i < len(self.layer_dropouts) else self.dropout
            x = F.dropout(x, p=p, training=self.training)

        if isinstance(self.loss, nn.KLDivLoss):
            return F.log_softmax(x, dim=1)
        return x
