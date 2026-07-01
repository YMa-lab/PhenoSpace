"""
layers.py — MLP and GCN primitives used by PhenoSpace.
    MLP        — feed-forward network.
    LinearGCN  — stack of plain GCNConv layers (no activation between layers).
"""

from typing import List

import torch
from torch import nn
from torch_geometric.nn import GCNConv


class MLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int = 128,
        hidden_dim: List[int] = [512],
        
    ):
        super().__init__()

        self.network = nn.ModuleList()
        for i, dim in enumerate(hidden_dim):
            in_dim = input_dim if i == 0 else hidden_dim[i - 1]
            self.network.append(nn.Sequential(
                nn.Linear(in_dim, dim),
                nn.PReLU(),
            ))

        out_in_dim = hidden_dim[-1] if hidden_dim else input_dim
        self.network.append(nn.Linear(out_in_dim, output_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.network:
            x = layer(x)
        return x


class LinearGCN(nn.Module):
    """Stack of GCNConv layers with no activations between them."""

    def __init__(self, input_dim: int, output_dim: int, hidden_dims: List[int]):
        super().__init__()
        dims = [input_dim] + list(hidden_dims) + [output_dim]
        self.network = nn.ModuleList(
            GCNConv(dims[i], dims[i + 1]) for i in range(len(dims) - 1)
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        for layer in self.network:
            x = layer(x, edge_index)
        return x

