from typing import List

import torch
from torch import nn
from .layers import LinearGCN, MLP


class OutputMLP(nn.Module):
    def __init__(
            self,
            input_dim: int,
            output_dim: int = 128,
            hidden_dim: List[int] = [512]
    ):
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = output_dim
        self.encoder = MLP(input_dim=input_dim, output_dim=output_dim,
                           hidden_dim=hidden_dim)

    def forward(self, x) -> torch.Tensor:
        return self.encoder(x)


class SpotEncoder(nn.Module):
    def __init__(self, n_genes: int, hidden_dims: List[int], latent_dim: int = 128):
        super().__init__()
        self.n_genes = n_genes
        self.latent_dim = latent_dim
        self.encoder = LinearGCN(input_dim=n_genes, output_dim=latent_dim, hidden_dims=hidden_dims)

    def forward(self, x: torch.Tensor, edge_index) -> torch.Tensor:
        return self.encoder(x, edge_index)



        
