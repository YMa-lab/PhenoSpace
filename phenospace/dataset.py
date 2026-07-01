"""
dataset.py — Convert preprocessed AnnData + edge_index into PyG Data,
and wrap a list of graphs in a Lightning DataModule.
"""

import gc
import random
from dataclasses import dataclass
from typing import Optional

import lightning as L
import numpy as np
import torch
from anndata import AnnData
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader


@dataclass
class PatientSample:
    x: torch.Tensor
    pad: torch.Tensor
    label: torch.Tensor

    def collate(batch):
        max_num_cells = max(b.x.shape[0] for b in batch)
        x_padded = torch.stack([
            torch.cat([b.x, torch.zeros(max_num_cells - b.x.shape[0], b.x.shape[1]).to(b.x.device)])
            for b in batch
        ])
        pad_mask = torch.stack([
            torch.cat([b.pad, torch.zeros(max_num_cells - b.pad.shape[0], dtype=torch.bool).to(b.pad.device)])
            for b in batch
        ])
        label = torch.stack([b.label for b in batch])
        return PatientSample(x=x_padded, pad=pad_mask, label=label)


def convert_adata_to_graph(
    adata: AnnData,
    class_dict: dict,
    label_state: str,
    edge_index: torch.Tensor,
    file_name: Optional[str] = None,
) -> Data:
    """
    Convert a preprocessed AnnData object into a PyG ``Data`` graph.

    Args:
        adata:       AnnData whose ``.X`` is the preprocessed spot × gene
                     expression matrix and whose ``.uns[label_state]`` holds
                     the sample-level label.
        class_dict:  Mapping ``{label_str: int}``.
        label_state: Key in ``adata.uns`` carrying the label string.
        edge_index:  Precomputed PyG edge_index (``[2, E]``, int64) for the
                     spot-spot graph of this sample.
        file_name:   Override; falls back to ``adata.uns['file_name']``.

    Returns:
        ``torch_geometric.data.Data`` with ``x``, ``edge_index``, ``y``,
        ``file_name``, and ``spot_label``.
    """
    if file_name is None:
        file_name = adata.uns.get('file_name', f'sample_{abs(hash(id(adata))) % 10**8}.h5ad')

    X = adata.X.todense() if hasattr(adata.X, 'todense') else adata.X
    sample_x = torch.tensor(np.asarray(X)).float()

    label = torch.tensor(class_dict[adata.uns[label_state]])
    spot_label = label.repeat(1, adata.n_obs).squeeze(0)

    gc.collect()

    return Data(
        x=sample_x,
        edge_index=edge_index,
        y=label,
        file_name=file_name,
        spot_label=spot_label,
    )


class GraphDataModule(L.LightningDataModule):
    def __init__(self, train_graphs, val_graphs=None, test_graphs=None, batch_size=8, num_workers=1):
        super().__init__()
        self.train_graphs = train_graphs
        self.val_graphs = val_graphs or []
        self.test_graphs = test_graphs or []
        self.batch_size = batch_size
        self.num_workers = num_workers

    def train_dataloader(self):
        return DataLoader(self.train_graphs, batch_size=self.batch_size,
                          shuffle=False, num_workers=self.num_workers)

    def val_dataloader(self):
        return DataLoader(self.val_graphs, batch_size=self.batch_size,
                          shuffle=False, num_workers=self.num_workers)

    def test_dataloader(self):
        return DataLoader(self.test_graphs, batch_size=self.batch_size,
                          shuffle=False, num_workers=self.num_workers)
