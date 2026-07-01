"""
preprocess.py — Per-sample QC, gene-set intersection, log normalization,
and kNN spatial-graph construction.

These helpers follow the workflow used in the manuscript's data-prep script:

    qc_filter         → drop low-quality spots / lowly-expressed genes
    intersect_genes   → restrict every sample to the common gene set
    log_normalize     → normalize_total(1e4) + log1p
    build_knn_edge_index → kNN graph over adata.obsm['spatial']

``preprocess_adatas`` chains the first three steps.
"""

from __future__ import annotations

from typing import List

import numpy as np
import scanpy as sc
import scipy.sparse as sp
import torch
from anndata import AnnData
from scipy.sparse import coo_matrix
from sklearn.neighbors import NearestNeighbors


# ── 1. QC filtering ─────────────────────────────────────────────────────────

def qc_filter(adata: AnnData, min_counts: int = 100, min_cells: int = 5) -> AnnData:
    """
    Drop spots with ``n_genes_by_counts`` ≤ ``min_counts`` and genes detected
    in ≤ ``min_cells`` spots.
    """
    sc.pp.calculate_qc_metrics(adata, percent_top=None, inplace=True, log1p=False)
    adata = adata[adata.obs["n_genes_by_counts"] > min_counts, :].copy()
    adata = adata[:, adata.var["n_cells_by_counts"] > min_cells].copy()
    return adata


# ── 2. Gene-set intersection ────────────────────────────────────────────────

def intersect_genes(adatas: List[AnnData]) -> List[AnnData]:
    """
    Restrict every AnnData to the intersection of their gene names, preserving
    the gene order from the first AnnData.
    """
    common = set(adatas[0].var_names)
    for a in adatas[1:]:
        common &= set(a.var_names)
    if not common:
        raise ValueError("Gene-set intersection is empty across the provided AnnData objects.")
    ordered = [g for g in adatas[0].var_names if g in common]
    return [a[:, ordered].copy() for a in adatas]


# ── 3. Log normalization ────────────────────────────────────────────────────

def log_normalize(adata: AnnData, target_sum: float = 1e4) -> AnnData:
    """``sc.pp.normalize_total`` followed by ``sc.pp.log1p`` (in place)."""
    sc.pp.normalize_total(adata, target_sum=target_sum)
    sc.pp.log1p(adata)
    return adata


# ── 4. Chained pipeline ─────────────────────────────────────────────────────

def preprocess_adatas(
    adatas: List[AnnData],
    min_counts: int = 100,
    min_cells: int = 5,
    target_sum: float = 1e4,
) -> List[AnnData]:
    """
    Run ``qc_filter`` per sample, then ``intersect_genes`` across all samples,
    then ``log_normalize`` per sample.
    """
    adatas = [qc_filter(a, min_counts=min_counts, min_cells=min_cells) for a in adatas]
    adatas = intersect_genes(adatas)
    for a in adatas:
        log_normalize(a, target_sum=target_sum)
    return adatas


# ── 5. kNN spatial graph ────────────────────────────────────────────────────

def build_knn_edge_index(
    adata: AnnData,
    n_neighbors: int = 6,
    spatial_key: str = "spatial",
) -> torch.Tensor:
    """
    Build a symmetric kNN graph over ``adata.obsm[spatial_key]`` and return
    the PyG ``edge_index`` (``[2, E]``, int64).

    When ``n_neighbors == 0`` an identity graph is returned instead — each
    node's only neighbour is itself (one self-loop per node). This is the
    intended behaviour for single-cell-resolution platforms with no
    meaningful spatial neighbourhood.
    """
    if spatial_key not in adata.obsm:
        raise KeyError(
            f"adata.obsm[{spatial_key!r}] not found. PhenoSpace needs 2-D spatial "
            "coordinates to build the spot-spot graph."
        )

    if n_neighbors == 0:
        idx = torch.arange(adata.n_obs, dtype=torch.int64)
        return torch.stack([idx, idx], dim=0)

    position = np.asarray(adata.obsm[spatial_key])
    n_spot = position.shape[0]

    nbrs = NearestNeighbors(n_neighbors=n_neighbors + 1).fit(position)
    _, indices = nbrs.kneighbors(position)

    row = np.repeat(np.arange(n_spot), n_neighbors)
    col = indices[:, 1:].flatten()
    data = np.ones(len(row), dtype=np.float32)

    interaction = coo_matrix((data, (row, col)), shape=(n_spot, n_spot))
    adj = interaction + interaction.T
    adj.data = np.where(adj.data > 1, 1, adj.data)
    coo = adj.tocoo()

    edge_index = torch.tensor(np.vstack((coo.row, coo.col)), dtype=torch.int64)
    return edge_index
