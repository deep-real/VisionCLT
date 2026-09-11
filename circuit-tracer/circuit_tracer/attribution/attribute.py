"""
Build an **attribution graph** that captures the *direct*, *linear* effects
between features and next-token logits for a *prompt-specific*
**local replacement model**.

High-level algorithm (matches the 2025 ``Attribution Graphs`` paper):
https://transformer-circuits.pub/2025/attribution-graphs/methods.html

1. **Local replacement model** - we configure gradients to flow only through
   linear components of the network, effectively bypassing attention mechanisms,
   MLP non-linearities, and layer normalization scales.
2. **Forward pass** - record residual-stream activations and mark every active
   feature.
3. **Backward passes** - for each source node (feature or logit), inject a
   *custom* gradient that selects its encoder/decoder direction.  Because the
   model is linear in the residual stream under our freezes, this contraction
   equals the *direct effect* A_{s->t}.
4. **Assemble graph** - store edge weights in a dense matrix and package a
   ``Graph`` object.  Downstream utilities can *prune* the graph to the subset
   needed for interpretation.
"""

import logging
import time
from typing import Literal
import gc

import torch
import pandas as pd
from tqdm import tqdm

from circuit_tracer.graph import Graph, compute_node_influence, compute_edge_influence, normalize_matrix
from circuit_tracer.replacement_model import ReplacementModel
from circuit_tracer.utils import get_default_device
from circuit_tracer.utils.disk_offload import offload_modules

def aggregate_token_pos(edge_matrix, node_influence, indices):
    df = pd.DataFrame({
        "layer": indices[:, 0].numpy(),
        "feat_idx": indices[:, 2].numpy(),
    })
    df_unique = df.drop_duplicates().sort_values(by=['layer', 'feat_idx']).reset_index(drop=True)
    new_node_labels = list(df_unique.itertuples(index=False, name=None))
    feature_to_new_idx = {label: i for i, label in enumerate(new_node_labels)}
    old_to_new_map = torch.tensor([
        feature_to_new_idx[row] for row in df.itertuples(index=False, name=None)
    ], dtype=torch.long)
    num_original_nodes = indices.shape[0]
    num_new_nodes = len(new_node_labels)
    T = torch.zeros(
        (num_original_nodes, num_new_nodes),
        dtype=edge_matrix.dtype
    )
    T[torch.arange(num_original_nodes), old_to_new_map] = 1
    contracted_matrix = T.T @ edge_matrix @ T
    if node_influence is not None:
        contracted_node_influence = node_influence @ T
        return contracted_matrix, contracted_node_influence, torch.tensor(new_node_labels)
    return contracted_matrix, torch.tensor(new_node_labels)

def compute_partial_influences(edge_matrix, logit_p, row_to_node_index, max_iter=128, device=None):
    """Compute partial influences using power iteration method."""
    device = device or get_default_device()

    normalized_matrix = torch.empty_like(edge_matrix, device=device).copy_(edge_matrix)
    normalized_matrix = normalized_matrix.abs_()
    normalized_matrix /= normalized_matrix.sum(dim=1, keepdim=True).clamp(min=1e-8)

    influences = torch.zeros(edge_matrix.shape[1], device=normalized_matrix.device)
    prod = torch.zeros(edge_matrix.shape[1], device=normalized_matrix.device)
    prod[-len(logit_p) :] = logit_p

    for _ in range(max_iter):
        prod = prod[row_to_node_index] @ normalized_matrix
        if not prod.any():
            break
        influences += prod
    else:
        raise RuntimeError("Failed to converge")

    return influences


def attribute(
    model,
    inputs,
    unembed_proj,
    batch_size=512,
    verbose=True,
):
    ctx = model.setup_attribution(inputs, unembed_proj)
    activation_matrix = ctx.activation_matrix

    with ctx.install_hooks(model):
        image_embeddings = model.forward(inputs.expand(batch_size, -1, -1, -1))
        ctx._resid_activations[-1] = image_embeddings / image_embeddings.norm(dim=-1, keepdim=True)

    feat_layers, feat_pos, _ = activation_matrix.indices()
    n_layers, n_pos, _ = activation_matrix.shape
    total_active_feats = activation_matrix._nnz()

    n_logits = len(unembed_proj)
    total_nodes = len(feat_layers) + n_logits
    
    edge_matrix = torch.zeros(total_nodes, total_nodes)

    influences = ctx.compute_batch(
        layers=torch.full((n_logits,), n_layers),
        positions=torch.full((n_logits,), -1),
        inject_values=unembed_proj,
    ).cpu()

    pbar = tqdm(total=total_nodes, desc="Feature influence computation", disable=not verbose)

    for idx_batch in range(0, total_active_feats, batch_size):
        rows = ctx.compute_batch(
            layers=feat_layers[idx_batch: idx_batch + batch_size],
            positions=feat_pos[idx_batch: idx_batch + batch_size],
            inject_values=ctx.encoder_vecs[idx_batch: idx_batch + batch_size],
            retain_graph=True if (idx_batch + batch_size) < total_active_feats else False,
        )

        edge_matrix[idx_batch: min(idx_batch + batch_size, total_active_feats), :total_active_feats] = rows.cpu()
        pbar.update(batch_size)

    pbar.close()

    edge_matrix[-n_logits:, :total_active_feats] = influences

    return edge_matrix, activation_matrix.indices().T.cpu()