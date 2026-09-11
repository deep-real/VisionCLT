from collections import defaultdict

import numpy as np
import plotly.graph_objects as go
import torch


def graphlayout(
    anchor_x: np.ndarray,
    anchor_y: np.ndarray,
    edges: list[tuple[int, int]],
    repulsion: float = 0.018,
    attraction: float = 0.008,
    anchor_strength_x: float = 0.15,
    anchor_strength_y: float = 0.04,
    damping: float = 0.82,
    step: float = 0.12,
    iterations: int = 350,
) -> np.ndarray:
    num_nodes = anchor_x.size
    if num_nodes <= 1:
        return np.column_stack((anchor_x.astype(float), anchor_y.astype(float)))

    rng = np.random.default_rng(0)
    pos = np.column_stack((anchor_x, anchor_y)).astype(float)
    pos += rng.normal(scale=0.05, size=pos.shape)
    vel = np.zeros_like(pos)

    edge_pairs = [(int(i), int(j)) for i, j in edges if i != j]
    edge_pairs = list({tuple(sorted(pair)) for pair in edge_pairs})

    for _ in range(max(1, iterations)):
        disp = np.zeros_like(pos)

        delta = pos[:, None, :] - pos[None, :, :]
        dist_sq = np.sum(delta**2, axis=2) + 1e-9
        np.fill_diagonal(dist_sq, np.inf)

        rep_force = repulsion / dist_sq
        disp += np.sum(delta * rep_force[..., None], axis=1)

        for i, j in edge_pairs:
            diff = pos[i] - pos[j]
            dist = np.linalg.norm(diff)
            if dist < 1e-6:
                diff = rng.normal(scale=1e-3, size=2)
                dist = np.linalg.norm(diff)
            direction = diff / dist
            target = 0.55 + 0.15 * np.log1p(abs(anchor_x[i] - anchor_x[j]))
            force = attraction * (dist - target)
            disp[i] -= force * direction
            disp[j] += force * direction

        disp[:, 0] += anchor_strength_x * (anchor_x - pos[:, 0])
        disp[:, 1] += anchor_strength_y * (anchor_y - pos[:, 1])

        vel = (vel + step * disp) * damping
        pos += vel

    pos[:, 0] = np.clip(pos[:, 0], anchor_x - 0.6, anchor_x + 0.6)

    for layer in np.unique(anchor_x):
        mask = anchor_x == layer
        if not np.any(mask):
            continue
        layer_pos = pos[mask, 1]
        order = np.argsort(anchor_y[mask])
        target_positions = np.linspace(
            layer_pos.min(),
            layer_pos.max() if layer_pos.ptp() > 0 else layer_pos.min() + 1.0,
            mask.sum(),
        )
        reassigned = np.zeros_like(layer_pos)
        reassigned[order] = target_positions
        pos[mask, 1] = reassigned

    return pos

def visualize_graph(
    pruned_matrix: torch.Tensor,
    pruned_labels: torch.Tensor,
):
    pruned_matrix = pruned_matrix.cpu()

    num_nodes = len(pruned_labels)

    # Group nodes by layer so each column corresponds to a model layer.
    layer_to_nodes = defaultdict(list)
    for idx, (layer, _) in enumerate(pruned_labels.tolist()):
        layer_to_nodes[layer].append(idx)

    sorted_layers = sorted(layer_to_nodes.keys())
    layer_x = {layer: i for i, layer in enumerate(sorted_layers)}

    node_x = np.zeros(num_nodes, dtype=float)
    node_y = np.zeros(num_nodes, dtype=float)
    node_display_text = [""] * num_nodes
    node_hover_text = [""] * num_nodes

    for layer in sorted_layers:
        indices = layer_to_nodes[layer]
        # Even spacing from top (high index) to bottom (low index).
        ys = np.linspace(len(indices) - 1, 0, len(indices))
        for y_val, node_idx in zip(ys, indices):
            node_x[node_idx] = layer_x[layer]
            node_y[node_idx] = y_val
            layer_val, feat_idx_val = pruned_labels[node_idx].tolist()

            node_display_text[node_idx] = f'L{layer_val} F{feat_idx_val}'
            node_hover_text[node_idx] = (
                f"<b>L{layer_val} F{feat_idx_val}</b>"
            )

    # Layer-wise normalization keeps alpha comparable within each column.
    layer_indices = np.array([layer for layer, _ in pruned_labels.tolist()])

    rows, cols = pruned_matrix.nonzero(as_tuple=True)
    edges = list(zip(rows.tolist(), cols.tolist()))

    layout_pos = graphlayout(node_x, node_y, edges)
    node_x = layout_pos[:, 0]
    node_y = layout_pos[:, 1]

    x_min, x_max = node_x.min(), node_x.max()
    y_min, y_max = node_y.min(), node_y.max()
    x_padding = max(0.25, 0.12 * (x_max - x_min if x_max > x_min else 1.0))
    y_padding = max(0.25, 0.12 * (y_max - y_min if y_max > y_min else 1.0))

    node_trace = go.Scatter(
        x=node_x,
        y=node_y,
        mode="markers+text",
        text=node_display_text,
        hovertext=node_hover_text,
        hoverinfo="text",
        textposition="bottom center",
        textfont=dict(size=12, color="#555"),
        marker=dict(
            size=16,
            color='rgb(192, 192, 192)',
            line=dict(width=2),
        ),
    )

    weights = pruned_matrix[rows, cols].numpy()
    max_weight = np.max(np.abs(weights)) if weights.size else 1.0

    edge_traces = []
    edge_annotations = []
    for r, c, w in zip(rows.tolist(), cols.tolist(), weights.tolist()):
        width = 1.2 + 4.8 * (abs(w) / max_weight)
        edge_traces.append(
            go.Scatter(
                x=[node_x[c], node_x[r]],
                y=[node_y[c], node_y[r]],
                mode="lines",
                line=dict(color="#888", width=width),
                hoverinfo="skip",
            )
        )
        mid_x = 0.5 * (node_x[c] + node_x[r])
        mid_y = 0.5 * (node_y[c] + node_y[r])
        edge_annotations.append(
            dict(
                x=mid_x,
                y=mid_y,
                text=f"{w/max_weight:.3f}",
                showarrow=False,
                font=dict(size=10, color="#444"),
                bgcolor="rgba(255, 255, 255, 0.8)",
            )
        )

    fig = go.Figure(
        data=edge_traces + [node_trace],
        layout=go.Layout(
            # annotations=edge_annotations,
            showlegend=False,
            hovermode="closest",
            margin=dict(b=30, l=30, r=30, t=50),
            xaxis=dict(
                showgrid=False,
                zeroline=False,
                tickvals=list(layer_x.values()),
                ticktext=[f"Layer {layer}" for layer in sorted_layers],
                ticks="outside",
                range=[x_min - x_padding, x_max + x_padding],
            ),
            yaxis=dict(
                showgrid=False,
                zeroline=False,
                showticklabels=False,
                range=[y_min - y_padding, y_max + y_padding],
            ),
        ),
    )

    fig.show()