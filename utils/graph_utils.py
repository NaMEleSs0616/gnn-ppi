"""Shared graph utility helpers bridging tensors and NetworkX graphs.

This module provides conversions between PyTorch tensors and NetworkX graphs:
building embedding dictionaries, writing learned ``P_bio`` values onto graph
edges, and materialising a graph from a sparse adjacency matrix. It contains no
model or search logic.
"""

from __future__ import annotations

import logging

import networkx as nx
import numpy as np
import scipy.sparse as sp
import torch

logger = logging.getLogger(__name__)


def build_embedding_dict(
    H: torch.Tensor, nodes: list[str]
) -> dict[str, np.ndarray]:
    """Map node IDs to their embedding vectors.

    Args:
        H: Node embedding matrix of shape ``(N, D)``.
        nodes: Ordered node IDs aligned with the rows of ``H``.

    Returns:
        A dictionary from node ID to a NumPy embedding vector.
    """
    embeddings = H.detach().cpu().numpy()
    return {node: embeddings[idx] for idx, node in enumerate(nodes)}


def update_edge_weights(
    G: nx.Graph,
    edge_index: torch.Tensor,
    P_bio: torch.Tensor,
    nodes: list[str],
) -> None:
    """Write learned ``P_bio`` values onto graph edge attributes in place.

    Args:
        G: The graph to update.
        edge_index: Edge index tensor of shape ``(2, E)``.
        P_bio: Per-edge probabilities of shape ``(E,)``.
        nodes: Ordered node IDs aligned with the edge index columns.
    """
    sources = edge_index[0].tolist()
    targets = edge_index[1].tolist()
    values = P_bio.detach().cpu().tolist()
    for src, dst, p_bio in zip(sources, targets, values):
        u = nodes[src]
        v = nodes[dst]
        if G.has_edge(u, v):
            G[u][v]["p_bio"] = float(p_bio)


def learned_mask_to_sparse(
    edge_index: torch.Tensor,
    mask_values: torch.Tensor,
    num_nodes: int,
    threshold: float = 0.5,
) -> sp.csr_matrix:
    """Convert learned per-edge mask gates into a sparse binary mask ``M``.

    A gate is retained as a ``1`` entry when it meets ``threshold`` and dropped
    otherwise, yielding the binary spatial mask used in ``A_spatial = A ∘ M``.
    Because the gates are symmetric and ``edge_index`` carries both directions,
    the resulting matrix is symmetric.

    Args:
        edge_index: Edge index tensor of shape ``(2, E)``.
        mask_values: Per-edge gates of shape ``(E,)``.
        num_nodes: Number of nodes ``N`` in the graph.
        threshold: Minimum gate value for an edge to be kept.

    Returns:
        A sparse binary mask ``M`` of shape ``(N, N)``.
    """
    rows = edge_index[0].tolist()
    cols = edge_index[1].tolist()
    gates = mask_values.detach().cpu().tolist()
    data = [1.0 if gate >= threshold else 0.0 for gate in gates]
    M = sp.csr_matrix((data, (rows, cols)), shape=(num_nodes, num_nodes))
    M.eliminate_zeros()
    return M


def graph_from_adjacency(A: sp.csr_matrix, nodes: list[str]) -> nx.Graph:
    """Materialise an undirected graph from a sparse adjacency matrix.

    Args:
        A: Sparse adjacency matrix whose stored values are ``p_bio`` weights.
        nodes: Ordered node IDs aligned with the matrix indices.

    Returns:
        A NetworkX graph carrying ``p_bio`` attributes on each edge.
    """
    G = nx.Graph()
    G.add_nodes_from(nodes)
    coo = A.tocoo()
    for i, j, value in zip(coo.row, coo.col, coo.data):
        if i < j:
            G.add_edge(nodes[i], nodes[j], p_bio=float(value))
    return G


def largest_component_subgraph(G: nx.Graph) -> nx.Graph:
    """Return a copy of the largest connected component of ``G``.

    Args:
        G: The input graph.

    Returns:
        A new graph induced by the largest connected component, or a copy of
        the empty graph when ``G`` has no nodes.
    """
    if G.number_of_nodes() == 0:
        return G.copy()
    largest = max(nx.connected_components(G), key=len)
    return G.subgraph(largest).copy()
