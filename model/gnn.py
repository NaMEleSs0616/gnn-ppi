"""Protein Network GNN stacking biological message-passing layers.

This module assembles an arbitrary number of message-passing layers and an
edge scorer to produce node embeddings and per-edge biological probabilities.
It contains model logic only and no search or I/O logic.
"""

from __future__ import annotations

import logging
from typing import Tuple

import torch
from torch import nn
from torch_geometric.data import Data

from model.edge_scorer import EdgeScorer
from model.message_passing import BiologicalMessagePassing
from model.spatial_mask import LearnedSpatialMask

logger = logging.getLogger(__name__)


class PNNGNN(nn.Module):
    """Protein Network GNN producing node embeddings and edge ``P_bio``.

    The model stacks ``num_layers`` :class:`BiologicalMessagePassing` layers and
    applies an :class:`~model.edge_scorer.EdgeScorer` to every edge in
    ``edge_index`` after the final layer. The layer count is fully configurable
    and never hardcoded. When a :class:`~model.spatial_mask.LearnedSpatialMask`
    is supplied, message passing operates on the spatially-bounded adjacency
    ``A_spatial = A ∘ M`` by scaling each edge weight by its learned gate.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_dim: int = 128,
        num_layers: int = 3,
        spatial_mask: LearnedSpatialMask | None = None,
    ) -> None:
        """Initialise the GNN.

        Args:
            in_channels: Dimensionality of input node features.
            hidden_dim: Hidden embedding dimensionality.
            num_layers: Number of message-passing layers to stack.
            spatial_mask: Optional learned spatial mask applied as the Hadamard
                factor ``M`` of ``A_spatial = A ∘ M``. When ``None`` the
                adjacency is used unmasked.
        """
        super().__init__()
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        self.spatial_mask = spatial_mask
        self.layers = nn.ModuleList()
        for layer_idx in range(num_layers):
            layer_in = in_channels if layer_idx == 0 else hidden_dim
            self.layers.append(BiologicalMessagePassing(layer_in, hidden_dim))
        self.edge_scorer = EdgeScorer(hidden_dim)

    def _masked_edge_weight(self, data: Data) -> torch.Tensor | None:
        """Compute edge weights gated by the learned spatial mask.

        The base weights are the raw edge attributes (or all-ones when absent).
        When a spatial mask is configured the base weights are multiplied by the
        per-edge gates, realising ``A_spatial = A ∘ M`` on the edge support.

        Args:
            data: A PyG ``Data`` object with ``x``, ``edge_index`` and an
                optional ``edge_attr``.

        Returns:
            The (possibly masked) edge weights of shape ``(E,)``, or ``None``
            when there are neither edge attributes nor a spatial mask.
        """
        base_weight = None
        if data.edge_attr is not None:
            base_weight = data.edge_attr.view(-1)

        if self.spatial_mask is None:
            return base_weight

        M = self.spatial_mask(data.x, data.edge_index)
        if base_weight is None:
            return M
        return base_weight * M

    def spatial_mask_values(self, data: Data) -> torch.Tensor | None:
        """Return the per-edge mask gates ``M`` for ``data``.

        Args:
            data: A PyG ``Data`` object with ``x`` and ``edge_index``.

        Returns:
            The gate tensor of shape ``(E,)``, or ``None`` when no spatial mask
            is configured.
        """
        if self.spatial_mask is None:
            return None
        return self.spatial_mask(data.x, data.edge_index)

    def forward(self, data: Data) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run the full forward pass.

        Args:
            data: A PyG ``Data`` object with ``x``, ``edge_index`` and an
                optional ``edge_attr`` carrying edge weights.

        Returns:
            A tuple ``(H, P_bio)`` where ``H`` is the node embedding matrix of
            shape ``(N, hidden_dim)`` and ``P_bio`` holds per-edge biological
            probabilities of shape ``(E,)``.
        """
        h_v = data.x
        edge_index = data.edge_index
        edge_weight = self._masked_edge_weight(data)

        for layer in self.layers:
            h_v = layer(h_v, edge_index, edge_weight)

        H = h_v
        source, target = edge_index
        P_bio = self.edge_scorer(H[source], H[target])
        return H, P_bio
