"""Biological message-passing layer for protein interaction graphs.

This module implements a single round of GNN message passing following the
biological node-update rule. It contains model logic only and no search or I/O.
"""

from __future__ import annotations

import logging

import torch
from torch import nn
from torch_geometric.nn import MessagePassing

logger = logging.getLogger(__name__)


class BiologicalMessagePassing(MessagePassing):
    """Message-passing layer implementing the biological node update.

    The forward pass computes::

        h_v^(k) = σ( W_k · AGGREGATE({ h_u^(k-1) : u ∈ N(v) })
                     + B_k · h_v^(k-1) )

    where AGGREGATE is mean aggregation over neighbours and σ is the ReLU
    activation. ``W_k`` transforms the aggregated neighbour message and ``B_k``
    transforms the node's own previous embedding.
    """

    def __init__(self, in_channels: int, out_channels: int) -> None:
        """Initialise the layer.

        Args:
            in_channels: Dimensionality of input node features.
            out_channels: Dimensionality of output node features.
        """
        super().__init__(aggr="mean")
        self.W_k = nn.Linear(in_channels, out_channels, bias=False)
        self.B_k = nn.Linear(in_channels, out_channels, bias=True)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run one round of message passing.

        Args:
            x: Node feature matrix of shape ``(N, in_channels)``.
            edge_index: Edge index tensor of shape ``(2, E)``.
            edge_weight: Optional edge weights of shape ``(E,)`` used to scale
                neighbour messages.

        Returns:
            Updated node features of shape ``(N, out_channels)``.
        """
        aggregated = self.propagate(edge_index, x=x, edge_weight=edge_weight)
        h_v = self.W_k(aggregated) + self.B_k(x)
        return torch.relu(h_v)

    def message(
        self,
        x_j: torch.Tensor,
        edge_weight: torch.Tensor | None,
    ) -> torch.Tensor:
        """Construct messages from neighbour ``u`` to node ``v``.

        Args:
            x_j: Lifted neighbour features of shape ``(E, in_channels)``.
            edge_weight: Optional edge weights of shape ``(E,)``.

        Returns:
            Per-edge messages of shape ``(E, in_channels)``, scaled by
            ``edge_weight`` when provided.
        """
        if edge_weight is None:
            return x_j
        return x_j * edge_weight.view(-1, 1)
