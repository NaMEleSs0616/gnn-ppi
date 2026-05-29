"""Learned, differentiable spatial mask for the protein interaction graph.

This module produces a soft binary mask ``M`` over graph edges so that the
spatially-bounded adjacency ``A_spatial = A ∘ M`` is learned jointly with the
GNN rather than fixed. The gate for an edge is a permutation-invariant function
of its endpoint features, guaranteeing a symmetric mask ``m_uv = m_vu`` that is
consistent with the undirected adjacency. It contains model logic only and no
search or I/O logic.
"""

from __future__ import annotations

import logging

import torch
from torch import nn

logger = logging.getLogger(__name__)


class LearnedSpatialMask(nn.Module):
    """Differentiable spatial mask producing per-edge gates in ``[0, 1]``.

    For an edge ``(u, v)`` the gate is

        m_uv = σ( MLP([ h_u + h_v, h_u ⊙ h_v ]) / temperature )

    The symmetric endpoint summary (sum and element-wise product) makes the gate
    invariant to endpoint order, so the resulting mask ``M`` is symmetric. The
    spatially-bounded adjacency is then ``A_spatial = A ∘ M``, realised at the
    message-passing level by scaling each edge weight by its gate. A
    straight-through hard option yields a binary mask in the forward pass while
    keeping gradients flowing through the underlying soft gate.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_dim: int = 64,
        temperature: float = 1.0,
    ) -> None:
        """Initialise the learned mask.

        Args:
            in_channels: Dimensionality of input node features.
            hidden_dim: Hidden width of the gating MLP.
            temperature: Strictly positive temperature scaling the gate logits;
                lower values sharpen the mask towards binary.

        Raises:
            ValueError: If ``temperature`` is not strictly positive.
        """
        super().__init__()
        if temperature <= 0.0:
            raise ValueError("temperature must be strictly positive")
        self.temperature = temperature
        self.gate_mlp = nn.Sequential(
            nn.Linear(2 * in_channels, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        hard: bool = False,
    ) -> torch.Tensor:
        """Compute the per-edge mask gates ``M``.

        Args:
            x: Node feature matrix of shape ``(N, in_channels)``.
            edge_index: Edge index tensor of shape ``(2, E)``.
            hard: When ``True`` a straight-through binary mask is returned while
                gradients flow through the underlying soft gate.

        Returns:
            Mask gates ``M`` of shape ``(E,)`` with values in ``[0, 1]``.
        """
        source, target = edge_index
        h_u = x[source]
        h_v = x[target]
        pair_summary = torch.cat([h_u + h_v, h_u * h_v], dim=-1)
        logits = self.gate_mlp(pair_summary).squeeze(-1)
        M = torch.sigmoid(logits / self.temperature)
        if hard:
            M_hard = (M >= 0.5).to(M.dtype)
            M = M_hard + (M - M.detach())
        return M

    @staticmethod
    def sparsity_loss(M: torch.Tensor) -> torch.Tensor:
        """Return the L1 sparsity penalty ``mean(M)`` for the mask.

        Args:
            M: Mask gates of shape ``(E,)``.

        Returns:
            The scalar mean gate magnitude, minimised to encourage a sparse
            spatial mask that prunes spurious interactions.
        """
        return M.mean()
