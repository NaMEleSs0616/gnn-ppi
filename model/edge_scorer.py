"""Edge scoring network producing biological interaction probabilities.

This module maps pairs of node embeddings to a biological interaction
probability ``P_bio`` via a two-layer MLP. It contains model logic only.
"""

from __future__ import annotations

import logging
from typing import Final

import torch
from torch import nn

logger = logging.getLogger(__name__)

_P_BIO_FLOOR: Final[float] = 1e-9
_P_BIO_CEIL: Final[float] = 1.0


class EdgeScorer(nn.Module):
    """Two-layer MLP scoring node-pair embeddings into ``P_bio`` values.

    The concatenation of the two node embeddings is passed through a hidden
    layer of width 64, a sigmoid produces a probability, and the result is
    clipped to ``(1e-9, 1.0]``.
    """

    def __init__(self, embedding_dim: int, hidden_dim: int = 64) -> None:
        """Initialise the edge scorer.

        Args:
            embedding_dim: Dimensionality of a single node embedding.
            hidden_dim: Hidden layer width of the MLP.
        """
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(2 * embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, h_u: torch.Tensor, h_v: torch.Tensor) -> torch.Tensor:
        """Score a batch of node-pair embeddings.

        Args:
            h_u: Source node embeddings of shape ``(E, D)``.
            h_v: Target node embeddings of shape ``(E, D)``.

        Returns:
            ``P_bio`` values of shape ``(E,)`` clipped to ``(1e-9, 1.0]``.
        """
        pair = torch.cat([h_u, h_v], dim=-1)
        logits = self.mlp(pair).squeeze(-1)
        P_bio = torch.sigmoid(logits)
        return torch.clamp(P_bio, min=_P_BIO_FLOOR, max=_P_BIO_CEIL)
