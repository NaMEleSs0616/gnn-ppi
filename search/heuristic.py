"""Admissible embedding-distance heuristic for A* pathway search.

This module defines a consistent heuristic ``h(n)`` based on the Euclidean
distance between GNN node embeddings, scaled by a Lipschitz constant. It
contains search-support logic only and no GNN logic.
"""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)


class EmbeddingHeuristic:
    """Consistent heuristic based on GNN node-embedding distances.

    The estimate is ``h(n) = ||phi[n] - phi[t]|| / kappa`` for ``n != t`` and is
    pinned to exactly ``0.0`` at the target ``t``. With a Lipschitz constant
    ``kappa`` bounding embedding distance against edge cost, this heuristic is
    consistent: ``h(u) ≤ c(u, v) + h(v)``.
    """

    def __init__(
        self,
        phi: dict[str, np.ndarray],
        t: str,
        kappa: float = 1.0,
    ) -> None:
        """Initialise the heuristic.

        Args:
            phi: Mapping from node IDs to embedding vectors.
            t: Target node ID.
            kappa: Positive Lipschitz constant scaling the distance.
        """
        self.phi = phi
        self.t = t
        self.kappa = kappa

    def __call__(self, node_id: str) -> float:
        """Return the heuristic estimate ``h(n)`` for ``node_id``.

        Args:
            node_id: The node to estimate the remaining cost from.

        Returns:
            ``0.0`` when ``node_id`` is the target, otherwise the scaled
            Euclidean embedding distance to the target.

        Raises:
            KeyError: If ``node_id`` or the target is absent from ``phi``.
        """
        if node_id == self.t:
            return 0.0
        if node_id not in self.phi:
            raise KeyError(f"Node '{node_id}' not in embedding dictionary")
        h_n = float(
            np.linalg.norm(self.phi[node_id] - self.phi[self.t]) / self.kappa
        )
        return h_n
