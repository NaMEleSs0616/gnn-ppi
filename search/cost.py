"""Edge cost and path scoring functions for biological pathway search.

This module defines the biological edge cost ``c(u, v) = -ln(P_bio)`` and helper
functions for summing costs and multiplying probabilities along a path. It
contains search-support logic only and no GNN logic.
"""

from __future__ import annotations

import logging
import math
from typing import Final

import networkx as nx

logger = logging.getLogger(__name__)

_P_BIO_FLOOR: Final[float] = 1e-9


def biological_cost(p_bio: float) -> float:
    """Return the biological edge cost ``c(u, v) = -ln(P_bio)``.

    ``P_bio`` is floored at ``1e-9`` before the logarithm is applied so that the
    cost remains finite, matching the project's mathematical contract.

    Args:
        p_bio: Biological interaction probability in ``(0, 1]``.

    Returns:
        The non-negative edge cost ``c_uv``.
    """
    c_uv = -math.log(max(p_bio, _P_BIO_FLOOR))
    return c_uv


def path_cost(path: list[str], G: nx.Graph) -> float:
    """Compute the total path cost ``Σ c(u, v)``.

    Args:
        path: Ordered sequence of node IDs defining the path. Consecutive
            node IDs ``(u, v)`` are treated as edges.
        G: Graph holding ``p_bio`` attributes on its edges.

    Returns:
        The summed biological cost over all consecutive edges of the path.
    """
    total_cost = 0.0
    for u, v in zip(path[:-1], path[1:]):
        p_bio = float(G[u][v]["p_bio"])
        total_cost += biological_cost(p_bio)
    return total_cost


def path_probability(path: list[str], G: nx.Graph) -> float:
    """Compute the joint path probability ``Π p_bio``.

    Args:
        path: Ordered sequence of node IDs defining the path. Consecutive
            node IDs ``(u, v)`` are treated as edges.
        G: Graph holding ``p_bio`` attributes on its edges.

    Returns:
        The product of biological probabilities over all consecutive edges.
    """
    joint_probability = 1.0
    for u, v in zip(path[:-1], path[1:]):
        joint_probability *= float(G[u][v]["p_bio"])
    return joint_probability
