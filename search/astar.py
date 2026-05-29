"""A* search for optimal biological signalling pathways.

This module implements A* over the spatially-constrained subgraph ``G'`` using
biological edge costs and a consistent embedding heuristic. With a consistent
heuristic the returned path minimises ``Σ c(u, v)`` and therefore maximises the
joint interaction probability ``Π P_bio(u, v)``. It contains search logic only.
"""

from __future__ import annotations

import heapq
import logging

import networkx as nx

from search.cost import biological_cost
from search.heuristic import EmbeddingHeuristic

logger = logging.getLogger(__name__)


class AStarSearch:
    """A* search over a spatially-constrained protein interaction graph.

    The open list is a binary min-heap keyed by ``f_n = g_n + h_n``. A closed
    set provides O(1) membership testing to prevent re-expansion of nodes.
    """

    def __init__(self, G_prime: nx.Graph, h: EmbeddingHeuristic) -> None:
        """Initialise the search.

        Args:
            G_prime: The spatially-constrained subgraph ``G'``.
            h: A consistent embedding heuristic instance.
        """
        self.G_prime = G_prime
        self.h = h

    def search(self, s: str, t: str) -> list[str]:
        """Find the optimal path ``P*`` from ``s`` to ``t``.

        Args:
            s: Source node ID.
            t: Target node ID.

        Returns:
            The ordered list of node IDs forming the optimal path ``P*``.

        Raises:
            ValueError: If an endpoint is missing or no ``s → t`` path exists.
        """
        if s not in self.G_prime:
            raise ValueError(f"Source node '{s}' not in graph")
        if t not in self.G_prime:
            raise ValueError(f"Target node '{t}' not in graph")

        g_start = 0.0
        f_start = g_start + self.h(s)
        open_list: list[tuple[float, float, str, list[str]]] = []
        heapq.heappush(open_list, (f_start, g_start, s, [s]))

        closed: set[str] = set()
        best_g: dict[str, float] = {s: g_start}
        expanded = 0

        while open_list:
            f_n, g_n, node, path = heapq.heappop(open_list)

            if node == t:
                logger.info(
                    "A* expanded %d nodes before reaching target '%s'",
                    expanded,
                    t,
                )
                return path

            if node in closed:
                continue
            closed.add(node)
            expanded += 1

            for neighbour in self.G_prime.neighbors(node):
                if neighbour in closed:
                    continue
                p_bio = float(self.G_prime[node][neighbour]["p_bio"])
                c_uv = biological_cost(p_bio)
                tentative_g = g_n + c_uv
                if tentative_g < best_g.get(neighbour, float("inf")):
                    best_g[neighbour] = tentative_g
                    f_neighbour = tentative_g + self.h(neighbour)
                    heapq.heappush(
                        open_list,
                        (f_neighbour, tentative_g, neighbour, path + [neighbour]),
                    )

        raise ValueError(f"No path exists from '{s}' to '{t}'")
