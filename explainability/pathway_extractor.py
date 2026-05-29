"""Human-readable extraction of optimal biological pathways.

This module consumes the optimal path ``P*`` produced by the search package and
renders structured and human-readable summaries. It reads only from the search
output and the graph; it never re-runs the model.
"""

from __future__ import annotations

import logging

import networkx as nx

from search.cost import biological_cost, path_cost, path_probability

logger = logging.getLogger(__name__)


class PathwayExtractor:
    """Extract structured and readable summaries of an optimal pathway.

    The extractor turns the node sequence ``P*`` into an annotated cascade,
    reporting per-edge probabilities and costs alongside the total cost and the
    joint interaction probability.
    """

    def __init__(self, P_star: list[str], G_prime: nx.Graph) -> None:
        """Initialise the extractor.

        Args:
            P_star: The optimal path ``P*`` as an ordered list of node IDs.
            G_prime: The graph holding ``p_bio`` attributes on its edges.
        """
        self.P_star = P_star
        self.G_prime = G_prime

    def extract(self) -> dict:
        """Build a structured description of the pathway.

        Returns:
            A dictionary with the keys:

            - ``nodes``: ordered list of node IDs.
            - ``edges``: list of ``(u, v, p_bio, cost)`` tuples.
            - ``total_cost``: the summed edge cost ``Σ c(u, v)``.
            - ``joint_probability``: the product ``Π p_bio``.
            - ``length``: the number of edges in the path.
        """
        edges: list[tuple] = []
        for u, v in zip(self.P_star[:-1], self.P_star[1:]):
            p_bio = float(self.G_prime[u][v]["p_bio"])
            c_uv = biological_cost(p_bio)
            edges.append((u, v, p_bio, c_uv))

        result: dict = {
            "nodes": list(self.P_star),
            "edges": edges,
            "total_cost": path_cost(self.P_star, self.G_prime),
            "joint_probability": path_probability(self.P_star, self.G_prime),
            "length": len(edges),
        }
        return result

    def to_readable(self, protein_names: dict[str, str]) -> str:
        """Render the pathway as a readable cascade string.

        Args:
            protein_names: Mapping from node IDs to display names. Missing
                entries fall back to the node ID itself.

        Returns:
            A string such as ``ProteinA (p=0.92) → ProteinB (p=0.87) → ProteinC``.
        """
        if not self.P_star:
            return ""

        segments: list[str] = []
        for u, v in zip(self.P_star[:-1], self.P_star[1:]):
            name = protein_names.get(u, u)
            p_bio = float(self.G_prime[u][v]["p_bio"])
            segments.append(f"{name} (p={p_bio:.2f})")

        last_node = self.P_star[-1]
        segments.append(protein_names.get(last_node, last_node))
        return " → ".join(segments)
