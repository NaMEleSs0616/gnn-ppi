"""Graph construction from normalised IID interaction tables.

This module builds a NetworkX graph, a sparse adjacency matrix ``A`` and a
PyTorch Geometric ``Data`` object from an edge table. It performs preprocessing
only and contains no model or search logic.
"""

from __future__ import annotations

import logging
from typing import Tuple

import networkx as nx
import pandas as pd
import scipy.sparse as sp
import torch
from torch_geometric.data import Data

logger = logging.getLogger(__name__)


class GraphBuilder:
    """Build a graph, adjacency matrix and PyG data from an edge table.

    The builder expects a frame with ``source``, ``target`` and ``p_bio``
    columns as produced by :class:`~data.iid_parser.IIDParser`.
    """

    def __init__(self, edges: pd.DataFrame) -> None:
        """Initialise the builder.

        Args:
            edges: DataFrame with ``source``, ``target`` and ``p_bio`` columns.
        """
        self.edges = edges
        self.graph: nx.Graph = nx.Graph()
        self.nodes: list[str] = []
        self.node_index: dict[str, int] = {}

    def build(self) -> Tuple[nx.Graph, sp.csr_matrix]:
        """Construct the graph and the sparse adjacency matrix ``A``.

        Returns:
            A tuple ``(graph, A)`` where ``A`` is a CSR matrix whose stored
            values are the ``p_bio`` weights of each undirected edge.
        """
        for source, target, p_bio in self.edges.loc[
            :, ["source", "target", "p_bio"]
        ].itertuples(index=False):
            self.graph.add_edge(str(source), str(target), p_bio=float(p_bio))

        self.nodes = list(self.graph.nodes())
        self.node_index = {node: idx for idx, node in enumerate(self.nodes)}

        A = self._build_adjacency()

        logger.info(
            "Constructed graph with %d nodes and %d edges",
            self.graph.number_of_nodes(),
            self.graph.number_of_edges(),
        )
        return self.graph, A

    def _build_adjacency(self) -> sp.csr_matrix:
        """Assemble the sparse adjacency matrix ``A`` from graph edges.

        Returns:
            A symmetric CSR matrix with ``p_bio`` weights on both directions.
        """
        num_nodes = len(self.nodes)
        rows: list[int] = []
        cols: list[int] = []
        data: list[float] = []
        for u, v, attrs in self.graph.edges(data=True):
            i = self.node_index[u]
            j = self.node_index[v]
            p_bio = float(attrs["p_bio"])
            rows.extend((i, j))
            cols.extend((j, i))
            data.extend((p_bio, p_bio))
        return sp.csr_matrix(
            (data, (rows, cols)), shape=(num_nodes, num_nodes), dtype=float
        )

    def to_pyg(self) -> Data:
        """Convert the graph to a PyTorch Geometric ``Data`` object.

        Returns:
            A ``Data`` object with ``edge_index`` (both directions),
            ``edge_attr`` holding ``p_bio`` values, and ``x`` containing
            one-hot node identity features as a starting point.
        """
        if not self.nodes:
            self.build()

        edge_sources: list[int] = []
        edge_targets: list[int] = []
        edge_weights: list[float] = []
        for u, v, attrs in self.graph.edges(data=True):
            i = self.node_index[u]
            j = self.node_index[v]
            p_bio = float(attrs["p_bio"])
            edge_sources.extend((i, j))
            edge_targets.extend((j, i))
            edge_weights.extend((p_bio, p_bio))

        edge_index = torch.tensor(
            [edge_sources, edge_targets], dtype=torch.long
        )
        edge_attr = torch.tensor(edge_weights, dtype=torch.float).unsqueeze(1)
        x = torch.eye(len(self.nodes), dtype=torch.float)

        return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
