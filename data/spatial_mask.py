"""Spatial masking of the adjacency matrix for tissue-specific subgraphs.

This module constructs a binary spatial mask ``M`` and applies it to the
adjacency matrix ``A`` to produce the spatially-bounded adjacency
``A_spatial = A ∘ M``. It performs preprocessing only and contains no model or
search logic.
"""

from __future__ import annotations

import logging

import networkx as nx
import numpy as np
import scipy.sparse as sp

logger = logging.getLogger(__name__)


class SpatialMask:
    """Construct and apply binary spatial masks to an adjacency matrix.

    The current implementation is a stub that performs no tissue-specific
    filtering. The mask is stored sparsely so that the same code path scales
    to graphs with one million or more nodes without dense memory overflow.
    """

    def __init__(self, graph: nx.Graph, tissue: str | None = None) -> None:
        """Initialise the spatial mask builder.

        Args:
            graph: The NetworkX graph whose adjacency is to be masked.
            tissue: Optional default tissue name for tissue-specific filtering.
        """
        self.graph = graph
        self.tissue = tissue
        self.nodes: list[str] = list(graph.nodes())
        self.node_index: dict[str, int] = {
            node: idx for idx, node in enumerate(self.nodes)
        }
        self.num_nodes: int = len(self.nodes)

    def build_mask(self, tissue: str | None = None) -> sp.csr_matrix:
        """Build the binary spatial mask ``M``.

        For now this is a stub. When ``tissue`` is ``None`` an all-ones mask is
        returned (no filtering). When ``tissue`` is provided a warning is logged
        and an all-ones mask is still returned, because tissue-specific
        filtering is not yet implemented. The all-ones mask is materialised over
        the existing edge support of the graph and stored sparsely so that the
        Hadamard product leaves the adjacency unchanged while remaining scalable.

        Args:
            tissue: Optional tissue name. Falls back to the instance default.

        Returns:
            A sparse binary mask matrix ``M`` shaped ``(N, N)``.
        """
        selected = tissue if tissue is not None else self.tissue
        if selected is not None:
            logger.warning(
                "Tissue-specific filtering for '%s' is not yet implemented; "
                "returning an all-ones (no-filtering) mask",
                selected,
            )
        else:
            logger.info("No tissue specified; returning an all-ones mask")

        rows: list[int] = []
        cols: list[int] = []
        for u, v in self.graph.edges():
            i = self.node_index[u]
            j = self.node_index[v]
            rows.extend((i, j))
            cols.extend((j, i))
        data = np.ones(len(rows), dtype=np.float64)
        M = sp.csr_matrix(
            (data, (rows, cols)),
            shape=(self.num_nodes, self.num_nodes),
            dtype=np.float64,
        )
        return M

    def apply(self, A: sp.csr_matrix, M: sp.csr_matrix) -> sp.csr_matrix:
        """Compute the spatially-bounded adjacency ``A_spatial = A ∘ M``.

        Args:
            A: The adjacency matrix.
            M: The binary spatial mask.

        Returns:
            The Hadamard (element-wise) product ``A_spatial`` as a CSR matrix.
        """
        A_spatial = A.multiply(M)
        return A_spatial.tocsr()
