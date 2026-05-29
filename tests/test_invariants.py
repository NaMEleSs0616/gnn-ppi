"""Runtime invariant tests for the GNN-PPI mathematical contract.

These tests construct every object inline so each test reads as executable
documentation of an axiom or corollary. They cover the biological cost
function, the consistent heuristic, the spatial mask Hadamard product, A*
optimality and non-re-expansion, and the pathway extractor duality.
"""

from __future__ import annotations

import math
import os
import sys

import networkx as nx
import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.graph_builder import GraphBuilder
from data.spatial_mask import SpatialMask
from explainability.pathway_extractor import PathwayExtractor
from model.gnn import PNNGNN
from model.spatial_mask import LearnedSpatialMask
from search.astar import AStarSearch
from search.cost import biological_cost, path_cost, path_probability
from search.heuristic import EmbeddingHeuristic
from utils.graph_utils import learned_mask_to_sparse


class _InstrumentedAStar(AStarSearch):
    """A* subclass that records each node added to the closed set.

    The base search adds a node to its closed set exactly once, immediately
    before iterating that node's neighbours, so wrapping ``neighbors`` counts
    closed-set additions faithfully without modifying the search itself.
    """

    def search(self, s: str, t: str) -> list[str]:
        """Run A* while recording closed-set additions.

        Args:
            s: Source node ID.
            t: Target node ID.

        Returns:
            The optimal path returned by the base search.
        """
        self.closed_additions: list[str] = []
        original_neighbors = self.G_prime.neighbors

        def counting_neighbors(node: str):
            self.closed_additions.append(node)
            return original_neighbors(node)

        self.G_prime.neighbors = counting_neighbors
        try:
            return super().search(s, t)
        finally:
            del self.G_prime.neighbors


def _zero_heuristic(G: nx.Graph, target: str) -> EmbeddingHeuristic:
    """Build a zero-valued (hence consistent) heuristic over ``G``.

    Args:
        G: The graph whose nodes need embeddings.
        target: The target node ID.

    Returns:
        An :class:`EmbeddingHeuristic` returning ``0.0`` for every node.
    """
    phi = {node: np.zeros(2, dtype=float) for node in G.nodes()}
    return EmbeddingHeuristic(phi, target, kappa=1.0)


class TestCostInvariants:
    """Invariants of the biological cost function (Axiom 1, Corollary 6.1)."""

    def test_biological_cost_zero_at_one(self) -> None:
        """``c(u, v) = -ln(1) = 0`` exactly when ``P_bio == 1``."""
        assert biological_cost(1.0) == 0.0

    def test_biological_cost_positive(self) -> None:
        """The cost is strictly positive for probabilities below one."""
        for p_bio in [0.1, 0.5, 0.9, 1e-9]:
            assert biological_cost(p_bio) > 0.0

    def test_biological_cost_floor_guard(self) -> None:
        """The floor guard maps ``0`` to the same finite cost as ``1e-9``."""
        assert biological_cost(0.0) == biological_cost(1e-9)

    def test_biological_cost_finite(self) -> None:
        """The cost stays finite across the supported probability range."""
        for p_bio in [1e-15, 1e-9, 0.5, 1.0]:
            assert math.isfinite(biological_cost(p_bio))

    def test_cost_probability_duality(self) -> None:
        """``exp(-Σ c) == Π p_bio`` along a path (Corollary 6.1)."""
        G = nx.Graph()
        G.add_edge("A", "B", p_bio=0.9)
        G.add_edge("B", "C", p_bio=0.8)
        G.add_edge("C", "D", p_bio=0.7)
        path = ["A", "B", "C", "D"]
        assert math.isclose(
            math.exp(-path_cost(path, G)),
            path_probability(path, G),
            rel_tol=1e-9,
        )


class TestHeuristicInvariants:
    """Invariants of the consistent embedding heuristic (Axiom 2)."""

    def test_h_of_target_is_zero(self) -> None:
        """``h(t) == 0.0`` exactly, regardless of the target embedding."""
        phi = {"A": np.array([1.0, 2.0]), "B": np.array([4.0, 6.0])}
        h = EmbeddingHeuristic(phi, "B", kappa=1.0)
        assert h("B") == 0.0

    def test_h_nonnegative(self) -> None:
        """The heuristic is non-negative on non-target nodes."""
        phi = {
            "A": np.array([0.0, 0.0]),
            "B": np.array([3.0, 4.0]),
            "C": np.array([-1.0, 2.0]),
        }
        h = EmbeddingHeuristic(phi, "A", kappa=2.0)
        for node in ["B", "C"]:
            assert h(node) >= 0.0

    def test_h_keyerror_on_unknown_node(self) -> None:
        """A node absent from the embedding dictionary raises ``KeyError``."""
        phi = {"A": np.array([0.0, 0.0]), "B": np.array([1.0, 1.0])}
        h = EmbeddingHeuristic(phi, "B", kappa=1.0)
        with pytest.raises(KeyError):
            h("UNKNOWN_NODE")

    def test_consistency_triangle_inequality(self) -> None:
        """``h(u) <= c(u, v) + h(v)`` for every edge under large kappa."""
        phi = {
            "A": np.array([0.0, 0.0]),
            "B": np.array([1.0, 0.0]),
            "C": np.array([0.0, 1.0]),
        }
        G = nx.Graph()
        G.add_edge("A", "B", p_bio=0.8)
        G.add_edge("B", "C", p_bio=0.7)
        G.add_edge("A", "C", p_bio=0.6)
        h = EmbeddingHeuristic(phi, "C", kappa=100.0)
        for u, v, attrs in G.edges(data=True):
            c_uv = biological_cost(attrs["p_bio"])
            assert h(u) <= c_uv + h(v) + 1e-12
            assert h(v) <= c_uv + h(u) + 1e-12


class TestSpatialMaskInvariants:
    """Invariants of the Hadamard spatial mask ``A_spatial = A ∘ M``."""

    def test_identity_mask_preserves_adjacency(self) -> None:
        """The all-ones mask leaves the adjacency unchanged (``A_spatial == A``)."""
        edges = pd.DataFrame(
            {
                "source": ["A", "B", "C"],
                "target": ["B", "C", "A"],
                "p_bio": [0.9, 0.8, 0.7],
            }
        )
        graph, A = GraphBuilder(edges).build()
        masker = SpatialMask(graph)
        M = masker.build_mask(None)
        A_spatial = masker.apply(A, M)
        difference = (A - A_spatial)
        difference.eliminate_zeros()
        assert difference.nnz == 0

    def test_hadamard_zeros_excluded_edges(self) -> None:
        """A zeroed mask entry removes exactly that edge from ``A_spatial``."""
        edges = pd.DataFrame(
            {
                "source": ["A", "B", "C"],
                "target": ["B", "C", "A"],
                "p_bio": [0.9, 0.8, 0.7],
            }
        )
        builder = GraphBuilder(edges)
        graph, A = builder.build()
        masker = SpatialMask(graph)
        M = masker.build_mask(None).tolil()
        i = builder.node_index["A"]
        j = builder.node_index["B"]
        M[i, j] = 0.0
        M[j, i] = 0.0
        A_spatial = masker.apply(A, M.tocsr())
        assert A_spatial[i, j] == 0.0
        assert A_spatial[j, i] == 0.0
        k = builder.node_index["C"]
        assert A_spatial[builder.node_index["B"], k] != 0.0


class TestAStarInvariants:
    """Invariants of the A* search (Axiom 2, Corollary 6.1)."""

    @staticmethod
    def _five_node_graph() -> nx.Graph:
        """Build a 5-node graph with a unique optimal ``A -> E`` path.

        Returns:
            A graph whose minimum-cost path from ``A`` to ``E`` is ``A-B-E``.
        """
        G = nx.Graph()
        G.add_edge("A", "B", p_bio=0.9)
        G.add_edge("B", "E", p_bio=0.9)
        G.add_edge("A", "C", p_bio=0.5)
        G.add_edge("C", "E", p_bio=0.5)
        G.add_edge("A", "D", p_bio=0.6)
        G.add_edge("D", "E", p_bio=0.4)
        G.add_edge("B", "C", p_bio=0.3)
        return G

    def test_astar_finds_known_optimal_path(self) -> None:
        """A* returns the path found by exhaustive enumeration."""
        G = self._five_node_graph()
        best_path = min(
            nx.all_simple_paths(G, "A", "E"),
            key=lambda candidate: path_cost(candidate, G),
        )
        result = AStarSearch(G, _zero_heuristic(G, "E")).search("A", "E")
        assert result == best_path
        assert result == ["A", "B", "E"]

    def test_astar_matches_networkx_optimum(self) -> None:
        """The A* path cost equals the NetworkX shortest-path cost."""
        G = self._five_node_graph()
        result = AStarSearch(G, _zero_heuristic(G, "E")).search("A", "E")
        nx_path = nx.shortest_path(
            G,
            "A",
            "E",
            weight=lambda u, v, d: -math.log(max(d["p_bio"], 1e-9)),
        )
        assert math.isclose(
            path_cost(result, G), path_cost(nx_path, G), rel_tol=1e-9
        )

    def test_astar_no_reexpansion(self) -> None:
        """No node is expanded more than once and expansions never exceed |V|."""
        G = self._five_node_graph()
        instrumented = _InstrumentedAStar(G, _zero_heuristic(G, "E"))
        instrumented.search("A", "E")
        additions = instrumented.closed_additions
        assert len(additions) <= G.number_of_nodes()
        assert len(additions) == len(set(additions))

    def test_astar_raises_on_disconnected_graph(self) -> None:
        """Searching across disconnected components raises ``ValueError``."""
        G = nx.Graph()
        G.add_edge("X", "Y", p_bio=0.9)
        G.add_edge("Z", "W", p_bio=0.9)
        with pytest.raises(ValueError):
            AStarSearch(G, _zero_heuristic(G, "Z")).search("X", "Z")

    def test_closed_set_checked_on_pop(self) -> None:
        """A stale heap entry for a closed node is skipped, not re-expanded."""
        G = nx.Graph()
        G.add_edge("S", "U", p_bio=math.exp(-1.0))
        G.add_edge("S", "V", p_bio=math.exp(-2.0))
        G.add_edge("U", "M", p_bio=math.exp(-4.0))
        G.add_edge("V", "M", p_bio=math.exp(-1.0))
        G.add_edge("M", "T", p_bio=math.exp(-3.0))
        instrumented = _InstrumentedAStar(G, _zero_heuristic(G, "T"))
        result = instrumented.search("S", "T")
        assert result == ["S", "V", "M", "T"]
        assert instrumented.closed_additions.count("M") == 1


class TestPathwayExtractor:
    """Invariants of the pathway extractor output."""

    @staticmethod
    def _path_graph() -> tuple[list[str], nx.Graph]:
        """Build a simple 4-node path graph and its node sequence.

        Returns:
            A tuple ``(path, G)`` describing the cascade ``A -> B -> C -> D``.
        """
        G = nx.Graph()
        G.add_edge("A", "B", p_bio=0.92)
        G.add_edge("B", "C", p_bio=0.87)
        G.add_edge("C", "D", p_bio=0.81)
        return ["A", "B", "C", "D"], G

    def test_extract_returns_correct_fields(self) -> None:
        """``extract`` returns all documented keys."""
        path, G = self._path_graph()
        result = PathwayExtractor(path, G).extract()
        assert set(result.keys()) == {
            "nodes",
            "edges",
            "total_cost",
            "joint_probability",
            "length",
        }

    def test_extract_cost_probability_duality(self) -> None:
        """``exp(-total_cost) == joint_probability`` (Corollary 6.1)."""
        path, G = self._path_graph()
        result = PathwayExtractor(path, G).extract()
        assert math.isclose(
            math.exp(-result["total_cost"]),
            result["joint_probability"],
            rel_tol=1e-9,
        )

    def test_to_readable_format(self) -> None:
        """The readable cascade lists every protein name in order with arrows."""
        path, G = self._path_graph()
        names = {"A": "AKT1", "B": "MTOR", "C": "TP53", "D": "EGFR"}
        readable = PathwayExtractor(path, G).to_readable(names)
        assert "→" in readable
        positions = [readable.index(names[node]) for node in path]
        assert positions == sorted(positions)


class TestLearnedSpatialMask:
    """Invariants of the learned, differentiable spatial mask ``M``."""

    @staticmethod
    def _triangle() -> tuple[GraphBuilder, nx.Graph, object]:
        """Build a triangle graph and its PyG data.

        Returns:
            A tuple ``(builder, graph, data)`` for an A-B-C triangle.
        """
        edges = pd.DataFrame(
            {
                "source": ["A", "B", "C"],
                "target": ["B", "C", "A"],
                "p_bio": [0.9, 0.8, 0.7],
            }
        )
        builder = GraphBuilder(edges)
        graph, _ = builder.build()
        data = builder.to_pyg()
        return builder, graph, data

    def test_gates_in_unit_interval(self) -> None:
        """Every mask gate lies in ``[0, 1]``."""
        _, _, data = self._triangle()
        mask = LearnedSpatialMask(in_channels=data.x.size(1), hidden_dim=8)
        M = mask(data.x, data.edge_index)
        assert torch.all(M >= 0.0) and torch.all(M <= 1.0)
        assert M.shape[0] == data.edge_index.size(1)

    def test_mask_is_symmetric(self) -> None:
        """The gate for ``(u, v)`` equals the gate for ``(v, u)``."""
        x = torch.randn(3, 5)
        edge_index = torch.tensor([[0, 1, 0, 2], [1, 0, 2, 0]], dtype=torch.long)
        mask = LearnedSpatialMask(in_channels=5, hidden_dim=8)
        M = mask(x, edge_index)
        assert torch.allclose(M[0], M[1], atol=1e-6)
        assert torch.allclose(M[2], M[3], atol=1e-6)

    def test_hard_mask_is_binary(self) -> None:
        """The straight-through hard mask produces binary values."""
        _, _, data = self._triangle()
        mask = LearnedSpatialMask(in_channels=data.x.size(1), hidden_dim=8)
        M = mask(data.x, data.edge_index, hard=True)
        assert torch.all((M == 0.0) | (M == 1.0))

    def test_sparsity_loss_is_mean_gate(self) -> None:
        """The sparsity penalty equals the mean gate and lies in ``[0, 1]``."""
        _, _, data = self._triangle()
        mask = LearnedSpatialMask(in_channels=data.x.size(1), hidden_dim=8)
        M = mask(data.x, data.edge_index)
        sparsity = LearnedSpatialMask.sparsity_loss(M)
        assert torch.allclose(sparsity, M.mean())
        assert 0.0 <= float(sparsity.detach()) <= 1.0

    def test_mask_is_differentiable(self) -> None:
        """Gradients flow from the gates back to the mask parameters."""
        _, _, data = self._triangle()
        mask = LearnedSpatialMask(in_channels=data.x.size(1), hidden_dim=8)
        M = mask(data.x, data.edge_index)
        M.sum().backward()
        first_layer = mask.gate_mlp[0]
        assert first_layer.weight.grad is not None
        assert torch.any(first_layer.weight.grad != 0.0)

    def test_temperature_must_be_positive(self) -> None:
        """A non-positive temperature raises ``ValueError``."""
        with pytest.raises(ValueError):
            LearnedSpatialMask(in_channels=4, temperature=0.0)

    def test_open_mask_preserves_adjacency(self) -> None:
        """An all-pass mask gives ``A_spatial = A ∘ M = A`` (Hadamard)."""
        builder, graph, data = self._triangle()
        _, A = builder.build()
        gates = torch.ones(data.edge_index.size(1))
        M = learned_mask_to_sparse(data.edge_index, gates, len(builder.nodes), 0.0)
        A_spatial = SpatialMask(graph).apply(A, M)
        difference = (A - A_spatial)
        difference.eliminate_zeros()
        assert difference.nnz == 0

    def test_mask_prunes_below_threshold(self) -> None:
        """Gates below the threshold are excluded from ``A_spatial``."""
        builder, graph, data = self._triangle()
        _, A = builder.build()
        gates = torch.full((data.edge_index.size(1),), 0.3)
        M = learned_mask_to_sparse(data.edge_index, gates, len(builder.nodes), 0.5)
        A_spatial = SpatialMask(graph).apply(A, M)
        assert A_spatial.nnz == 0

    def test_gnn_with_mask_returns_expected_shapes(self) -> None:
        """A masked GNN forward yields embeddings, ``P_bio`` and gates."""
        builder, _, data = self._triangle()
        num_nodes = len(builder.nodes)
        num_edges = data.edge_index.size(1)
        mask = LearnedSpatialMask(in_channels=data.x.size(1), hidden_dim=8)
        model = PNNGNN(
            in_channels=data.x.size(1),
            hidden_dim=8,
            num_layers=2,
            spatial_mask=mask,
        )
        model.eval()
        with torch.no_grad():
            H, P_bio = model(data)
            gates = model.spatial_mask_values(data)
        assert H.shape == (num_nodes, 8)
        assert P_bio.shape == (num_edges,)
        assert gates is not None and gates.shape == (num_edges,)
