"""End-to-end GNN-PPI pathway extraction pipeline entry point.

This script wires the full pipeline together: it parses an IID file, builds the
graph and adjacency matrix, and obtains the spatially-bounded adjacency
``A_spatial = A ∘ M``. When the learned spatial mask is enabled, ``M`` is learned
jointly with the GNN and the spatially-constrained subgraph ``G'`` is rebuilt
from the trained mask (with a fallback to the unmasked graph if the mask would
disconnect the requested endpoints). The GNN then yields node embeddings and
per-edge ``P_bio`` values, ``G'`` is reweighted with the learned ``P_bio``, a
consistent embedding heuristic is built, A* search extracts the optimal pathway,
and the result is reported with the Corollary 6.1 duality.
"""

from __future__ import annotations

import logging
import math

import networkx as nx
import torch
import yaml

from data.graph_builder import GraphBuilder
from data.iid_parser import IIDParser
from data.spatial_mask import SpatialMask
from explainability.pathway_extractor import PathwayExtractor
from model.gnn import PNNGNN
from model.spatial_mask import LearnedSpatialMask
from search.astar import AStarSearch
from search.heuristic import EmbeddingHeuristic
from training.trainer import Trainer
from utils.graph_utils import (
    build_embedding_dict,
    graph_from_adjacency,
    learned_mask_to_sparse,
    update_edge_weights,
)

logger = logging.getLogger(__name__)


def load_config(path: str) -> dict:
    """Load the YAML pipeline configuration.

    Args:
        path: Path to the YAML config file.

    Returns:
        The parsed configuration dictionary.
    """
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def run(config_path: str = "config.yaml") -> dict:
    """Execute the full GNN-PPI pathway extraction pipeline.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        The extracted pathway dictionary produced by
        :class:`~explainability.pathway_extractor.PathwayExtractor`.
    """
    config = load_config(config_path)
    tissue = config["data"].get("tissue")
    source = config["search"]["source"]
    target = config["search"]["target"]

    parser = IIDParser(config["data"]["iid_path"])
    edges = parser.parse()

    builder = GraphBuilder(edges)
    graph, A = builder.build()
    nodes = builder.nodes
    num_nodes = len(nodes)

    masker = SpatialMask(graph, tissue)
    M = masker.build_mask(tissue)
    A_spatial = masker.apply(A, M)
    logger.info("Computed baseline A_spatial with %d stored entries", A_spatial.nnz)
    G_prime = graph_from_adjacency(A_spatial, nodes)

    data = builder.to_pyg()

    mask_cfg = config.get("spatial_mask", {}) or {}
    learned_mask = None
    if mask_cfg.get("enabled", False):
        learned_mask = LearnedSpatialMask(
            in_channels=data.x.size(1),
            hidden_dim=mask_cfg.get("hidden_dim", 64),
            temperature=mask_cfg.get("temperature", 1.0),
        )
        logger.info("Learned spatial mask enabled; A_spatial = A ∘ M is learned")

    model = PNNGNN(
        in_channels=data.x.size(1),
        hidden_dim=config["model"]["hidden_dim"],
        num_layers=config["model"]["num_layers"],
        spatial_mask=learned_mask,
    )
    model.eval()
    with torch.no_grad():
        H, P_bio = model(data)

    training_cfg = config.get("training", {}) or {}
    if training_cfg.get("enabled", False):
        trainer = Trainer(
            model=model,
            data=data,
            G=graph,
            lr=training_cfg.get("lr", 1e-3),
            epochs=training_cfg.get("epochs", 100),
            pos_threshold=training_cfg.get("pos_threshold", 0.7),
            neg_ratio=training_cfg.get("neg_ratio", 3),
            checkpoint_dir=training_cfg.get("checkpoint_dir", "checkpoints/"),
            mask_l1=mask_cfg.get("l1_lambda", 0.0),
        )
        trainer.train()
        model.eval()
        with torch.no_grad():
            H, P_bio = model(data)

    if learned_mask is not None:
        with torch.no_grad():
            gates = model.spatial_mask_values(data)
        M_learned = learned_mask_to_sparse(
            data.edge_index,
            gates,
            num_nodes,
            threshold=mask_cfg.get("threshold", 0.5),
        )
        A_spatial_learned = masker.apply(A, M_learned)
        total = A.nnz
        kept = A_spatial_learned.nnz
        pruned_pct = 100.0 * (1.0 - kept / total) if total else 0.0
        logger.info(
            "Learned A_spatial = A ∘ M kept %d of %d directed edges (%.1f%% pruned)",
            kept,
            total,
            pruned_pct,
        )
        G_prime_learned = graph_from_adjacency(A_spatial_learned, nodes)
        if nx.has_path(G_prime_learned, source, target):
            G_prime = G_prime_learned
        else:
            logger.warning(
                "Learned spatial mask disconnects %s from %s; falling back to "
                "the unmasked G'",
                source,
                target,
            )

    update_edge_weights(G_prime, data.edge_index, P_bio, nodes)

    phi = build_embedding_dict(H, nodes)
    heuristic = EmbeddingHeuristic(phi, target, config["search"]["kappa"])

    searcher = AStarSearch(G_prime, heuristic)
    P_star = searcher.search(source, target)

    extractor = PathwayExtractor(P_star, G_prime)
    pathway = extractor.extract()

    logger.info("Optimal pathway P*: %s", extractor.to_readable({}))
    logger.info(
        "Pathway summary: total_cost=%.4f joint_probability=%.6f length=%d",
        pathway["total_cost"],
        pathway["joint_probability"],
        pathway["length"],
    )
    logger.info(
        "Corollary 6.1 duality | total_cost=%.6f | joint_probability=%.6f | "
        "exp(-total_cost)=%.6f",
        pathway["total_cost"],
        pathway["joint_probability"],
        math.exp(-pathway["total_cost"]),
    )
    return pathway


def main() -> None:
    """Configure logging and run the pipeline."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    run()


if __name__ == "__main__":
    main()
