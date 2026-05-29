"""Supervised training loop for the protein-network GNN edge scorer.

This module fits :class:`~model.gnn.PNNGNN` with binary cross-entropy edge
classification. High-confidence IID edges are positive examples and randomly
sampled non-edges are negatives. The optimiser is Adam, the loss is implemented
directly with explicit probability clamping, and checkpoints are written
periodically.
"""

from __future__ import annotations

import logging
import os
from typing import Final, Tuple

import networkx as nx
import torch
from torch_geometric.data import Data

from model.gnn import PNNGNN

logger = logging.getLogger(__name__)

_BCE_FLOOR: Final[float] = 1e-7
_BCE_CEIL: Final[float] = 1.0 - 1e-7


class Trainer:
    """Train the GNN edge scorer with binary cross-entropy.

    Positive labels are edges whose raw IID score (stored in
    ``data.edge_attr``) meets ``pos_threshold``. Negative labels are randomly
    sampled node pairs that are not edges, drawn at ``neg_ratio`` per positive.
    """

    def __init__(
        self,
        model: PNNGNN,
        data: Data,
        G: nx.Graph,
        lr: float = 1e-3,
        epochs: int = 100,
        pos_threshold: float = 0.7,
        neg_ratio: int = 3,
        checkpoint_dir: str = "checkpoints/",
        device: str = "cpu",
        mask_l1: float = 0.0,
    ) -> None:
        """Initialise the trainer.

        Args:
            model: The GNN to train.
            data: PyG ``Data`` with ``x``, ``edge_index`` and ``edge_attr``
                holding raw IID scores.
            G: The interaction graph, retained for reference and logging.
            lr: Adam learning rate.
            epochs: Number of training epochs.
            pos_threshold: Minimum raw IID score for an edge to be positive.
            neg_ratio: Number of negative samples drawn per positive edge.
            checkpoint_dir: Directory for periodic checkpoints.
            device: Torch device specification, e.g. ``"cpu"`` or ``"cuda"``.
            mask_l1: Weight of the learned spatial mask L1 sparsity penalty.
                Applied only when the model carries a learned spatial mask.
        """
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.data = data.to(self.device)
        self.G = G
        self.lr = lr
        self.epochs = epochs
        self.pos_threshold = pos_threshold
        self.neg_ratio = neg_ratio
        self.checkpoint_dir = checkpoint_dir
        self.mask_l1 = mask_l1
        self.num_nodes = int(data.num_nodes)

        logger.info(
            "Trainer initialised over a graph with %d nodes and %d edges",
            self.G.number_of_nodes(),
            self.G.number_of_edges(),
        )

        self.edge_index_train, self.labels = self._build_labels()

    def _build_labels(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Assemble the training edge set and its labels.

        Returns:
            A tuple ``(edge_index_train, labels)`` where ``edge_index_train`` is
            a ``(2, E_total)`` tensor concatenating positive edges followed by
            sampled negative edges, and ``labels`` is the matching ``(E_total,)``
            tensor of ones and zeros.
        """
        edge_index = self.data.edge_index
        raw_scores = self.data.edge_attr.view(-1)

        positive_mask = raw_scores >= self.pos_threshold
        positive_edge_index = edge_index[:, positive_mask]
        num_positive = int(positive_edge_index.size(1))

        existing: set[tuple[int, int]] = {
            (int(edge_index[0, k]), int(edge_index[1, k]))
            for k in range(edge_index.size(1))
        }

        num_negative = self.neg_ratio * num_positive
        negatives = self._sample_negatives(num_negative, existing)

        if negatives:
            negative_edge_index = torch.tensor(
                negatives, dtype=torch.long, device=self.device
            ).t()
        else:
            negative_edge_index = torch.empty(
                (2, 0), dtype=torch.long, device=self.device
            )

        edge_index_train = torch.cat(
            [positive_edge_index, negative_edge_index], dim=1
        )
        labels = torch.cat(
            [
                torch.ones(num_positive, device=self.device),
                torch.zeros(negative_edge_index.size(1), device=self.device),
            ]
        )

        logger.info(
            "Built training set: %d positive and %d negative edges",
            num_positive,
            int(negative_edge_index.size(1)),
        )
        return edge_index_train, labels

    def _sample_negatives(
        self, num_negative: int, existing: set[tuple[int, int]]
    ) -> list[tuple[int, int]]:
        """Sample distinct node pairs that are not edges.

        Args:
            num_negative: Desired number of negative pairs.
            existing: Set of directed ``(i, j)`` index pairs already present.

        Returns:
            A list of distinct ``(i, j)`` index pairs absent from ``existing``.
            Fewer than ``num_negative`` pairs are returned when the graph does
            not contain enough non-edges.
        """
        negatives: list[tuple[int, int]] = []
        sampled: set[tuple[int, int]] = set()
        if num_negative <= 0 or self.num_nodes < 2:
            return negatives

        max_attempts = max(num_negative * 20, 1000)
        attempts = 0
        while len(negatives) < num_negative and attempts < max_attempts:
            attempts += 1
            i = int(torch.randint(0, self.num_nodes, (1,)))
            j = int(torch.randint(0, self.num_nodes, (1,)))
            if i == j:
                continue
            pair = (i, j)
            if pair in existing or pair in sampled:
                continue
            sampled.add(pair)
            negatives.append(pair)

        if len(negatives) < num_negative:
            logger.warning(
                "Requested %d negatives but only %d non-edges were available",
                num_negative,
                len(negatives),
            )
        return negatives

    def _bce_loss(
        self, p_bio: torch.Tensor, labels: torch.Tensor
    ) -> torch.Tensor:
        """Compute binary cross-entropy with explicit clamping.

        Implements ``L = -mean( y * log(p) + (1 - y) * log(1 - p) )`` where ``p``
        is clamped to ``(1e-7, 1 - 1e-7)`` before the logarithm to keep the loss
        finite.

        Args:
            p_bio: Predicted interaction probabilities of shape ``(E,)``.
            labels: Binary labels of shape ``(E,)``.

        Returns:
            The scalar mean BCE loss.
        """
        p = torch.clamp(p_bio, min=_BCE_FLOOR, max=_BCE_CEIL)
        loss = -torch.mean(
            labels * torch.log(p) + (1.0 - labels) * torch.log(1.0 - p)
        )
        return loss

    def train(self) -> list[float]:
        """Run the training loop.

        Returns:
            The per-epoch list of scalar loss values.
        """
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        positive_mask = self.labels >= 0.5
        negative_mask = ~positive_mask

        losses: list[float] = []
        self.model.train()
        for epoch in range(1, self.epochs + 1):
            optimizer.zero_grad()
            H, _ = self.model(self.data)
            p_train = self.model.edge_scorer(
                H[self.edge_index_train[0]], H[self.edge_index_train[1]]
            )
            bce = self._bce_loss(p_train, self.labels)
            sparsity, mean_gate = self._mask_penalty()
            loss = bce + self.mask_l1 * sparsity
            loss.backward()
            optimizer.step()

            loss_value = float(loss.item())
            losses.append(loss_value)

            mean_pos = (
                float(p_train[positive_mask].mean().item())
                if bool(positive_mask.any())
                else float("nan")
            )
            mean_neg = (
                float(p_train[negative_mask].mean().item())
                if bool(negative_mask.any())
                else float("nan")
            )
            logger.info(
                "Epoch %04d | loss=%.6f bce=%.6f | mean P_bio pos=%.4f neg=%.4f"
                " | mask mean_gate=%.4f",
                epoch,
                loss_value,
                float(bce.item()),
                mean_pos,
                mean_neg,
                mean_gate,
            )

            if epoch % 10 == 0:
                self._save_checkpoint(epoch, loss_value)

        return losses

    def _mask_penalty(self) -> Tuple[torch.Tensor, float]:
        """Compute the learned-mask sparsity penalty and its mean gate.

        Returns:
            A tuple ``(sparsity, mean_gate)`` where ``sparsity`` is the L1
            penalty tensor (zero when the model has no spatial mask) and
            ``mean_gate`` is the scalar mean gate value for logging.
        """
        M = self.model.spatial_mask_values(self.data)
        if M is None:
            return torch.zeros((), device=self.device), float("nan")
        sparsity = self.model.spatial_mask.sparsity_loss(M)
        return sparsity, float(M.mean().item())

    def _save_checkpoint(self, epoch: int, loss: float) -> None:
        """Persist the model state and training metadata.

        Args:
            epoch: The completed epoch number.
            loss: The loss value at this epoch.
        """
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        checkpoint_path = os.path.join(
            self.checkpoint_dir, f"epoch_{epoch:04d}.pt"
        )
        torch.save(
            {
                "epoch": epoch,
                "loss": loss,
                "model_state_dict": self.model.state_dict(),
            },
            checkpoint_path,
        )
        logger.info("Saved checkpoint to %s", checkpoint_path)

    def load_checkpoint(self, path: str) -> None:
        """Load model weights and metadata from a checkpoint.

        Args:
            path: Path to a checkpoint file written by ``_save_checkpoint``.
        """
        checkpoint = torch.load(
            path, map_location=self.device, weights_only=False
        )
        self.model.load_state_dict(checkpoint["model_state_dict"])
        logger.info(
            "Loaded checkpoint from %s (epoch %d, loss %.6f)",
            path,
            checkpoint["epoch"],
            checkpoint["loss"],
        )
