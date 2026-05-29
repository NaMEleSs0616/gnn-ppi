"""Parsing of Integrated Interactions Database (IID) files.

This module reads raw IID CSV/TSV files and produces a normalised edge table
with biological interaction probabilities. It resolves real-world IID column
naming conventions via a configurable column map (with fallbacks) before any
downstream processing. It performs I/O and preprocessing only and contains no
model or search logic.
"""

from __future__ import annotations

import logging
import os
from typing import Final

import pandas as pd
import yaml

logger = logging.getLogger(__name__)

_P_BIO_FLOOR: Final[float] = 1e-9
_P_BIO_CEIL: Final[float] = 1.0
_CANONICAL_KEYS: Final[tuple[str, str, str]] = ("protein1", "protein2", "score")
_DEFAULT_COLUMN_MAP: Final[dict[str, str]] = {
    "protein1": "protein1",
    "protein2": "protein2",
    "score": "score",
}


class IIDParser:
    """Parse IID CSV/TSV files into a normalised interaction edge table.

    The parser resolves the source, target and score columns using a primary
    ``column_map`` and an ordered list of ``column_map_fallbacks``. Resolved
    columns are renamed to the internal names ``source``, ``target`` and
    ``p_bio``; all filtering and clipping then runs on those internal names.
    """

    def __init__(
        self,
        file_path: str,
        column_map: dict[str, str] | None = None,
        column_map_fallbacks: list[dict[str, str]] | None = None,
    ) -> None:
        """Initialise the parser.

        Args:
            file_path: Path to an IID CSV or TSV file.
            column_map: Mapping from the canonical keys ``protein1``,
                ``protein2`` and ``score`` to the actual column names in the
                file. When omitted, the map is loaded from ``config.yaml`` at the
                project root if present, otherwise the identity default is used.
            column_map_fallbacks: Ordered alternative mappings tried when the
                primary map does not match the file's columns.
        """
        self.file_path = file_path

        if column_map is None:
            config_map, config_fallbacks = self._load_config_column_map()
            if config_map is not None:
                column_map = config_map
                if column_map_fallbacks is None:
                    column_map_fallbacks = config_fallbacks

        self.column_map: dict[str, str] = column_map or dict(_DEFAULT_COLUMN_MAP)
        self.column_map_fallbacks: list[dict[str, str]] = (
            column_map_fallbacks or []
        )

    @staticmethod
    def _load_config_column_map() -> tuple[
        dict[str, str] | None, list[dict[str, str]] | None
    ]:
        """Load ``column_map`` and ``column_map_fallbacks`` from config.

        Returns:
            A tuple ``(column_map, column_map_fallbacks)`` read from the
            project-root ``config.yaml``. Both entries are ``None`` when the
            file is absent or does not define the keys.
        """
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        config_path = os.path.join(project_root, "config.yaml")
        if not os.path.exists(config_path):
            return None, None
        with open(config_path, "r", encoding="utf-8") as handle:
            config = yaml.safe_load(handle) or {}
        return config.get("column_map"), config.get("column_map_fallbacks")

    @staticmethod
    def detect_separator(filepath: str) -> str:
        """Detect the field separator of a delimited text file.

        Args:
            filepath: Path to the delimited file.

        Returns:
            ``"\\t"`` when the first line contains a tab character, else ``","``.
        """
        with open(filepath, "r", encoding="utf-8") as handle:
            first_line = handle.readline()
        return "\t" if "\t" in first_line else ","

    def _resolve_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Resolve and rename the source, target and score columns.

        The primary ``column_map`` is tried first, then each entry in
        ``column_map_fallbacks`` in order. The first mapping whose mapped column
        names are all present in ``df`` is selected, and its columns are renamed
        to the internal names ``source``, ``target`` and ``p_bio``.

        Args:
            df: The raw DataFrame loaded from the IID file.

        Returns:
            A DataFrame restricted to the ``source``, ``target`` and ``p_bio``
            columns.

        Raises:
            ValueError: If no configured mapping matches the file's columns.
        """
        candidates = [self.column_map, *self.column_map_fallbacks]
        for mapping in candidates:
            actual_columns = [mapping[key] for key in _CANONICAL_KEYS]
            if all(column in df.columns for column in actual_columns):
                logger.info("Resolved IID columns using mapping %s", mapping)
                resolved = df.loc[:, actual_columns].copy()
                resolved = resolved.rename(
                    columns={
                        mapping["protein1"]: "source",
                        mapping["protein2"]: "target",
                        mapping["score"]: "p_bio",
                    }
                )
                return resolved

        present = list(df.columns)
        expected = [self.column_map[key] for key in _CANONICAL_KEYS]
        raise ValueError(
            "Could not resolve required columns. "
            f"Present columns: {present}. "
            f"Primary mapping expected: {expected}. "
            f"Fallback mappings tried: {self.column_map_fallbacks}"
        )

    def parse(self) -> pd.DataFrame:
        """Read and normalise the IID file.

        Returns:
            A DataFrame with columns ``source``, ``target`` and ``p_bio``,
            where ``p_bio`` is clipped to the range ``(1e-9, 1.0]``.

        Raises:
            FileNotFoundError: If the configured path does not exist.
            ValueError: If no configured column mapping matches the file.
        """
        if not os.path.exists(self.file_path):
            raise FileNotFoundError(f"IID file not found: {self.file_path}")

        separator = self.detect_separator(self.file_path)
        frame = pd.read_csv(self.file_path, sep=separator)

        rows_before = len(frame)
        logger.info("Loaded %d raw interaction rows", rows_before)

        frame = self._resolve_columns(frame)
        frame = frame.dropna(subset=["p_bio"])
        frame = frame.loc[frame["p_bio"] != 0.0]
        frame["p_bio"] = frame["p_bio"].clip(lower=_P_BIO_FLOOR, upper=_P_BIO_CEIL)

        rows_after = len(frame)
        logger.info(
            "Retained %d of %d rows after filtering", rows_after, rows_before
        )

        return frame.reset_index(drop=True)
