"""Multi-view label voting: fuse per-view labels into a single label per point."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from .class_mapping import NUM_USER_CLASSES
from .config import PipelineConfig


class VoteAccumulator:
    """Accumulate per-class votes for each point across views.

    For large point clouds (>50M) the vote matrix is memory-mapped to
    avoid consuming tens of GB of RAM.
    """

    def __init__(self, n_points: int, cfg: PipelineConfig):
        self.n_points = n_points
        self.n_classes = NUM_USER_CLASSES
        self.cfg = cfg

        if cfg.use_memmap and n_points > 20_000_000:
            memmap_dir = cfg.memmap_dir or tempfile.gettempdir()
            self._path = Path(memmap_dir) / "vote_counts.dat"
            self.votes = np.memmap(
                str(self._path),
                dtype=np.float32,
                mode="w+",
                shape=(n_points, self.n_classes),
            )
            self._is_memmap = True
        else:
            self.votes = np.zeros(
                (n_points, self.n_classes), dtype=np.float32
            )
            self._is_memmap = False

    def accumulate(
        self,
        indices: np.ndarray,
        labels: np.ndarray,
        confidences: np.ndarray,
    ) -> None:
        """Add votes for a batch of (point_index, label, confidence) triples."""
        if len(indices) == 0:
            return
        np.add.at(
            self.votes, (indices, labels.astype(np.intp)), confidences
        )

    def resolve(self) -> Tuple[np.ndarray, np.ndarray]:
        """Compute final labels and confidences from accumulated votes.

        Returns
        -------
        labels      : [N] uint8
        confidences : [N] float32  (fraction of votes for the winning class)
        """
        total = self.votes.sum(axis=1)

        labels = np.argmax(self.votes, axis=1).astype(np.uint8)

        max_votes = self.votes[np.arange(self.n_points), labels]
        confidences = np.divide(
            max_votes, total, out=np.zeros_like(max_votes), where=total > 0
        )

        # Mark under-observed points as unlabeled
        insufficient = total < self.cfg.min_vote_count
        labels[insufficient] = 0
        confidences[insufficient] = 0.0

        return labels, confidences

    def cleanup(self) -> None:
        """Delete the memory-mapped file if one was created."""
        if self._is_memmap and self._path.exists():
            del self.votes
            self._path.unlink(missing_ok=True)
