"""Spatial tiling of large point clouds into manageable chunks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

from .config import PipelineConfig


@dataclass
class ChunkInfo:
    """One spatial tile of the point cloud."""

    chunk_id: int
    # Full extent (includes overlap)
    bbox_min: np.ndarray  # [3]
    bbox_max: np.ndarray  # [3]
    # Core extent (no overlap – used when merging labels)
    core_min: np.ndarray  # [3]
    core_max: np.ndarray  # [3]
    # Global indices of points inside the full bbox
    point_indices: np.ndarray  # [M]


def compute_chunks(
    xyz: np.ndarray, cfg: PipelineConfig
) -> List[ChunkInfo]:
    """Tile the XY plane into overlapping chunks.  Z is never split.

    Parameters
    ----------
    xyz : [N, 3]
    cfg : PipelineConfig

    Returns
    -------
    List of ChunkInfo, each with global point indices.
    """
    x_min, y_min, z_min = xyz.min(axis=0)
    x_max, y_max, z_max = xyz.max(axis=0)

    step = cfg.chunk_size_meters - cfg.chunk_overlap_meters
    half_overlap = cfg.chunk_overlap_meters / 2.0

    chunks: List[ChunkInfo] = []
    chunk_id = 0

    cx = x_min
    while cx < x_max:
        cy = y_min
        while cy < y_max:
            # Core region (non-overlapping)
            core_min = np.array([cx, cy, z_min], dtype=np.float32)
            core_max = np.array(
                [cx + cfg.chunk_size_meters, cy + cfg.chunk_size_meters, z_max],
                dtype=np.float32,
            )

            # Full region (with overlap for rendering context)
            bbox_min = np.array(
                [cx - half_overlap, cy - half_overlap, z_min], dtype=np.float32
            )
            bbox_max = np.array(
                [
                    cx + cfg.chunk_size_meters + half_overlap,
                    cy + cfg.chunk_size_meters + half_overlap,
                    z_max,
                ],
                dtype=np.float32,
            )

            mask = (
                (xyz[:, 0] >= bbox_min[0])
                & (xyz[:, 0] <= bbox_max[0])
                & (xyz[:, 1] >= bbox_min[1])
                & (xyz[:, 1] <= bbox_max[1])
            )
            indices = np.where(mask)[0]

            if len(indices) > 0:
                chunk = ChunkInfo(
                    chunk_id=chunk_id,
                    bbox_min=bbox_min,
                    bbox_max=bbox_max,
                    core_min=core_min,
                    core_max=core_max,
                    point_indices=indices,
                )
                chunks.append(chunk)
                chunk_id += 1

            cy += step
        cx += step

    # Adaptive subdivision for oversized chunks
    final_chunks = []
    for c in chunks:
        if len(c.point_indices) <= cfg.max_points_per_chunk:
            final_chunks.append(c)
        else:
            final_chunks.extend(_subdivide(c, xyz, cfg))

    # Re-number
    for i, c in enumerate(final_chunks):
        c.chunk_id = i

    return final_chunks


def _subdivide(
    chunk: ChunkInfo, xyz: np.ndarray, cfg: PipelineConfig
) -> List[ChunkInfo]:
    """Split a chunk in half along its longest XY axis, recursively."""
    chunk_xyz = xyz[chunk.point_indices]
    x_range = chunk.core_max[0] - chunk.core_min[0]
    y_range = chunk.core_max[1] - chunk.core_min[1]

    split_axis = 0 if x_range >= y_range else 1
    mid = (chunk.core_min[split_axis] + chunk.core_max[split_axis]) / 2.0

    halves = []
    for side in ("lo", "hi"):
        new_core_min = chunk.core_min.copy()
        new_core_max = chunk.core_max.copy()

        if side == "lo":
            new_core_max[split_axis] = mid
        else:
            new_core_min[split_axis] = mid

        half_overlap = cfg.chunk_overlap_meters / 2.0
        new_bbox_min = new_core_min.copy()
        new_bbox_min[:2] -= half_overlap
        new_bbox_max = new_core_max.copy()
        new_bbox_max[:2] += half_overlap

        mask = (
            (xyz[:, 0] >= new_bbox_min[0])
            & (xyz[:, 0] <= new_bbox_max[0])
            & (xyz[:, 1] >= new_bbox_min[1])
            & (xyz[:, 1] <= new_bbox_max[1])
        )
        indices = np.where(mask)[0]

        if len(indices) == 0:
            continue

        sub = ChunkInfo(
            chunk_id=0,
            bbox_min=new_bbox_min,
            bbox_max=new_bbox_max,
            core_min=new_core_min,
            core_max=new_core_max,
            point_indices=indices,
        )

        if len(indices) > cfg.max_points_per_chunk:
            halves.extend(_subdivide(sub, xyz, cfg))
        else:
            halves.append(sub)

    return halves


def is_in_core(xyz: np.ndarray, core_min: np.ndarray, core_max: np.ndarray) -> np.ndarray:
    """Boolean mask: True for points inside the core (non-overlap) region."""
    return (
        (xyz[:, 0] >= core_min[0])
        & (xyz[:, 0] < core_max[0])
        & (xyz[:, 1] >= core_min[1])
        & (xyz[:, 1] < core_max[1])
    )
