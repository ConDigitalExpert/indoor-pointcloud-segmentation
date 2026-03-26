"""Spatial post-processing: smoothing, island removal, geometric heuristics."""

from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy.spatial import KDTree
from sklearn.cluster import DBSCAN

from .class_mapping import NUM_USER_CLASSES
from .config import PipelineConfig


def postprocess_labels(
    xyz: np.ndarray,
    labels: np.ndarray,
    confidences: np.ndarray,
    cfg: PipelineConfig,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply spatial consistency and cleanup to the fused labels.

    Steps
    -----
    1. KNN majority-vote smoothing (low-confidence points adopt neighbours).
    2. Connected-component filtering to remove tiny label islands.
    3. Geometric heuristics for beam and column detection.

    Parameters
    ----------
    xyz         : [N, 3]
    labels      : [N] uint8
    confidences : [N] float32

    Returns
    -------
    labels      : [N] uint8  (modified in-place copy)
    confidences : [N] float32
    """
    labels = labels.copy()
    confidences = confidences.copy()

    print("  Post-processing: KNN smoothing ...")
    labels = _knn_smooth(xyz, labels, confidences, cfg)

    print("  Post-processing: removing small islands ...")
    labels = _remove_small_islands(xyz, labels, cfg)

    print("  Post-processing: geometric heuristics ...")
    labels = _geometric_heuristics(xyz, labels, confidences, cfg)

    return labels, confidences


# ── 1. KNN smoothing ─────────────────────────────────────────────────

def _knn_smooth(
    xyz: np.ndarray,
    labels: np.ndarray,
    confidences: np.ndarray,
    cfg: PipelineConfig,
) -> np.ndarray:
    """Re-assign low-confidence points to the majority label of their neighbours."""
    k = cfg.spatial_smoothing_k
    tree = KDTree(xyz)

    low_conf_mask = confidences < cfg.smoothing_confidence_threshold
    low_conf_indices = np.where(low_conf_mask)[0]

    if len(low_conf_indices) == 0:
        return labels

    # Query neighbours only for low-confidence points
    _, neighbour_idx = tree.query(xyz[low_conf_indices], k=k)

    for i, idx in enumerate(low_conf_indices):
        nbr_labels = labels[neighbour_idx[i]]
        counts = np.bincount(nbr_labels, minlength=NUM_USER_CLASSES)
        majority = counts.argmax()
        if (
            majority != labels[idx]
            and counts[majority] > k * cfg.smoothing_majority_ratio
        ):
            labels[idx] = majority

    return labels


# ── 2. Island removal ────────────────────────────────────────────────

def _remove_small_islands(
    xyz: np.ndarray,
    labels: np.ndarray,
    cfg: PipelineConfig,
) -> np.ndarray:
    """Remove connected components of each label smaller than a threshold."""
    for label_id in range(1, NUM_USER_CLASSES):
        mask = labels == label_id
        n_pts = mask.sum()
        if n_pts < cfg.island_min_points:
            labels[mask] = 0
            continue
        if n_pts < 100:
            continue

        pts = xyz[mask]

        # DBSCAN to find connected components
        clustering = DBSCAN(
            eps=cfg.island_dbscan_eps,
            min_samples=cfg.island_dbscan_min_samples,
        ).fit(pts)

        component_ids = clustering.labels_
        global_indices = np.where(mask)[0]

        for comp_id in set(component_ids):
            if comp_id == -1:
                # Noise points from DBSCAN
                comp_mask = component_ids == -1
                labels[global_indices[comp_mask]] = 0
                continue
            comp_mask = component_ids == comp_id
            if comp_mask.sum() < cfg.island_min_points:
                labels[global_indices[comp_mask]] = 0

    return labels


# ── 3. Geometric heuristics ──────────────────────────────────────────

def _geometric_heuristics(
    xyz: np.ndarray,
    labels: np.ndarray,
    confidences: np.ndarray,
    cfg: PipelineConfig,
) -> np.ndarray:
    """Use geometry to refine classifications that ADE20K struggles with.

    - Beams: horizontal linear structures near ceiling height.
    - Columns: vertical linear structures.
    - Pipes: elongated cylindrical unlabeled geometry.
    """
    # Detect ceiling height
    ceiling_mask = labels == 3  # ceiling
    if ceiling_mask.sum() > 100:
        ceiling_z = np.median(xyz[ceiling_mask, 2])
    else:
        ceiling_z = np.percentile(xyz[:, 2], 95)

    floor_mask = labels == 2  # floor
    if floor_mask.sum() > 100:
        floor_z = np.median(xyz[floor_mask, 2])
    else:
        floor_z = np.percentile(xyz[:, 2], 5)

    # Find unlabeled points that might be beams, columns, or pipes
    unlabeled = labels == 0
    if unlabeled.sum() < 50:
        return labels

    unlabeled_idx = np.where(unlabeled)[0]
    unlabeled_xyz = xyz[unlabeled_idx]

    # Cluster unlabeled points
    if len(unlabeled_xyz) > 500_000:
        # Subsample for DBSCAN (it doesn't scale well)
        sample_idx = np.random.choice(
            len(unlabeled_xyz), 500_000, replace=False
        )
        sample_xyz = unlabeled_xyz[sample_idx]
    else:
        sample_idx = np.arange(len(unlabeled_xyz))
        sample_xyz = unlabeled_xyz

    clustering = DBSCAN(eps=0.2, min_samples=30).fit(sample_xyz)

    for comp_id in set(clustering.labels_):
        if comp_id == -1:
            continue

        comp_mask = clustering.labels_ == comp_id
        comp_xyz = sample_xyz[comp_mask]
        comp_global_idx = unlabeled_idx[sample_idx[comp_mask]]

        if len(comp_xyz) < 50:
            continue

        # PCA on the cluster
        centroid = comp_xyz.mean(axis=0)
        cov = np.cov((comp_xyz - centroid).T)
        eigenvalues = np.linalg.eigvalsh(cov)
        eigenvalues = np.sort(eigenvalues)[::-1]  # largest first

        # Linearity ratio: largest eigenvalue vs second
        if eigenvalues[1] < 1e-9:
            continue
        linearity = eigenvalues[0] / eigenvalues[1]

        # Planarity ratio
        if eigenvalues[2] < 1e-9:
            continue
        planarity = eigenvalues[1] / eigenvalues[2]

        z_range = comp_xyz[:, 2].max() - comp_xyz[:, 2].min()
        mean_z = comp_xyz[:, 2].mean()

        # Beam: high linearity, near ceiling, mostly horizontal
        if (
            linearity > 5
            and abs(mean_z - ceiling_z) < 0.5
            and z_range < 1.0
        ):
            labels[comp_global_idx] = 5  # beam
            continue

        # Column: high linearity, vertical (large Z range)
        if linearity > 5 and z_range > (ceiling_z - floor_z) * 0.5:
            labels[comp_global_idx] = 4  # column
            continue

        # Pipe: very high linearity, narrow cross-section
        cross_section = np.sqrt(eigenvalues[1])
        if linearity > 8 and cross_section < 0.15:
            labels[comp_global_idx] = 8  # pipe
            continue

    return labels
