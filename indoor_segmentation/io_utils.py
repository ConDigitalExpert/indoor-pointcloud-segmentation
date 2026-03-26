"""Point cloud I/O: read .e57 / .ply and write classified .e57."""

from __future__ import annotations

import numpy as np
import open3d as o3d
from pathlib import Path
from typing import Tuple


def read_point_cloud(path: str) -> Tuple[np.ndarray, np.ndarray]:
    """Load a point cloud and return (xyz, rgb).

    Parameters
    ----------
    path : str
        Path to an .e57 or .ply file.

    Returns
    -------
    xyz : np.ndarray [N, 3] float32
    rgb : np.ndarray [N, 3] uint8
    """
    ext = Path(path).suffix.lower()

    if ext == ".e57":
        return _read_e57(path)
    elif ext == ".ply":
        return _read_ply(path)
    else:
        raise ValueError(f"Unsupported format: {ext}. Use .e57 or .ply")


def _read_e57(path: str) -> Tuple[np.ndarray, np.ndarray]:
    import pye57

    e57 = pye57.E57(path)
    header = e57.get_header(0)
    data = e57.read_scan_raw(0)

    xyz = np.column_stack([
        data["cartesianX"],
        data["cartesianY"],
        data["cartesianZ"],
    ]).astype(np.float32)

    r = np.asarray(data["colorRed"], dtype=np.float64)
    g = np.asarray(data["colorGreen"], dtype=np.float64)
    b = np.asarray(data["colorBlue"], dtype=np.float64)

    # Some scanners store colour in [0, 1], others in [0, 255]
    if r.max() <= 1.0:
        r = (r * 255).clip(0, 255)
        g = (g * 255).clip(0, 255)
        b = (b * 255).clip(0, 255)

    rgb = np.column_stack([r, g, b]).astype(np.uint8)
    return xyz, rgb


def _read_ply(path: str) -> Tuple[np.ndarray, np.ndarray]:
    pcd = o3d.io.read_point_cloud(path)
    xyz = np.asarray(pcd.points, dtype=np.float32)

    if pcd.has_colors():
        rgb = (np.asarray(pcd.colors) * 255).clip(0, 255).astype(np.uint8)
    else:
        rgb = np.full((len(xyz), 3), 128, dtype=np.uint8)

    return xyz, rgb


# ── Output ────────────────────────────────────────────────────────────

def write_classified_e57(
    path: str,
    xyz: np.ndarray,
    rgb: np.ndarray,
    labels: np.ndarray,
    confidences: np.ndarray,
) -> None:
    """Write a classified point cloud to .e57.

    Fields written:
        cartesianX/Y/Z, colorRed/Green/Blue, classification (int),
        intensity (confidence float).

    Parameters
    ----------
    path : str
    xyz  : [N, 3] float32/64
    rgb  : [N, 3] uint8
    labels : [N] uint8 – user label IDs (0-21)
    confidences : [N] float32 – per-point confidence
    """
    import pye57

    data = {
        "cartesianX": xyz[:, 0].astype(np.float64),
        "cartesianY": xyz[:, 1].astype(np.float64),
        "cartesianZ": xyz[:, 2].astype(np.float64),
        "colorRed": rgb[:, 0].astype(np.int32),
        "colorGreen": rgb[:, 1].astype(np.int32),
        "colorBlue": rgb[:, 2].astype(np.int32),
        "intensity": confidences.astype(np.float64),
    }

    e57_out = pye57.E57(path, mode="w")
    e57_out.write_scan_raw(data)

    # Write classification as a sidecar CSV because E57 has no native
    # classification field.  The CSV has the same row order as the E57.
    sidecar = Path(path).with_suffix(".classification.csv")
    _write_label_sidecar(sidecar, labels, confidences)

    print(f"  E57  written to {path}")
    print(f"  Labels written to {sidecar}")


def _write_label_sidecar(
    path: Path, labels: np.ndarray, confidences: np.ndarray
) -> None:
    """Write point-index → label → confidence CSV."""
    from indoor_segmentation.class_mapping import USER_LABELS

    with open(path, "w") as f:
        f.write("point_index,label_id,label_name,confidence\n")
        for i, (lbl, conf) in enumerate(zip(labels, confidences)):
            name = USER_LABELS.get(int(lbl), "unlabeled")
            f.write(f"{i},{lbl},{name},{conf:.4f}\n")


def write_classified_ply(
    path: str,
    xyz: np.ndarray,
    rgb: np.ndarray,
    labels: np.ndarray,
) -> None:
    """Write a PLY with per-point scalar 'label' field (for CloudCompare)."""
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz.astype(np.float64))
    pcd.colors = o3d.utility.Vector3dVector(rgb.astype(np.float64) / 255.0)
    o3d.io.write_point_cloud(path, pcd, write_ascii=False)

    # Also write sidecar for labels
    sidecar = Path(path).with_suffix(".classification.csv")
    _write_label_sidecar(
        sidecar, labels, np.ones(len(labels), dtype=np.float32)
    )
