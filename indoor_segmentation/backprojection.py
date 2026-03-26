"""Project 2D segmentation labels back onto 3D points."""

from __future__ import annotations

from typing import Tuple

import numpy as np

from .camera_placement import CameraPose, build_extrinsic, build_intrinsic
from .config import PipelineConfig
from .renderer import RenderedView


def backproject_labels(
    xyz: np.ndarray,
    view: RenderedView,
    label_map: np.ndarray,
    cfg: PipelineConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Transfer 2D pixel labels to visible 3D points.

    For each 3D point:
      1. Project it onto the image plane.
      2. Check it is in front of the camera and within image bounds.
      3. Compare its projected depth to the rendered depth map.
         If they match (within tolerance), the point is visible and receives
         the pixel's label.  Otherwise it is occluded.

    Parameters
    ----------
    xyz : [N, 3]
    view : RenderedView  (carries camera pose, rgb image, depth map)
    label_map : [H, W] uint8  – per-pixel user label IDs
    cfg : PipelineConfig

    Returns
    -------
    visible_indices : [M] int   – indices into xyz
    labels          : [M] uint8 – label for each visible point
    confidences     : [M] float32  (1.0 for now; could use softmax probs)
    """
    cam = view.camera
    W, H = cam.width, cam.height

    R, t = build_extrinsic(cam.position, cam.look_direction, cam.up)
    K = build_intrinsic(cam.fov_deg, W, H)

    # ── 1. World → camera coords ─────────────────────────────────────
    pts_cam = (R @ xyz.T + t.reshape(3, 1)).T  # [N, 3]

    # ── 2. In front of camera ─────────────────────────────────────────
    in_front = pts_cam[:, 2] > 0.01
    idx_front = np.where(in_front)[0]
    pts_cam = pts_cam[in_front]

    if len(pts_cam) == 0:
        return _empty()

    # ── 3. Project to pixel coords ────────────────────────────────────
    pts_px = (K @ pts_cam.T).T  # [M, 3]
    z = pts_cam[:, 2]
    u = pts_px[:, 0] / z
    v = pts_px[:, 1] / z

    # ── 4. Within image bounds ────────────────────────────────────────
    in_bounds = (u >= 0) & (u < W - 1) & (v >= 0) & (v < H - 1)
    idx_bounds = np.where(in_bounds)[0]
    u = u[in_bounds].astype(np.int32)
    v = v[in_bounds].astype(np.int32)
    z = z[in_bounds]

    if len(u) == 0:
        return _empty()

    # ── 5. Depth test (occlusion check) ───────────────────────────────
    rendered_depth = view.depth[v, u]
    # A point is visible if its depth matches the rendered depth within
    # tolerance.  rendered_depth == 0 means no geometry was rendered there.
    depth_ok = (rendered_depth > 0) & (
        np.abs(z - rendered_depth) < cfg.depth_tolerance
    )

    # ── 6. Gather labels ─────────────────────────────────────────────
    u_vis = u[depth_ok]
    v_vis = v[depth_ok]

    global_indices = idx_front[idx_bounds[depth_ok]]
    pixel_labels = label_map[v_vis, u_vis]
    confidences = np.ones(len(global_indices), dtype=np.float32)

    return global_indices, pixel_labels, confidences


def _empty():
    return (
        np.array([], dtype=np.int64),
        np.array([], dtype=np.uint8),
        np.array([], dtype=np.float32),
    )
