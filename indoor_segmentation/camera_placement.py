"""Place virtual cameras inside the point cloud for multi-view rendering."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np
from scipy.ndimage import binary_dilation, binary_fill_holes
from scipy.spatial import KDTree

from .config import PipelineConfig


@dataclass
class CameraPose:
    """A virtual camera with known position and orientation."""

    position: np.ndarray     # [3] world coords
    look_direction: np.ndarray  # [3] unit vector
    up: np.ndarray           # [3] unit vector
    fov_deg: float
    width: int
    height: int


def place_cameras(
    xyz: np.ndarray, cfg: PipelineConfig
) -> List[CameraPose]:
    """Automatically place cameras in the free space of an indoor scan.

    Strategy
    --------
    1. Detect the floor plane (bottom percentile of Z).
    2. Build a 2D occupancy grid at floor height.
    3. Find interior free-space cells (unoccupied, enclosed by occupied).
    4. Grid-sample camera positions in free space.
    5. Place cameras at multiple heights, multiple yaw directions.
    6. Validate each camera: must be ≥ min_distance from any surface.

    Returns a list of CameraPose objects.
    """
    # ── 1. Floor detection ────────────────────────────────────────────
    n_floor = max(1, int(len(xyz) * cfg.floor_detect_percentile))
    z_sorted = np.partition(xyz[:, 2], n_floor)[:n_floor]
    floor_z = float(np.median(z_sorted))

    # ── 2. 2D occupancy grid ─────────────────────────────────────────
    grid_res = 0.2  # metres per cell
    floor_band = 0.3  # ± metres around floor_z
    floor_mask = np.abs(xyz[:, 2] - floor_z) < floor_band
    floor_xy = xyz[floor_mask, :2]

    if len(floor_xy) < 10:
        # Not enough floor points – fall back to full XY
        floor_xy = xyz[:, :2]

    xy_min = floor_xy.min(axis=0) - grid_res
    xy_max = floor_xy.max(axis=0) + grid_res

    grid_shape = (
        int(np.ceil((xy_max[0] - xy_min[0]) / grid_res)),
        int(np.ceil((xy_max[1] - xy_min[1]) / grid_res)),
    )

    occupied = np.zeros(grid_shape, dtype=bool)
    gx = ((floor_xy[:, 0] - xy_min[0]) / grid_res).astype(int)
    gy = ((floor_xy[:, 1] - xy_min[1]) / grid_res).astype(int)
    gx = np.clip(gx, 0, grid_shape[0] - 1)
    gy = np.clip(gy, 0, grid_shape[1] - 1)
    occupied[gx, gy] = True

    # ── 3. Interior free-space ────────────────────────────────────────
    # Dilate occupied, fill holes → enclosed free cells
    dilated = binary_dilation(occupied, iterations=3)
    filled = binary_fill_holes(dilated)
    free_space = filled & ~occupied

    # ── 4. Sample camera positions ────────────────────────────────────
    cam_step = max(1, int(cfg.camera_grid_spacing / grid_res))
    tree = KDTree(xyz)

    cameras: List[CameraPose] = []

    for gxi in range(0, grid_shape[0], cam_step):
        for gyi in range(0, grid_shape[1], cam_step):
            if not free_space[gxi, gyi]:
                continue

            world_x = xy_min[0] + gxi * grid_res
            world_y = xy_min[1] + gyi * grid_res

            for h_offset in cfg.camera_height_offsets:
                pos = np.array([world_x, world_y, floor_z + h_offset])

                # ── 5. Validate distance to nearest surface ───────────
                dist, _ = tree.query(pos, k=1)
                if dist < cfg.min_distance_to_surface:
                    continue

                # ── 6. Multiple yaw directions ────────────────────────
                for yaw_idx in range(cfg.num_yaw_directions):
                    yaw = yaw_idx * (2.0 * np.pi / cfg.num_yaw_directions)
                    look = np.array(
                        [np.cos(yaw), np.sin(yaw), 0.0], dtype=np.float64
                    )

                    cameras.append(
                        CameraPose(
                            position=pos,
                            look_direction=look,
                            up=np.array([0.0, 0.0, 1.0]),
                            fov_deg=cfg.render_fov_deg,
                            width=cfg.render_width,
                            height=cfg.render_height,
                        )
                    )

    return cameras


def build_extrinsic(
    position: np.ndarray,
    look_dir: np.ndarray,
    up: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a camera extrinsic (world → camera).

    Returns (R, t) such that  p_cam = R @ p_world + t.
    """
    forward = look_dir / np.linalg.norm(look_dir)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    true_up = np.cross(right, forward)

    # Camera convention: -Z forward, X right, Y up
    R = np.stack([right, true_up, -forward], axis=0)  # [3, 3]
    t = -R @ position  # [3]
    return R.astype(np.float64), t.astype(np.float64)


def build_intrinsic(fov_deg: float, width: int, height: int) -> np.ndarray:
    """Build a 3 x 3 camera intrinsic matrix from FOV and resolution."""
    fx = fy = width / (2.0 * np.tan(np.radians(fov_deg / 2.0)))
    cx, cy = width / 2.0, height / 2.0
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
    return K
