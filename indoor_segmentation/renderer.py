"""Render synthetic RGB + depth images from a coloured point cloud via splatting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import open3d as o3d
from scipy.ndimage import gaussian_filter

from .camera_placement import CameraPose, build_extrinsic, build_intrinsic
from .config import PipelineConfig


@dataclass
class RenderedView:
    """Result of rendering one virtual camera view."""

    camera: CameraPose
    rgb: np.ndarray       # [H, W, 3] uint8
    depth: np.ndarray     # [H, W] float32  (metres, 0 = no hit)


def render_views(
    xyz: np.ndarray,
    rgb: np.ndarray,
    cameras: List[CameraPose],
    cfg: PipelineConfig,
) -> List[RenderedView]:
    """Render all cameras via z-buffer point splatting.

    This is a pure-numpy software renderer.  Each point is projected to
    screen space and painted as a small disk.  A z-buffer handles
    occlusion.  The result is an RGB image and a depth map per camera.

    Parameters
    ----------
    xyz  : [N, 3]
    rgb  : [N, 3] uint8
    cameras : list of CameraPose
    cfg  : PipelineConfig

    Returns
    -------
    List of RenderedView
    """
    views: List[RenderedView] = []

    for cam in cameras:
        img, depth = _render_single(xyz, rgb, cam, cfg)
        views.append(RenderedView(camera=cam, rgb=img, depth=depth))

    return views


def _render_single(
    xyz: np.ndarray,
    rgb: np.ndarray,
    cam: CameraPose,
    cfg: PipelineConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Software-rasterise points into an image + depth buffer."""
    W, H = cam.width, cam.height

    R, t = build_extrinsic(cam.position, cam.look_direction, cam.up)
    K = build_intrinsic(cam.fov_deg, W, H)

    # World → camera
    pts_cam = (R @ xyz.T + t.reshape(3, 1)).T  # [N, 3]

    # Keep only points in front of camera
    in_front = pts_cam[:, 2] > 0.01
    pts_cam = pts_cam[in_front]
    pts_rgb = rgb[in_front]

    if len(pts_cam) == 0:
        return (
            np.zeros((H, W, 3), dtype=np.uint8),
            np.zeros((H, W), dtype=np.float32),
        )

    # Project to pixels
    pts_px = (K @ pts_cam.T).T  # [M, 3]
    pts_px[:, :2] /= pts_px[:, 2:3]
    u = pts_px[:, 0]
    v = pts_px[:, 1]
    z = pts_cam[:, 2]

    # Filter to image bounds (with 1-pixel margin for splat radius)
    valid = (u >= -1) & (u < W + 1) & (v >= -1) & (v < H + 1)
    u = u[valid]
    v = v[valid]
    z = z[valid]
    c = pts_rgb[valid]

    # Z-buffer splatting
    img = np.zeros((H, W, 3), dtype=np.uint8)
    depth_buf = np.full((H, W), np.inf, dtype=np.float32)

    # Compute pixel-space splat radius (adaptive to depth)
    focal = K[0, 0]
    splat_px = (cfg.splat_radius * focal / z).clip(1, 5).astype(np.int32)

    # Sort by depth (far to near) so closer points overwrite
    order = np.argsort(-z)
    u = u[order].astype(np.int32)
    v = v[order].astype(np.int32)
    z = z[order]
    c = c[order]
    splat_px = splat_px[order]

    for i in range(len(u)):
        r = int(splat_px[i])
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if dx * dx + dy * dy > r * r:
                    continue
                py = int(v[i]) + dy
                px = int(u[i]) + dx
                if 0 <= py < H and 0 <= px < W:
                    if z[i] < depth_buf[py, px]:
                        depth_buf[py, px] = z[i]
                        img[py, px] = c[i]

    # Replace inf with 0 in depth
    depth_buf[depth_buf == np.inf] = 0.0

    # Mild blur to smooth splatting artefacts
    if cfg.render_blur_sigma > 0:
        for ch in range(3):
            img[:, :, ch] = gaussian_filter(
                img[:, :, ch].astype(np.float32), sigma=cfg.render_blur_sigma
            ).astype(np.uint8)

    return img, depth_buf


# ── Optional: Open3D hardware-accelerated renderer ────────────────────

def render_views_open3d(
    xyz: np.ndarray,
    rgb: np.ndarray,
    cameras: List[CameraPose],
    cfg: PipelineConfig,
) -> List[RenderedView]:
    """Render using Open3D's OffscreenRenderer (requires display or EGL).

    Falls back to the software renderer if Open3D rendering is unavailable.
    """
    try:
        return _render_views_o3d_impl(xyz, rgb, cameras, cfg)
    except Exception as e:
        print(f"  Open3D rendering failed ({e}), falling back to software renderer")
        return render_views(xyz, rgb, cameras, cfg)


def _render_views_o3d_impl(
    xyz: np.ndarray,
    rgb: np.ndarray,
    cameras: List[CameraPose],
    cfg: PipelineConfig,
) -> List[RenderedView]:
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz.astype(np.float64))
    pcd.colors = o3d.utility.Vector3dVector(rgb.astype(np.float64) / 255.0)
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamKNN(knn=30)
    )

    W, H = cfg.render_width, cfg.render_height

    renderer = o3d.visualization.rendering.OffscreenRenderer(W, H)
    mat = o3d.visualization.rendering.MaterialRecord()
    mat.point_size = max(1.0, cfg.splat_radius * 1000)  # mm
    renderer.scene.add_geometry("pcd", pcd, mat)

    views: List[RenderedView] = []

    for cam in cameras:
        K = build_intrinsic(cam.fov_deg, W, H)
        R, t = build_extrinsic(cam.position, cam.look_direction, cam.up)

        # Open3D uses a 4x4 extrinsic (world-to-camera)
        ext = np.eye(4, dtype=np.float64)
        ext[:3, :3] = R
        ext[:3, 3] = t

        intr = o3d.camera.PinholeCameraIntrinsic(
            W, H, K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        )
        renderer.setup_camera(intr, ext)

        rgb_img = np.asarray(renderer.render_to_image())
        depth_img = np.asarray(renderer.render_to_depth_image()).astype(np.float32)

        views.append(RenderedView(camera=cam, rgb=rgb_img, depth=depth_img))

    return views
