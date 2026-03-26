"""End-to-end orchestrator: chunk → render → segment → backproject → fuse → export."""

from __future__ import annotations

import time
from typing import Optional

import numpy as np
from tqdm import tqdm

from .backprojection import backproject_labels
from .camera_placement import place_cameras
from .chunking import ChunkInfo, compute_chunks, is_in_core
from .class_mapping import NUM_USER_CLASSES, REMOVE_LABELS, USER_LABELS
from .config import PipelineConfig
from .io_utils import read_point_cloud, write_classified_e57
from .label_fusion import VoteAccumulator
from .postprocessing import postprocess_labels
from .renderer import render_views
from .segmentation import MEPDetector, OneFormerSegmentor


def run_pipeline(cfg: PipelineConfig) -> None:
    """Run the full indoor segmentation pipeline.

    Parameters
    ----------
    cfg : PipelineConfig  (must have input_path and output_path set)
    """
    t0 = time.time()

    # ── 1. Load point cloud ───────────────────────────────────────────
    print(f"[1/7] Loading {cfg.input_path} ...")
    xyz, rgb = read_point_cloud(cfg.input_path)
    n_points = len(xyz)
    print(f"       {n_points:,} points loaded  ({xyz.nbytes / 1e9:.1f} GB)")

    # ── 2. Compute spatial chunks ─────────────────────────────────────
    print("[2/7] Computing spatial chunks ...")
    chunks = compute_chunks(xyz, cfg)
    print(f"       {len(chunks)} chunks")

    # ── 3. Initialise models ──────────────────────────────────────────
    print("[3/7] Loading segmentation models ...")
    segmentor = OneFormerSegmentor(cfg)
    mep_detector = MEPDetector(cfg) if cfg.use_mep_model else None

    # ── 4. Initialise vote accumulator ────────────────────────────────
    accumulator = VoteAccumulator(n_points, cfg)

    # ── 5. Process chunks ─────────────────────────────────────────────
    print("[4/7] Processing chunks ...")
    for chunk in tqdm(chunks, desc="Chunks", unit="chunk"):
        _process_chunk(
            chunk, xyz, rgb, segmentor, mep_detector, accumulator, cfg
        )

    # ── 6. Resolve votes → labels ─────────────────────────────────────
    print("[5/7] Resolving multi-view votes ...")
    labels, confidences = accumulator.resolve()
    accumulator.cleanup()

    # ── 7. Post-processing ────────────────────────────────────────────
    print("[6/7] Post-processing ...")
    labels, confidences = postprocess_labels(xyz, labels, confidences, cfg)

    # ── 8. Export ──────────────────────────────────────────────────────
    print("[7/7] Exporting ...")
    write_classified_e57(cfg.output_path, xyz, rgb, labels, confidences)

    # ── Summary ───────────────────────────────────────────────────────
    elapsed = time.time() - t0
    print(f"\nDone in {elapsed / 60:.1f} minutes.")
    print(f"\nLabel distribution:")
    for label_id, label_name in USER_LABELS.items():
        count = (labels == label_id).sum()
        pct = count / n_points * 100
        flag = " [REMOVE]" if label_id in REMOVE_LABELS else ""
        print(f"  {label_name:20s}: {count:>12,} points ({pct:5.1f}%){flag}")


def _process_chunk(
    chunk: ChunkInfo,
    xyz: np.ndarray,
    rgb: np.ndarray,
    segmentor: OneFormerSegmentor,
    mep_detector: Optional[MEPDetector],
    accumulator: VoteAccumulator,
    cfg: PipelineConfig,
) -> None:
    """Process a single spatial chunk: cameras → render → segment → backproject."""
    chunk_xyz = xyz[chunk.point_indices]
    chunk_rgb = rgb[chunk.point_indices]

    # ── Place cameras ─────────────────────────────────────────────────
    cameras = place_cameras(chunk_xyz, cfg)
    if len(cameras) == 0:
        return

    # ── Render views ──────────────────────────────────────────────────
    rendered_views = render_views(chunk_xyz, chunk_rgb, cameras, cfg)

    # ── Segment + back-project each view ──────────────────────────────
    images = [v.rgb for v in rendered_views]

    for batch_start in range(0, len(images), cfg.seg_batch_size):
        batch_end = min(batch_start + cfg.seg_batch_size, len(images))
        batch_imgs = images[batch_start:batch_end]
        batch_views = rendered_views[batch_start:batch_end]

        # OneFormer base segmentation
        base_labels_batch = segmentor.segment_batch(batch_imgs)

        for i, (view, base_lbl, img) in enumerate(
            zip(batch_views, base_labels_batch, batch_imgs)
        ):
            # MEP overlay
            if mep_detector is not None:
                label_map = mep_detector.detect(img, base_lbl)
            else:
                label_map = base_lbl

            # Back-project to 3D
            vis_idx, vis_labels, vis_conf = backproject_labels(
                chunk_xyz, view, label_map, cfg
            )

            if len(vis_idx) == 0:
                continue

            # Map chunk-local indices to global indices
            global_idx = chunk.point_indices[vis_idx]

            # Only keep votes for points in the core region
            core_mask = is_in_core(xyz[global_idx], chunk.core_min, chunk.core_max)
            accumulator.accumulate(
                global_idx[core_mask],
                vis_labels[core_mask],
                vis_conf[core_mask],
            )
