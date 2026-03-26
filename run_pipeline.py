#!/usr/bin/env python3
"""CLI entry point for the indoor point cloud segmentation pipeline.

Usage
-----
    python run_pipeline.py --input scan.e57 --output classified.e57
    python run_pipeline.py --input scan.ply --output classified.e57 --device cuda
    python run_pipeline.py --input scan.e57 --output classified.e57 --no-mep
"""

from __future__ import annotations

import argparse
import sys

from indoor_segmentation.config import PipelineConfig
from indoor_segmentation.pipeline import run_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Segment and classify an indoor point cloud using multi-view 2D semantics."
    )
    parser.add_argument(
        "--input", required=True, help="Path to input .e57 or .ply file"
    )
    parser.add_argument(
        "--output", required=True, help="Path for output classified .e57 file"
    )
    parser.add_argument(
        "--device",
        default="mps",
        choices=["cuda", "mps", "cpu"],
        help="Torch device for segmentation models (default: mps)",
    )
    parser.add_argument(
        "--chunk-size",
        type=float,
        default=20.0,
        help="Spatial chunk size in metres (default: 20)",
    )
    parser.add_argument(
        "--camera-spacing",
        type=float,
        default=1.5,
        help="Grid spacing between virtual cameras in metres (default: 1.5)",
    )
    parser.add_argument(
        "--render-width",
        type=int,
        default=1024,
        help="Rendered image width in pixels (default: 1024)",
    )
    parser.add_argument(
        "--render-height",
        type=int,
        default=768,
        help="Rendered image height in pixels (default: 768)",
    )
    parser.add_argument(
        "--no-mep",
        action="store_true",
        help="Disable MEP detection (Grounding DINO + SAM)",
    )
    parser.add_argument(
        "--seg-model",
        default="shi-labs/oneformer_ade20k_swin_large",
        help="HuggingFace model ID for semantic segmentation",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Segmentation batch size (default: 4)",
    )

    args = parser.parse_args()

    cfg = PipelineConfig(
        input_path=args.input,
        output_path=args.output,
        seg_device=args.device,
        chunk_size_meters=args.chunk_size,
        camera_grid_spacing=args.camera_spacing,
        render_width=args.render_width,
        render_height=args.render_height,
        use_mep_model=not args.no_mep,
        seg_model_name=args.seg_model,
        seg_batch_size=args.batch_size,
    )

    run_pipeline(cfg)


if __name__ == "__main__":
    main()
