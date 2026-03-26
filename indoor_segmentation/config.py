"""Central configuration for the indoor segmentation pipeline."""

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class PipelineConfig:
    # ---- I/O ----
    input_path: str = ""
    output_path: str = ""

    # ---- Chunking ----
    chunk_size_meters: float = 20.0
    chunk_overlap_meters: float = 2.0
    max_points_per_chunk: int = 15_000_000

    # ---- Camera placement ----
    camera_grid_spacing: float = 1.5  # metres between virtual cameras
    camera_height_offsets: List[float] = field(
        default_factory=lambda: [1.0, 1.6, 2.2]
    )
    min_distance_to_surface: float = 0.3  # reject cameras closer than this
    floor_detect_percentile: float = 0.10  # bottom 10 % of Z for floor

    # ---- Rendering ----
    render_width: int = 1024
    render_height: int = 768
    render_fov_deg: float = 60.0
    num_yaw_directions: int = 8
    splat_radius: float = 0.02  # metres – radius of each point splat
    render_blur_sigma: float = 1.0  # Gaussian blur to smooth splat artefacts

    # ---- Segmentation ----
    seg_model_name: str = "shi-labs/oneformer_ade20k_swin_large"
    seg_batch_size: int = 4
    seg_device: str = "mps"  # "cuda" for NVIDIA, "mps" for Apple Silicon, "cpu"

    # ---- MEP detection (Grounding DINO + SAM) ----
    use_mep_model: bool = True
    gdino_model: str = "IDEA-Research/grounding-dino-base"
    sam_checkpoint: str = "facebook/sam-vit-huge"
    mep_prompts: List[str] = field(
        default_factory=lambda: [
            "pipe",
            "duct",
            "conduit",
            "electrical outlet",
            "light switch",
            "cable tray",
            "sprinkler head",
        ]
    )
    mep_box_threshold: float = 0.25
    mep_text_threshold: float = 0.20

    # ---- Back-projection ----
    depth_tolerance: float = 0.05  # metres
    min_vote_count: int = 2

    # ---- Post-processing ----
    spatial_smoothing_k: int = 20
    smoothing_confidence_threshold: float = 0.8
    smoothing_majority_ratio: float = 0.6
    island_min_points: int = 500
    island_dbscan_eps: float = 0.15
    island_dbscan_min_samples: int = 20

    # ---- Memory ----
    use_memmap: bool = True  # memory-map the vote array for large clouds
    memmap_dir: Optional[str] = None  # defaults to a temp directory
