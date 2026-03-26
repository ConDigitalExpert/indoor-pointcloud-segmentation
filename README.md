# Indoor Point Cloud Segmentation & Classification

Semantic segmentation and classification of indoor laser scan point clouds using multi-view 2D-to-3D label transfer.

## What It Does

Takes an RGB point cloud from a BLK ARC laser scanner (or any scanner producing `.e57`/`.ply` files) and classifies every point into one of 22 categories:

| Category | Labels |
|----------|--------|
| **Structural** | wall, floor, ceiling, column, beam |
| **Openings** | door, window |
| **MEP** | pipe, duct, conduit, electrical fixture |
| **Furniture** | table, chair, desk, shelving, cabinet |
| **Fixtures** | light fixture, outlet, switch |
| **Remove** | person, noise |

## How It Works

Since there are no separate images (only the coloured point cloud), the pipeline:

1. **Chunks** the point cloud into spatial tiles (handles 50M–500M+ points)
2. **Places virtual cameras** inside the scan (free-space detection via occupancy grid)
3. **Renders synthetic RGB + depth images** via point splatting
4. **Runs 2D semantic segmentation** (OneFormer on ADE20K for structural/furniture)
5. **Detects MEP elements** (Grounding DINO + SAM with text prompts for pipes, ducts, etc.)
6. **Back-projects** 2D labels onto 3D points with depth-based occlusion checking
7. **Fuses labels** via multi-view weighted voting
8. **Post-processes** with KNN smoothing, island removal, and geometric heuristics
9. **Exports** classified `.e57` with a classification sidecar CSV

## Quick Start

```bash
pip install -r requirements.txt

# CLI
python run_pipeline.py --input scan.e57 --output classified.e57 --device mps

# With options
python run_pipeline.py \
    --input scan.e57 \
    --output classified.e57 \
    --device cuda \
    --chunk-size 20 \
    --camera-spacing 1.5 \
    --batch-size 4
```

Or use the Jupyter notebook: `run_pipeline.ipynb`

## Input

- `.e57` or `.ply` file with XYZ + RGB (convert `.b2g` via CloudCompare first)

## Output

- `classified.e57` — point cloud with RGB + intensity (confidence)
- `classified.classification.csv` — sidecar with per-point label ID, name, confidence

## Configuration

Key parameters in `PipelineConfig`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `chunk_size_meters` | 20 | Spatial tile size |
| `camera_grid_spacing` | 1.5 | Metres between virtual cameras |
| `camera_height_offsets` | [1.0, 1.6, 2.2] | Camera heights above floor |
| `num_yaw_directions` | 8 | Views per camera position |
| `render_width/height` | 1024×768 | Rendered image resolution |
| `seg_device` | mps | torch device (mps/cuda/cpu) |
| `use_mep_model` | True | Enable pipe/duct detection |

## Requirements

- Python 3.10+
- GPU recommended (Apple Silicon MPS or NVIDIA CUDA)
- ~16GB RAM for scans up to 50M points; memory-mapped voting for larger scans

## Project Structure

```
indoor_segmentation/
    config.py              # All settings and hyperparameters
    io_utils.py            # Read .e57/.ply, write classified .e57
    class_mapping.py       # ADE20K → user label mapping
    chunking.py            # Spatial tiling for large clouds
    camera_placement.py    # Virtual camera placement in free space
    renderer.py            # Point splatting RGB + depth rendering
    segmentation.py        # OneFormer + Grounding DINO/SAM
    backprojection.py      # 2D labels → 3D points
    label_fusion.py        # Multi-view vote accumulation
    postprocessing.py      # Spatial smoothing and cleanup
    pipeline.py            # End-to-end orchestrator
run_pipeline.py            # CLI entry point
run_pipeline.ipynb         # Notebook entry point
```
