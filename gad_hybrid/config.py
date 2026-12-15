"""Configuration dataclasses for the `gad_hybrid` GAD-to-CAD pipeline."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class HybridConfig:
    """End-to-end configuration with auto-discovered Colab/local repo paths."""

    # External research repo roots (Colab default: /content/gad_prod/repos)
    repos_root: str = field(default_factory=lambda: os.environ.get("GAD_REPOS_ROOT", "/content/gad_prod/repos"))
    involution_dir: Optional[str] = None
    deepsketch_dir: Optional[str] = None
    deeplsd_dir: Optional[str] = None

    # Device & precision
    device: str = "cuda"
    use_fp16: bool = True

    # Tiling (native 1:1 resolution — NEVER downscale structural steelwork!)
    tile_size: int = 512
    tile_overlap: int = 96
    tile_margin: int = 24
    # If an input crop is <= max_single_pass_dim on clean scans, optional single-pass or tiled
    max_involution_single_dim: int = 640

    # Stage 0 quality routing thresholds
    force_track: Optional[str] = None  # None (auto), "clean_involution", or "degraded_udf_hybrid"
    yellowing_thresh: float = 10.0
    bg_median_faded_thresh: float = 236.0
    bg_noise_std_thresh: float = 4.2

    # Stage 1 OCR & VLM options
    ocr_engine: str = "rapidocr"  # "rapidocr" (PP-OCRv4), "easyocr", or "both"
    enable_vlm_reader: bool = False  # Optional GLM-OCR / Qwen3-VL endpoint for notes & title blocks
    vlm_endpoint_url: str = field(default_factory=lambda: os.environ.get("GAD_VLM_URL", "http://127.0.0.1:18001/v1"))
    vlm_model_name: str = field(default_factory=lambda: os.environ.get("GAD_VLM_MODEL", "Qwen/Qwen3-VL-4B-Instruct"))
    detect_arrowheads: bool = True

    # Stage 2 Track B mode for aged/yellowed scans
    track_b_mode: str = "udf_ndc"  # "udf_ndc" (DeepSketch UDF+NDC direct) or "udf_to_involution"

    # Stage 4 CAD Primitive Fitting & Constraint Solver parameters
    corner_split_deg: float = 24.0
    line_max_perp_px: float = 1.45
    line_rms_perp_px: float = 0.65
    arc_min_radius_px: float = 5.0
    arc_max_radius_px: float = 450.0
    arc_max_err_px: float = 1.35
    arc_min_sweep_deg: float = 28.0
    ortho_snap_deg: float = 1.6
    dominant_angle_snap_deg: float = 1.2
    collinear_angle_deg: float = 1.8
    collinear_perp_px: float = 1.5
    max_micro_gap_px: float = 5.5
    max_crossing_gap_px: float = 15.0
    max_dropout_gap_px: float = 20.0
    max_text_bridge_gap_px: float = 150.0
    vertex_cluster_px: float = 3.5
    t_junction_extend_px: float = 6.0
    overshoot_trim_px: float = 3.5
    min_line_len_px: float = 6.0
    white_valley_thresh: float = 0.14
    uncertain_conf_thresh: float = 0.30

    # Stage 5 DXF export & QC
    dxf_version: str = "R2010"
    calibrate_mm_scale: bool = True
    render_qc_boards: bool = True
    export_html_viewer: bool = True

    def __post_init__(self) -> None:
        if self.involution_dir is None:
            self.involution_dir = os.path.join(self.repos_root, "Involution")
        if self.deepsketch_dir is None:
            self.deepsketch_dir = os.path.join(self.repos_root, "DeepSketch")
        if self.deeplsd_dir is None:
            self.deeplsd_dir = os.path.join(self.repos_root, "DeepLSD")
