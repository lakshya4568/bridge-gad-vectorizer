"""Unit tests for the `gad_hybrid` pipeline stages (CPU-runnable, zero external weights required)."""

from __future__ import annotations

import os
import tempfile

import cv2
import numpy as np
import pytest

from gad_hybrid.config import HybridConfig
from gad_hybrid.dxf_viewer import (
    audit_dxf_topology_and_accuracy,
    export_interactive_html_dxf_viewer,
    parse_dxf_for_viewer,
    render_coordinated_qc_board,
)
from gad_hybrid.stage0_layout_router import profile_scan_quality
from gad_hybrid.stage1_photometric_ocr import (
    OcrTextItem,
    Stage1Result,
    compute_local_ink_field,
    erase_text_glyphs_cc_safe,
    separate_colored_markups,
)
from gad_hybrid.stage2_dual_vectorizer import Stage2Result, TileVectorOutput, build_tile_grid
from gad_hybrid.stage3_tile_stitcher import run_stage3_stitch
from gad_hybrid.stage4_cad_solver import CadLine, run_stage4_cad_solver
from gad_hybrid.stage5_dxf_exporter import export_and_verify_dxf


def test_stage0_routes_clean_vs_yellowed_linen_scans():
    cfg = HybridConfig()
    # Clean crisp white CAD drawing
    clean = np.full((512, 512, 3), 255, dtype=np.uint8)
    cv2.line(clean, (40, 200), (470, 200), (20, 20, 20), 2)
    prof_clean = profile_scan_quality(clean, cfg)
    assert prof_clean.recommended_track == "clean_involution"

    # Aged yellowed linen-weave scan (BGR: low B, high R, vertical weave noise)
    rng = np.random.default_rng(42)
    aged = np.zeros((512, 512, 3), dtype=np.uint8)
    aged[:, :, 0] = 185  # B
    aged[:, :, 1] = 205  # G
    aged[:, :, 2] = 222  # R -> yellowing R-B = 37
    noise = rng.normal(0, 7.5, size=(512, 512, 1))
    aged = np.clip(aged.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    cv2.line(aged, (40, 200), (470, 200), (110, 120, 130), 2)
    prof_aged = profile_scan_quality(aged, cfg)
    assert prof_aged.recommended_track == "degraded_udf_hybrid"


def test_stage1_red_markup_and_cc_safe_text_erasure():
    cfg = HybridConfig()
    img = np.full((300, 400, 3), 255, dtype=np.uint8)
    # Long horizontal structural beam passing through text region
    cv2.line(img, (20, 150), (380, 150), (15, 15, 15), 2)
    # Red handwritten revision mark
    cv2.line(img, (30, 40), (160, 45), (30, 30, 220), 3)
    # Text label above beam
    cv2.putText(img, "U1", (170, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (15, 15, 15), 2)

    prof = profile_scan_quality(img, cfg)
    gray0 = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, bg = compute_local_ink_field(gray0, prof)
    no_red, rev_pls, red_px = separate_colored_markups(img, bg)
    assert red_px > 200
    assert len(rev_pls) >= 1
    assert no_red[42, 90] > 240  # Red ink cleanly removed!

    q_hat, _ = compute_local_ink_field(no_red, prof)
    ocr_item = OcrTextItem("U1", (165.0, 95.0, 220.0, 132.0), 0.0, 0.95, 30.0)
    clean, masks, erased_px = erase_text_glyphs_cc_safe(no_red, bg, q_hat, [ocr_item])
    assert erased_px > 40
    assert len(masks) == 1
    # Structural beam MUST remain intact!
    assert int((clean[149:152, 165:220] < 100).sum()) > 50


def test_stage3_cross_tile_seamless_stitching():
    tiles = build_tile_grid(512, 928, tile_size=512, overlap=96)
    assert len(tiles) == 2
    # Simulate a horizontal steel girder at y=250 spanning BOTH tiles seamlessly!
    pl0 = np.array([[20.0, 250.0], [500.0, 250.2]], dtype=np.float32)
    pl1 = np.array([[420.0, 250.1], [900.0, 250.0]], dtype=np.float32)
    s2 = Stage2Result(
        track_used="clean_involution",
        tile_outputs=[
            TileVectorOutput(tiles[0], [pl0], 0.1),
            TileVectorOutput(tiles[1], [pl1], 0.1),
        ],
        deeplsd_df=None,
        deeplsd_af=None,
        sheet_skew_deg=0.0,
        dominant_angles_deg=[],
    )
    stitched, stats = run_stage3_stitch(s2)
    assert stats["seam_welds"] == 1
    assert len(stitched) == 1
    assert stitched[0][0, 0] <= 25.0 and stitched[0][-1, 0] >= 895.0


def test_stage4_text_bridge_parallel_guard_junction_lock_and_dxf_roundtrip():
    cfg = HybridConfig()
    H, W = 320, 480
    raw = np.full((H, W, 3), 255, dtype=np.uint8)
    # 1. Horizontal top girder interrupted by a 40-px OCR text box!
    cv2.line(raw, (40, 80), (200, 80), (15, 15, 15), 2)
    cv2.line(raw, (240, 80), (420, 80), (15, 15, 15), 2)
    # 2. Two closely spaced 3-px parallel vertical web lines (MUST NOT MERGE!)
    cv2.line(raw, (120, 80), (120, 260), (15, 15, 15), 1)
    cv2.line(raw, (124, 80), (124, 260), (15, 15, 15), 1)
    # 3. Bottom beam with a 3-px near-miss T-junction gap at x=120
    cv2.line(raw, (123, 260), (420, 260), (15, 15, 15), 2)
    # 4. Right vertical column
    cv2.line(raw, (420, 80), (420, 258), (15, 15, 15), 2)

    gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
    prof = profile_scan_quality(raw, cfg)
    q_hat, _ = compute_local_ink_field(gray, prof)

    s1 = Stage1Result(
        raw_gray=gray,
        clean_for_vector=gray,
        local_ink_field=q_hat,
        ocr_items=[OcrTextItem("GUSSET", (198.0, 68.0, 244.0, 92.0), 0.0, 0.92, 18.0)],
        text_bridge_masks=[(196.0, 66.0, 246.0, 94.0)],
    )
    s2 = Stage2Result("clean_involution", [], None, None, 0.0, [])

    polylines = [
        np.array([[40, 80.3], [200, 79.8]], dtype=np.float32),
        np.array([[240, 80.1], [420, 80.0]], dtype=np.float32),
        np.array([[120, 80.0], [120, 260.0]], dtype=np.float32),
        np.array([[124, 80.0], [124, 260.0]], dtype=np.float32),
        np.array([[123, 260.0], [420, 260.0]], dtype=np.float32),
        np.array([[420, 80.0], [420, 258.0]], dtype=np.float32),
    ]

    s4 = run_stage4_cad_solver(polylines, s1, s2, cfg)
    # Top girder MUST have bridged across text box into ONE single ~380-px horizontal line!
    top_beams = [ln for ln in s4.lines if abs(ln.y1 - 80.0) < 2.0 and abs(ln.y2 - 80.0) < 2.0 and ln.length > 350.0]
    assert len(top_beams) == 1, f"Expected bridged top girder, got {s4.lines}"
    # Both 4-px-apart parallel vertical web lines MUST stay distinct!
    web_lines = [ln for ln in s4.lines if abs(ln.x1 - ln.x2) < 1.0 and 118.0 <= ln.x1 <= 126.0 and ln.length > 150.0]
    assert len(web_lines) == 2, f"Parallel 4px web lines wrongly merged! Got {web_lines}"

    with tempfile.TemporaryDirectory() as td:
        dxf_p = os.path.join(td, "test.dxf")
        s5 = export_and_verify_dxf(s1, s4, dxf_p, cfg)
        assert s5.audit_errors == 0
        assert s5.roundtrip_max_err < 1e-5

        parsed = parse_dxf_for_viewer(dxf_p, W, H)
        audit = audit_dxf_topology_and_accuracy(parsed, (q_hat > 0.2).astype(np.uint8))
        assert audit["audit_errors"] == 0
        # 5 lines = 10 endpoints; 8 locked + 2 true free ends ((40,80) left overhang & (120,260) outer web foot) = 20%
        assert audit["dangling_interior_pct"] <= 20.5

        qc_png = os.path.join(td, "qc.png")
        html_p = os.path.join(td, "viewer.html")
        render_coordinated_qc_board(dxf_p, raw, qc_png, (q_hat > 0.2).astype(np.uint8))
        export_interactive_html_dxf_viewer(dxf_p, raw, html_p)
        assert os.path.getsize(qc_png) > 10_000
        assert os.path.getsize(html_p) > 4_000
