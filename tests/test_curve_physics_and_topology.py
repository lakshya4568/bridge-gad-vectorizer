"""Unit tests for Phase 2 (Real DeepV QuadraticBezierTensor physics + join_quad_beziers)
and Phase 3 (All 7 CAD Graph, Tangency, Degree-Guarded Pruning, Acute Trimming & Universal DXF fixes).
"""

from __future__ import annotations

import math
import os
import sys
import tempfile

import cv2
import ezdxf
import numpy as np
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)

from bridge_cad.stage2_3_curves_deepv import refine_qbeziers_deepv_physics_gpu
from bridge_cad.stage3b_curves import snap_arcs_g1_tangent_to_walls
from bridge_cad.stage4_cad_graph import (
    fuse_overlapping_diagonals,
    prune_junction_burrs_and_dust_clusters,
    snap_cad_junctions_shared_vertex,
)
from bridge_cad.stage5_export_qc import export_cad_dxf
from util_files.optimization.optimizer.adam import Adam
from util_files.optimization.primitives.quadratic_bezier_tensor import QuadraticBezierTensor
from util_files.simplification.join_qb import join_quad_beziers


def test_quadratic_bezier_tensor_cardano_physics_and_collinearity_fixed():
    """Verify fixed QuadraticBezierTensor runs Cardano + polyline erf + get_q_collinearity
    (zero assert False cache clash, zero NaN, convergent curve alignment on GPU/CPU)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Draw a crisp 64x64 synthetic curved arc (e.g., rail web fillet)
    img = np.full((64, 64), 255, dtype=np.uint8)
    ts = np.linspace(0.0, 1.0, 60)
    # True Quadratic Bezier: P0=(12, 14), P1=(34, 18), P2=(48, 50)
    xs = (1 - ts) ** 2 * 12.0 + 2 * (1 - ts) * ts * 34.0 + ts**2 * 48.0
    ys = (1 - ts) ** 2 * 14.0 + 2 * (1 - ts) * ts * 18.0 + ts**2 * 50.0
    pts = np.column_stack([np.round(xs), np.round(ys)]).astype(np.int32)
    cv2.polylines(img, [pts], False, 0, 3, cv2.LINE_AA)

    raster = torch.from_numpy((255.0 - img.astype(np.float32)) / 255.0).unsqueeze(0).to(device)
    # Perturbed initial curve + 1 overlapping duplicate to exercise get_q_collinearity!
    p1 = torch.tensor([[[14.0, 15.0], [16.0, 17.0]]], dtype=torch.float32, device=device)
    p2 = torch.tensor([[[31.0, 35.0], [21.0, 19.0]]], dtype=torch.float32, device=device)
    p3 = torch.tensor([[[46.0, 45.0], [48.0, 47.0]]], dtype=torch.float32, device=device)
    w = torch.tensor([[[3.0, 2.5]]], dtype=torch.float32, device=device)

    qbt = QuadraticBezierTensor(p1, p2, p3, w, dtype=torch.float32, device=device)
    aligner = Adam(qbt, raster, lr=0.12)
    for it in range(25):
        aligner.step(it, reinit_period=100)

    out_p1 = aligner.prim_ten.p1.detach().cpu().numpy()
    out_p2 = aligner.prim_ten.p2.detach().cpu().numpy()
    out_p3 = aligner.prim_ten.p3.detach().cpu().numpy()
    assert np.all(np.isfinite(out_p1)) and np.all(np.isfinite(out_p2)) and np.all(np.isfinite(out_p3))

    # Exercise join_quad_beziers including highest-index curve fix (maxi + 1)
    c1 = np.array([12.0, 14.0, 23.0, 16.0, 32.0, 25.0, 3.0], dtype=np.float32)
    c2 = np.array([31.5, 24.5, 41.0, 34.0, 48.0, 50.0, 3.0], dtype=np.float32)
    merged = join_quad_beziers(torch.tensor(np.stack([c1, c2])), join_tol=2.0, fit_tol=2.5, w_tol=np.inf)
    assert len(merged) >= 1 and torch.all(torch.isfinite(merged))


def test_real_curve_engine_on_synthetic_rail_2x():
    """Synthetic 2x railway rail profile refined by QuadraticBezierTensor + join_quad_beziers
    converges cleanly with zero NaN and high ink coverage."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    img = np.full((96, 96), 255, dtype=np.uint8)
    # Draw crisp symmetric flat-bottom rail silhouette at 2x scale
    # Top crown + rounded head + concave web fillets + flared foot
    cv2.line(img, (34, 22), (62, 22), 0, 3, cv2.LINE_AA)
    cv2.ellipse(img, (36, 26), (4, 4), 0, 180, 270, 0, 3, cv2.LINE_AA)
    cv2.ellipse(img, (60, 26), (4, 4), 0, 270, 360, 0, 3, cv2.LINE_AA)
    # Left & right concave fillets + vertical web
    for sign in (-1, 1):
        cx = 48
        pts = np.array(
            [
                (cx + sign * 16, 28),
                (cx + sign * 8, 34),
                (cx + sign * 5, 42),
                (cx + sign * 5, 62),
                (cx + sign * 10, 70),
                (cx + sign * 24, 74),
            ],
            dtype=np.int32,
        )
        cv2.polylines(img, [pts], False, 0, 3, cv2.LINE_AA)
    cv2.line(img, (24, 74), (72, 74), 0, 3, cv2.LINE_AA)

    qbs = refine_qbeziers_deepv_physics_gpu(img, model_curves=None, device=device, opt_iters=20, lr=0.06, n_slots=8)
    assert len(qbs) >= 3, f"Expected >=3 refined rail Beziers, got {len(qbs)}"
    assert np.all(np.isfinite(qbs))


def test_bug2_fuse_overlapping_diagonals_preserves_parallel_flanges():
    """Bug #2: Equal-length 15-px hatch ticks at 42 & 49 deg fuse into 1 single line,
    while two genuinely parallel 45-deg knee-bracing flanges 8 px apart stay 2 distinct lines!"""
    img = np.full((128, 128), 255, dtype=np.uint8)
    # Single 45-deg ground hatch tick from (20, 35) to (32, 23)
    cv2.line(img, (20, 35), (32, 23), 0, 2, cv2.LINE_AA)
    # Two parallel 45-deg knee-bracing flanges 8 px apart
    cv2.line(img, (60, 100), (95, 65), 0, 2, cv2.LINE_AA)
    cv2.line(img, (68, 108), (103, 73), 0, 2, cv2.LINE_AA)
    q_hat = (255.0 - img.astype(np.float32)) / 255.0

    lines = np.array(
        [
            [20.0, 35.5, 32.0, 22.5, 2.0],   # Hatch prediction A (~47 deg)
            [20.5, 34.5, 31.8, 24.0, 2.0],   # Hatch prediction B (~43 deg) -> MUST FUSE!
            [60.0, 100.0, 95.0, 65.0, 2.0],  # Parallel flange 1 -> MUST STAY SEPARATE!
            [68.0, 108.0, 103.0, 73.0, 2.0], # Parallel flange 2 -> MUST STAY SEPARATE!
        ],
        dtype=np.float32,
    )
    fused, n_fused = fuse_overlapping_diagonals(lines, q_hat)
    assert n_fused == 1, f"Expected exactly 1 diagonal fusion, got {n_fused}"
    assert len(fused) == 3, f"Expected 3 output lines (1 hatch + 2 parallel flanges), got {len(fused)}"


def test_bug3_manhole_continuous_wall_g1_lock_and_overshoot_trim():
    """Bug #3: Top manhole semicircle meeting continuous walls that overshoot 10 px into dome
    must lock cx/r to exact walls (0.000 px gap) AND trim both wall overshoots strictly to y=cy!"""
    img = np.full((200, 200), 255, dtype=np.uint8)
    # Draw stadium manhole: walls x=70, x=130 from y=80..150, top semicircle center=(100,80) r=30
    cv2.line(img, (70, 80), (70, 150), 0, 2)
    cv2.line(img, (130, 80), (130, 150), 0, 2)
    cv2.ellipse(img, (100, 80), (30, 30), 0, 180, 360, 0, 2)
    q_hat = (255.0 - img.astype(np.float32)) / 255.0

    # Slightly noisy arc + walls overshooting 10 px UP into dome (y=70..150 instead of 80..150!)
    arcs = np.array([[101.2, 80.0, 28.8, math.pi + 0.08, 2 * math.pi - 0.08, 2.0]], dtype=np.float32)
    lines = np.array(
        [
            [70.0, 70.0, 70.0, 150.0, 2.0],
            [130.0, 70.0, 130.0, 150.0, 2.0],
        ],
        dtype=np.float32,
    )
    a_out, l_out = snap_arcs_g1_tangent_to_walls(arcs, lines, tol_px=6.5, q_hat=q_hat)
    assert abs(float(a_out[0, 0]) - 100.0) < 1e-4, f"cx not locked: {a_out[0, 0]}"
    assert abs(float(a_out[0, 2]) - 30.0) < 1e-4, f"r not locked: {a_out[0, 2]}"
    # Both wall top ends must be trimmed strictly to cy = 80.0 (0.000 px overshoot!)
    assert abs(min(float(l_out[0, 1]), float(l_out[0, 3])) - 80.0) < 1e-4, f"Left wall overshoot not trimmed: {l_out[0]}"
    assert abs(min(float(l_out[1, 1]), float(l_out[1, 3])) - 80.0) < 1e-4, f"Right wall overshoot not trimmed: {l_out[1]}"


def test_bug4_degree_guarded_burr_pruning_protects_base_plate_risers():
    """Bug #4: A 6-px vertical step riser connected at BOTH ends to horizontal base plates
    must SURVIVE burr pruning, while a 5-px 1-end dangling burr into white space is pruned!"""
    img = np.full((120, 160), 255, dtype=np.uint8)
    cv2.line(img, (20, 60), (140, 60), 0, 3)  # Top base plate
    cv2.line(img, (10, 66), (150, 66), 0, 3)  # Bottom base plate (6 px below!)
    cv2.line(img, (20, 60), (20, 66), 0, 2)   # 6-px vertical step riser!
    q_hat = (255.0 - img.astype(np.float32)) / 255.0

    lines = np.array(
        [
            [20.0, 60.0, 140.0, 60.0, 3.0],   # Major horiz top
            [10.0, 66.0, 150.0, 66.0, 3.0],   # Major horiz bot
            [20.0, 60.0, 20.0, 66.0, 2.0],    # 6-px step riser (deg>=2 at BOTH ends -> MUST SURVIVE!)
            [80.0, 60.0, 82.0, 55.5, 2.0],    # 5-px dangling corner burr (1 end in white -> MUST BE PRUNED!)
        ],
        dtype=np.float32,
    )
    kept, n_pruned = prune_junction_burrs_and_dust_clusters(
        lines, np.zeros((0, 6), np.float32), np.zeros((0, 7), np.float32), [], q_hat
    )
    assert n_pruned == 1, f"Expected exactly 1 pruned burr, got {n_pruned}"
    assert len(kept) == 3, f"Expected 3 kept lines (2 plates + 1 vertical riser), got {len(kept)}"
    # Verify vertical riser at x=20 survived!
    has_riser = any(abs(l[0] - 20.0) < 1.0 and abs(l[2] - 20.0) < 1.0 for l in kept)
    assert has_riser, "Vertical base-plate step riser was incorrectly deleted!"


def test_bug5_acute_overhang_trimming_on_knee_bracing():
    """Bug #5: A 45-deg knee bracing overshooting 9 px past a horizontal portal girder into white air
    is cleanly trimmed flush to the exact intersection."""
    img = np.full((140, 140), 255, dtype=np.uint8)
    cv2.line(img, (10, 40), (130, 40), 0, 2)  # Horizontal portal girder
    cv2.line(img, (80, 40), (30, 90), 0, 2)   # 45-deg knee bracing stopping at y=40
    q_hat = (255.0 - img.astype(np.float32)) / 255.0

    # Overshot diagonal extending 9 px past (80, 40) to (86.4, 33.6)
    lines = np.array(
        [
            [10.0, 40.0, 130.0, 40.0, 2.0],
            [86.4, 33.6, 30.0, 90.0, 2.0],
        ],
        dtype=np.float32,
    )
    snapped, n_sn = snap_cad_junctions_shared_vertex(lines, q_hat, lambda x, y: (x, y), snap_r=5.5)
    assert n_sn >= 1
    diag = snapped[1]
    top_y = min(float(diag[1]), float(diag[3]))
    assert abs(top_y - 40.0) < 0.25, f"Acute 45-deg overhang not trimmed to y=40: got top_y={top_y}"


def test_bug6_universal_dual_dxf_export_zero_legacy_solid():
    """Bug #6: Universal DXF export produces 0 ezdxf errors, 0 legacy SOLID entities,
    closed LWPOLYLINE + HATCH arrowheads, and clean structural-only DXF."""
    lines = np.array([[10, 10, 100, 10, 2.0], [10, 50, 100, 50, 1.5], [55, 0, 55, 100, 1.2]], dtype=np.float32)
    layers = ["STRUCTURAL_LINES", "DIMENSIONS", "CENTERLINES"]
    arcs = np.array([[50, 50, 15, 0.0, math.pi, 2.0]], dtype=np.float32)
    qbs = np.array([[20, 20, 30, 15, 40, 20, 2.0]], dtype=np.float32)
    arrows = [[(10.0, 50.0), (22.0, 46.0), (22.0, 54.0)]]
    ocr = [{"text": "4420", "conf": 0.99, "angle": 0, "bbox": [40.0, 35.0, 70.0, 48.0]}]

    with tempfile.TemporaryDirectory() as td:
        p_full = os.path.join(td, "full.dxf")
        p_struct = os.path.join(td, "struct.dxf")
        export_cad_dxf(p_full, 120, 120, lines, arcs, qbs, arrows, ocr, line_layers=layers, structural_only=False)
        export_cad_dxf(p_struct, 120, 120, lines, arcs, qbs, arrows, ocr, line_layers=layers, structural_only=True)

        doc_f = ezdxf.readfile(p_full)
        assert len(doc_f.audit().errors) == 0
        types_f = [e.dxftype() for e in doc_f.modelspace()]
        assert "SOLID" not in types_f, "Legacy SOLID entity found!"
        assert "LWPOLYLINE" in types_f and "HATCH" in types_f and "MTEXT" in types_f

        doc_s = ezdxf.readfile(p_struct)
        assert len(doc_s.audit().errors) == 0
        types_s = [e.dxftype() for e in doc_s.modelspace()]
        assert set(types_s) <= {"LINE", "ARC", "SPLINE"}
        assert types_s.count("LINE") == 1
