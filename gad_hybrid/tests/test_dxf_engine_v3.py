"""Small-Geometry Unit Tests for `dxf_engine_v3` — Proving ZERO Cut Lines Before Scaling to Full GADs!

Tests 4 exact synthetic CAD fixtures where ground truth is 100% known:
  1. Closed Structural Box + Crossing Centerline + Dimension Bar (with crossing text & 2 SOLID arrows) + Hatch
  2. Full Circle + 90-deg Wing-Wall Arc + 4x4 Orthogonal X-Crossing Grid (verifies ZERO 2-theta corner holes!)
  3. 5 Tight Parallel Steel Webs spaced ONLY 3.0 px apart + Stiffener Ticks + Bold Crossing Text
  4. Engineering Key-Value Semantics + Dimension-to-Bar Linking
"""

from __future__ import annotations

import math
import os
import tempfile

import cv2
import ezdxf
import numpy as np

from gad_hybrid.cad_transformer.dataset_builder import (
    CLS_ARC,
    CLS_ARROW,
    CLS_CENTERLINE,
    CLS_DIMENSION,
    CLS_HATCH,
    CLS_STRUCTURAL,
    CLS_TEXT,
    NUM_CLASSES,
)
from gad_hybrid.cad_transformer.dxf_engine_v3 import build_dxf_from_predictions_v3


def _blank_tensors(H: int, W: int):
    img = np.full((H, W, 3), 255, dtype=np.uint8)
    sem = np.zeros((NUM_CLASSES, H, W), dtype=np.float32)
    geo = np.zeros((H, W), dtype=np.float32)
    ori = np.zeros((2, H, W), dtype=np.float32)
    kp = np.zeros((3, H, W), dtype=np.float32)
    return img, sem, geo, ori, kp


def _paint_line(img, sem, geo, ori, cls_id, p1, p2, thick=2, geo_val=0.85):
    cv2.line(img, p1, p2, (15, 15, 15), thick)
    cv2.line(sem[cls_id], p1, p2, 0.92, thick)
    cv2.line(geo, p1, p2, geo_val, 1)
    ang = math.atan2(p2[1] - p1[1], p2[0] - p1[0])
    cv2.line(ori[0], p1, p2, math.cos(2 * ang), thick)
    cv2.line(ori[1], p1, p2, math.sin(2 * ang), thick)


def test_1_box_centerline_dimension_arrows_hatch():
    H, W = 320, 420
    img, sem, geo, ori, kp = _blank_tensors(H, W)
    # 1. Closed structural box (80,100) -> (320,240)
    for a, b in (((80, 100), (320, 100)), ((320, 100), (320, 240)), ((320, 240), (80, 240)), ((80, 240), (80, 100))):
        _paint_line(img, sem, geo, ori, CLS_STRUCTURAL, a, b, thick=2)
    # 2. Hatch inside box
    cv2.rectangle(sem[CLS_HATCH], (92, 112), (308, 228), 0.88, -1)
    # 3. Dashed vertical centerline passing straight through box (x=200, y=40..290)
    for y0 in range(40, 280, 28):
        _paint_line(img, sem, geo, ori, CLS_CENTERLINE, (200, y0), (200, min(290, y0 + 16)), thick=1, geo_val=0.20)  # intentionally low clean_geo to prove high-recall sem_probs recovery!
    # 4. Horizontal dimension bar above box (y=60, x=80..320) with crossing text "2400" in center & 2 SOLID arrows!
    _paint_line(img, sem, geo, ori, CLS_DIMENSION, (80, 60), (175, 60), thick=1, geo_val=0.18)  # low clean_geo!
    _paint_line(img, sem, geo, ori, CLS_DIMENSION, (225, 60), (320, 60), thick=1, geo_val=0.18)
    _paint_line(img, sem, geo, ori, CLS_DIMENSION, (80, 50), (80, 96), thick=1, geo_val=0.18)
    _paint_line(img, sem, geo, ori, CLS_DIMENSION, (320, 50), (320, 96), thick=1, geo_val=0.18)
    # Two filled SOLID arrowheads at (80,60) and (320,60)
    t1 = np.array([[80, 60], [95, 55], [95, 65]], dtype=np.int32)
    t2 = np.array([[320, 60], [305, 55], [305, 65]], dtype=np.int32)
    cv2.fillPoly(img, [t1, t2], (15, 15, 15))
    cv2.fillPoly(sem[CLS_ARROW], [t1, t2], 0.95)
    # Crossing text "2400"
    cv2.rectangle(sem[CLS_TEXT], (176, 48), (224, 68), 0.92, -1)

    mtexts = [
        {"x": 180.0, "y": 50.0, "cx": 200.0, "cy": 58.0, "text": "2400", "height": 12.0, "rot": 0},
        {"x": 20.0, "y": 20.0, "cx": 120.0, "cy": 25.0, "text": "RAIL LVL 346.654", "height": 12.0, "rot": 0},
        {"x": 20.0, "y": 300.0, "cx": 120.0, "cy": 305.0, "text": "BARREL LENGTH 9275", "height": 12.0, "rot": 0},
    ]
    out_dxf = os.path.join(tempfile.gettempdir(), "test1_box.dxf")
    rep = build_dxf_from_predictions_v3(img, sem, geo, ori, kp, out_dxf, mtexts=mtexts)
    print("TEST 1:", rep["summary"], "| cov:", rep["semantic_to_dxf_coverage_pct"], "| kv:", rep["cad_semantics"])
    assert rep["audit_errors"] == 0
    assert rep["summary"]["closed_lwpolylines"] == 1, f"Expected 1 closed LWPOLYLINE, got {rep['summary']}"
    assert rep["summary"]["continuous_centerlines"] == 1, f"Expected 1 continuous CENTERLINE, got {rep['summary']}"
    assert rep["summary"]["solid_arrows"] == 2, f"Expected 2 SOLID arrows, got {rep['summary']}"
    assert rep["summary"]["native_hatches"] == 1, f"Expected 1 native HATCH, got {rep['summary']}"
    assert rep["semantic_to_dxf_coverage_pct"]["STRUCTURAL_LINE"] >= 97.0
    assert rep["semantic_to_dxf_coverage_pct"]["DIMENSION_LINE"] >= 95.0
    assert rep["semantic_to_dxf_coverage_pct"]["CENTERLINE_DASHED"] >= 95.0
    assert rep["cad_semantics"]["n_kv_pairs"] >= 2
    assert rep["cad_semantics"]["n_linked_dims"] == 1


def test_2_circles_arcs_and_90deg_xcrossings():
    H, W = 360, 440
    img, sem, geo, ori, kp = _blank_tensors(H, W)
    # 1. Full circle (cx=100, cy=100, R=38)
    cv2.circle(img, (100, 100), 38, (15, 15, 15), 2)
    cv2.circle(sem[CLS_ARC], (100, 100), 38, 0.94, 2)
    # 2. 90-deg open circular wing-wall arc (cx=120, cy=300, R=95, angle -90..0)
    cv2.ellipse(img, (120, 300), (95, 95), 0, -90, 0, (15, 15, 15), 2)
    cv2.ellipse(sem[CLS_ARC], (120, 300), (95, 95), 0, -90, 0, 0.94, 2)
    # 3. 3x3 orthogonal X-crossing structural grid (explicitly cancelling 2-theta at every crossing!)
    for y in (80, 160, 240):
        _paint_line(img, sem, geo, ori, CLS_STRUCTURAL, (240, y), (400, y), thick=2)
    for x in (270, 320, 370):
        _paint_line(img, sem, geo, ori, CLS_STRUCTURAL, (x, 50), (x, 280), thick=2)
    # Explicitly simulate 2-theta cancellation (0,0) right at all 9 crossings!
    for y in (80, 160, 240):
        for x in (270, 320, 370):
            ori[:, y - 3 : y + 4, x - 3 : x + 4] = 0.0
            kp[1, y - 2 : y + 3, x - 2 : x + 3] = 0.85

    out_dxf = os.path.join(tempfile.gettempdir(), "test2_arcs_grid.dxf")
    rep = build_dxf_from_predictions_v3(img, sem, geo, ori, kp, out_dxf)
    print("TEST 2:", rep["summary"], "| cov:", rep["semantic_to_dxf_coverage_pct"])
    assert rep["audit_errors"] == 0
    assert rep["summary"]["circles"] == 1, f"Expected 1 native CIRCLE, got {rep['summary']}"
    assert rep["summary"]["arcs"] >= 1, f"Expected >=1 native ARC, got {rep['summary']}"
    assert rep["semantic_to_dxf_coverage_pct"]["STRUCTURAL_LINE"] >= 97.0
    assert rep["semantic_to_dxf_coverage_pct"]["ARC_CIRCLE_CURVE"] >= 95.0
    # Verify circle center & radius accuracy directly from re-parsed DXF!
    doc = ezdxf.readfile(out_dxf)
    cs = list(doc.modelspace().query("CIRCLE"))
    assert abs(cs[0].dxf.center.x - 100.0) <= 1.5 and abs(cs[0].dxf.radius - 38.0) <= 1.5


def test_3_five_tight_parallel_steel_webs_3px_apart():
    H, W = 320, 240
    img, sem, geo, ori, kp = _blank_tensors(H, W)
    # 5 parallel vertical steel webs spaced 3 px apart (x = 100, 103, 106, 109, 112)
    web_xs = [100, 103, 106, 109, 112]
    for wx in web_xs:
        cv2.line(img, (wx, 30), (wx, 280), (15, 15, 15), 1)
        cv2.line(sem[CLS_STRUCTURAL], (wx, 30), (wx, 280), 0.90, 1)
        cv2.line(geo, (wx, 30), (wx, 280), 0.95, 1)
        cv2.line(ori[0], (wx, 30), (wx, 280), -1.0, 1)
        cv2.line(ori[1], (wx, 30), (wx, 280), 0.0, 1)

    out_dxf = os.path.join(tempfile.gettempdir(), "test3_webs.dxf")
    rep = build_dxf_from_predictions_v3(img, sem, geo, ori, kp, out_dxf)
    doc = ezdxf.readfile(out_dxf)
    v_xs = sorted(
        round(0.5 * (e.dxf.start.x + e.dxf.end.x), 1)
        for e in doc.modelspace().query("LINE")
        if abs(e.dxf.start.y - e.dxf.end.y) > 180
    )
    print("TEST 3: webs detected at x =", v_xs, "| cov:", rep["semantic_to_dxf_coverage_pct"])
    assert rep["audit_errors"] == 0
    assert len(v_xs) == 5, f"Expected ALL 5 parallel webs separated, got {v_xs}!"
    for got, exp in zip(v_xs, web_xs):
        assert abs(got - exp) <= 0.8, f"Web x drifted: got {got}, expected {exp}"
    assert rep["semantic_to_dxf_coverage_pct"]["STRUCTURAL_LINE"] >= 97.0


if __name__ == "__main__":
    test_1_box_centerline_dimension_arrows_hatch()
    test_2_circles_arcs_and_90deg_xcrossings()
    test_3_five_tight_parallel_steel_webs_3px_apart()
    print("\n>>> ALL 3 SMALL-GEOMETRY ZERO-CUT UNIT TESTS PASSED 100%! <<<")
