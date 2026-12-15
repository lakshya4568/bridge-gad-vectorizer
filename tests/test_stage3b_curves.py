"""Unit tests for Stage 3b: Circular ARC recovery across centerlines, G1 wall tangency, and Quadratic Bezier fitting."""

import math
import os
import sys
import cv2
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from bridge_cad.stage3b_curves import (
    extract_circular_arcs_and_rail_curves,
    snap_arcs_g1_tangent_to_walls,
)


def test_manhole_semicircles_recover_across_centerline_and_g1_snap():
    H, W = 200, 160
    img = np.full((H, W), 255, dtype=np.uint8)
    cx, cy_top, cy_bot, r = 80, 60, 140, 26

    # Draw vertical walls
    cv2.line(img, (cx - r, cy_top), (cx - r, cy_bot), 0, 2)
    cv2.line(img, (cx + r, cy_top), (cx + r, cy_bot), 0, 2)
    # Draw top & bottom 180-deg semicircles
    cv2.ellipse(img, (cx, cy_top), (r, r), 0, 180, 360, 0, 2)
    cv2.ellipse(img, (cx, cy_bot), (r, r), 0, 0, 180, 0, 2)
    # Draw vertical centerline cutting straight through apex of BOTH semicircles!
    cv2.line(img, (cx, 10), (cx, 190), 0, 2)

    q_hat = (255.0 - img.astype(np.float32)) / 255.0
    # Provide the 3 long straight lines (left wall, right wall, centerline)
    lines = np.array(
        [
            [cx - r, cy_top + 1.5, cx - r, cy_bot - 1.5, 2.0],
            [cx + r, cy_top + 1.5, cx + r, cy_bot - 1.5, 2.0],
            [cx, 10.0, cx, 190.0, 2.0],
        ],
        dtype=np.float32,
    )

    arcs, qbs, rlines, clean_lines = extract_circular_arcs_and_rail_curves(img, lines, q_hat)
    assert len(arcs) == 2, f"Expected 2 manhole semicircles (top+bottom), got {len(arcs)}: {arcs}"

    arcs_sn, lines_sn = snap_arcs_g1_tangent_to_walls(arcs, clean_lines)
    # Both arcs must now have exact cx=80.0 and r=26.0 and sweep=pi!
    for a in arcs_sn:
        assert abs(a[0] - cx) < 0.8, f"Arc cx={a[0]}"
        assert abs(a[2] - r) < 0.8, f"Arc r={a[2]}"
        assert abs(abs(a[4] - a[3]) - math.pi) < 0.05, f"Arc sweep={a[4]-a[3]}"
    # Vertical walls must meet exact cy_top and cy_bot!
    walls = [l for l in lines_sn if abs(l[0] - cx) > 10]
    assert len(walls) == 2
    for w in walls:
        assert abs(min(w[1], w[3]) - cy_top) < 1.2
        assert abs(max(w[1], w[3]) - cy_bot) < 1.2
