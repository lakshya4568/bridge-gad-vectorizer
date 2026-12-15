"""Unit tests for Stage 1 ringing-free cleaning and Stage 4 CAD graph merging/snapping."""

import math
import os
import sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from bridge_cad.stage1_clean import clean_ringing_free
from bridge_cad.stage4_cad_graph import (
    absorb_corridor_lint_fragments,
    measure_vector_skew_deg,
    merge_collinear_graph,
    orthogonalize_all_ink_verified,
    remove_exact_collinear_duplicates,
    rotate_lines_2d,
    snap_cad_junctions_shared_vertex,
    split_or_reject_white_gap_chords,
)


def test_ringing_free_cleaner_kills_jpeg_halo_preserves_lines():
    img = np.full((64, 64), 255, dtype=np.uint8)
    # Two real parallel lines at x=20 and x=26 (dark core 10, edge 145)
    img[6:58, 20] = 10
    img[6:58, 19] = 145
    img[6:58, 21] = 145
    img[6:58, 26] = 10
    img[6:58, 25] = 145
    img[6:58, 27] = 145
    # JPEG ringing ghost right in the 3-px white valley at x=23 (intensity 187!)
    img[6:58, 23] = 187

    clean_u8, q_hat = clean_ringing_free(img)
    assert float(q_hat[10:50, 23].max()) == 0.0, "JPEG ringing halo leaked into q_hat!"
    assert float(q_hat[10:50, 20].min()) > 0.9, "Real line 1 lost!"
    assert float(q_hat[10:50, 26].min()) > 0.9, "Real line 2 lost!"


def test_stage4_merges_overlapping_patches_preserves_parallel_and_dashed():
    q_hat = np.zeros((100, 100), dtype=np.float32)
    # Solid line 1 at x=20 (y=10..90)
    q_hat[10:91, 19:22] = 1.0
    # Close parallel line 2 at x=26 (y=10..90), 6 px away with clean white valley at x=23!
    q_hat[10:91, 25:28] = 1.0
    # Dashed centerline at x=60 (y=10..40 and y=52..88, 12 px white gap!)
    q_hat[10:41, 59:62] = 1.0
    q_hat[52:89, 59:62] = 1.0

    # Simulate overlapping 64x64 patch outputs
    raw_lines = np.array(
        [
            [20.0, 10.0, 20.1, 60.0, 2.2],
            [19.9, 32.0, 20.0, 90.0, 2.2],
            [26.0, 10.0, 26.1, 60.0, 2.2],
            [26.0, 32.0, 25.9, 90.0, 2.2],
            [60.0, 10.0, 60.0, 40.0, 2.0],
            [60.0, 52.0, 60.0, 88.0, 2.0],
        ],
        dtype=np.float32,
    )
    merged = merge_collinear_graph(raw_lines, q_hat, max_angle_deg=2.6, max_perp=1.6, max_gap=4.5)
    assert len(merged) == 4, f"Expected 4 lines (2 parallel + 2 dashes), got {len(merged)}: {merged}"


def test_stage4_shared_vertex_corner_snapping_and_trimming():
    q_hat = np.zeros((100, 100), dtype=np.float32)
    q_hat[19:22, 20:81] = 1.0
    q_hat[20:81, 19:22] = 1.0
    # L-corner where horizontal stops 2.5 px short and vertical overshoots by 3 px!
    lines = np.array(
        [
            [22.5, 20.0, 80.0, 20.0, 2.0],
            [20.0, 17.0, 20.0, 80.0, 2.0],
        ],
        dtype=np.float32,
    )
    snapped, n_sn = snap_cad_junctions_shared_vertex(lines, q_hat, lambda x, y: (x, y), snap_r=4.0)
    assert n_sn == 2
    assert math.hypot(snapped[0, 0] - 20.0, snapped[0, 1] - 20.0) < 1e-4
    assert math.hypot(snapped[1, 0] - 20.0, snapped[1, 1] - 20.0) < 1e-4


def test_stage4_vector_skew_and_short_ortho():
    # 2 lines rotated by +0.5 deg plus an intentional 45-deg diagonal
    base = np.array(
        [
            [10.0, 20.0, 90.0, 20.0, 2.0],
            [10.0, 20.0, 10.0, 90.0, 2.0],
            [10.0, 10.0, 40.0, 40.0, 2.0],
        ],
        dtype=np.float32,
    )
    tilted = rotate_lines_2d(base, 0.5, (50.0, 50.0))
    skew = measure_vector_skew_deg(tilted, min_len=50.0)
    assert abs(skew - 0.5) < 0.05, f"Measured skew={skew}"


def test_corridor_lint_absorption_keeps_plate_lips():
    # Two parallel vertical flanges at x=20 and x=28 (8 px apart) + real 8-px horizontal lip connecting them
    # + 2 tilted 5-px shoulder lint flecks sitting inside x=20's stroke corridor!
    lines = np.array(
        [
            [20.0, 10.0, 20.0, 90.0, 2.2],  # real flange 1
            [28.0, 10.0, 28.0, 90.0, 2.2],  # real flange 2
            [20.0, 90.0, 28.0, 90.0, 2.2],  # real 8-px horizontal cover-plate bottom lip!
            [19.2, 40.0, 20.8, 45.0, 1.2],  # tilted shoulder lint fleck inside flange 1!
            [20.5, 62.0, 19.3, 66.0, 1.0],  # tilted shoulder lint fleck inside flange 1!
        ],
        dtype=np.float32,
    )
    out, n_rem = absorb_corridor_lint_fragments(lines, max_short_len=16.0, corridor_r=2.15)
    assert n_rem == 2, f"Expected 2 lint flecks absorbed, got {n_rem}"
    assert len(out) == 3, f"Real plate lip must survive! got {len(out)}: {out}"


def test_white_gap_chord_rejection():
    q_hat = np.zeros((100, 120), dtype=np.float32)
    # Two parallel horizontal flanges at y=30 and y=38 with 6-px pure white gap between them
    q_hat[29:32, 10:110] = 1.0
    q_hat[37:40, 10:110] = 1.0
    # Valid solid line + invalid diagonal chord cutting across the white gap from (10,30) to (110,38)
    lines = np.array(
        [
            [10.0, 30.0, 110.0, 30.0, 2.2],
            [10.0, 38.0, 110.0, 38.0, 2.2],
            [10.0, 30.0, 110.0, 38.0, 2.0],
        ],
        dtype=np.float32,
    )
    out, n_mod = split_or_reject_white_gap_chords(lines, q_hat, max_white_run_px=5.5)
    assert n_mod == 1
    # The diagonal chord must be broken/removed across the white gap while both solid lines remain unbroken!
    long_lines = [l for l in out if math.hypot(l[2] - l[0], l[3] - l[1]) > 90.0]
    assert len(long_lines) == 2

