"""Unit tests verifying faithful DeepV physics refinement (arXiv:2003.05471v3 Eqs. 6-11, 28-47) on GPU."""

import math
import os
import sys
import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from refinement.our_refinement.optimization_classes import OptimizationLoop
from refinement.our_refinement.utils.lines_refinement_functions import (
    line_to_point_energy_canonical,
    mean_field_energy_lines,
    mean_vector_field_energy_lines,
    size_energy,
)
from util_files.structured_logging import get_pipeline_logger


def _draw_line_raster(lines, H=64, W=64, ss=4):
    """Exact anti-aliased rasterizer matching DeepV pixel center conventions (i+0.5, j+0.5)."""
    yy, xx = np.mgrid[0:H * ss, 0:W * ss]
    px = (xx + 0.5) / ss
    py = (yy + 0.5) / ss
    cov = np.zeros_like(px, dtype=np.float32)
    for x1, y1, x2, y2, w in lines:
        dx, dy = x2 - x1, y2 - y1
        L = math.hypot(dx, dy) + 1e-12
        ux, uy = dx / L, dy / L
        rx, ry = px - x1, py - y1
        proj = rx * ux + ry * uy
        perp = np.abs(rx * uy - ry * ux)
        hit = (proj >= 0.0) & (proj <= L) & (perp <= w * 0.5)
        cov = np.maximum(cov, hit.astype(np.float32))
    cov = cov.reshape(H, ss, W, ss).mean(axis=(1, 3))
    return cov


def _run_opt(raster_01, init_lines, iters=95):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rasters_t = torch.from_numpy(raster_01[None, :, :]).float()
    init_np = np.array(init_lines, dtype=np.float32)[None, :, :]
    logger = get_pipeline_logger("test.physics")
    loop = OptimizationLoop(rasters_t, init_np, device, "hard", logger)
    for i in range(iters):
        assert loop.optimize_step(i)
    loop.finalize_result()
    out = loop.get_final_result()[0].detach().cpu().numpy()
    active = out[out[:, 4] >= 0.4]
    return active


def test_analytical_erf_integral_matches_numerical():
    """Verify Eq. (8) analytical erf double integral matches direct 2D Riemann integration."""
    L, hw, px, py, R = 12.0, 1.5, 2.2, 5.1, 2.0
    t_L = torch.tensor(L)
    t_hw = torch.tensor(hw)
    t_px = torch.tensor(px)
    t_py = torch.tensor(py)
    exact_formula = line_to_point_energy_canonical(t_L, t_hw, t_px, t_py, R).item()
    # Analytical integral of exp(-((x-px)^2+(y-py)^2)/R^2) over x in [-hw,hw], y in [0,L]
    # equals (pi/4) * R^2 * [erf((L-py)/R) + erf(py/R)] * [erf((hw-px)/R) + erf((hw+px)/R)]
    # DeepV drops the constant pi/4 scaling factor (invariant for optimization).
    nx, ny = 200, 400
    xs = np.linspace(-hw, hw, nx)
    ys = np.linspace(0.0, L, ny)
    dx = (2 * hw) / (nx - 1)
    dy = L / (ny - 1)
    X, Y = np.meshgrid(xs, ys)
    num_int = float(np.sum(np.exp(-((X - px) ** 2 + (Y - py) ** 2) / (R ** 2))) * dx * dy)
    expected_scaled = num_int / (math.pi / 4.0)
    assert abs(exact_formula - expected_scaled) / expected_scaled < 0.02


def test_misaligned_single_line_converges():
    """Test A: A single line shifted by 5 px & rotated 14 deg must align to sub-pixel accuracy."""
    gt = [(8.0, 32.0, 56.0, 32.0, 2.5)]
    raster = _draw_line_raster(gt)
    # Bad initial guess: shifted down by 5 px, tilted, too short
    init = [
        [14.0, 35.0, 48.0, 41.0, 1.5],
    ]
    out = _run_opt(raster, init, iters=140)
    assert len(out) == 1
    x1, y1, x2, y2, w = out[0]
    cy = 0.5 * (y1 + y2)
    ang = abs(math.degrees(math.atan2(y2 - y1, x2 - x1))) % 180.0
    ang = min(ang, 180.0 - ang)
    L = math.hypot(x2 - x1, y2 - y1)
    assert abs(cy - 32.0) < 0.5, f"cy={cy}"
    assert ang < 1.5, f"ang={ang}"
    assert abs(L - 48.0) < 2.5, f"L={L}"
    assert abs(w - 2.5) < 0.6, f"w={w}"


def test_transversal_crossing_expansion_fig28():
    """Test B (Paper Fig. 28 / Eq. 40): Horizontal line must expand across a vertical crossing."""
    gt = [
        (32.0, 6.0, 32.0, 58.0, 2.5),  # Vertical line
        (6.0, 32.0, 58.0, 32.0, 2.5),  # Horizontal line crossing it
    ]
    raster = _draw_line_raster(gt)
    # Seed horizontal line only on the LEFT half stopping before vertical bar!
    init = [
        [32.0, 6.0, 32.0, 58.0, 2.5],
        [8.0, 32.0, 26.0, 32.0, 2.0],
    ]
    out = _run_opt(raster, init, iters=95)
    horiz = [l for l in out if abs(l[2] - l[0]) > abs(l[3] - l[1])]
    assert len(horiz) == 1
    x_min = min(horiz[0][0], horiz[0][2])
    x_max = max(horiz[0][0], horiz[0][2])
    # Must have crossed x=32 and expanded to right end ~58!
    assert x_min < 8.5 and x_max > 54.0, f"Horizontal failed to cross: [{x_min:.1f}, {x_max:.1f}]"


def test_collinear_duplicate_collapse_fig29():
    """Test C (Paper Fig. 29 / Eq. 11, 43): Two collinear halves collapse into 1 single line."""
    gt = [(6.0, 32.0, 58.0, 32.0, 2.5)]
    raster = _draw_line_raster(gt)
    init = [
        [8.0, 32.0, 34.0, 32.0, 2.4],
        [31.0, 32.0, 56.0, 32.0, 2.4],
    ]
    out = _run_opt(raster, init, iters=65)
    assert len(out) == 1, f"Expected 1 merged line, got {len(out)}: {out}"
    L = math.hypot(out[0][2] - out[0][0], out[0][3] - out[0][1])
    assert L > 49.0, f"Merged line too short: {L}"


def test_close_parallel_flanges_never_merge():
    """Test D (Bridge Column Cap Z3): Parallel lines 6 px apart must stay 2 distinct lines."""
    gt = [
        (28.0, 6.0, 28.0, 58.0, 2.2),
        (34.0, 6.0, 34.0, 58.0, 2.2),
    ]
    raster = _draw_line_raster(gt)
    init = [
        [27.5, 10.0, 28.5, 54.0, 2.0],
        [34.5, 10.0, 33.5, 54.0, 2.0],
    ]
    out = _run_opt(raster, init, iters=60)
    assert len(out) == 2, f"Parallel flanges merged/lost! got {len(out)}: {out}"
    xs = sorted(0.5 * (l[0] + l[2]) for l in out)
    assert abs(xs[0] - 28.0) < 0.6 and abs(xs[1] - 34.0) < 0.6, f"Bad parallel centers: {xs}"


def test_intentional_dashed_line_never_bridges():
    """Test E (Bridge Centerline Z7 / Fig. 30-31): Dashed line with 10-px gap must NOT bridge."""
    gt = [
        (32.0, 6.0, 32.0, 26.0, 2.0),
        (32.0, 36.0, 32.0, 58.0, 2.0),
    ]
    raster = _draw_line_raster(gt)
    init = [
        [32.0, 8.0, 32.0, 24.0, 2.0],
        [32.0, 38.0, 32.0, 56.0, 2.0],
    ]
    out = _run_opt(raster, init, iters=60)
    assert len(out) == 2, f"Dashed centerline bridged! got {len(out)}: {out}"
    ys = sorted((min(l[1], l[3]), max(l[1], l[3])) for l in out)
    gap = ys[1][0] - ys[0][1]
    assert gap > 7.5, f"Gap collapsed too much: {gap:.2f}px (ys={ys})"
