"""Physics-Based Realistic Scanned Blueprint & Pixelation Degradation Simulator.

Forces the Transformer CAD Vectorizer to learn PURE GEOMETRIC & CONTEXTUAL CAD
SEMANTICS (never cheating by PDF stroke colors!) and generalize seamlessly to:
  - Crisp B&W / grayscale high-DPI scans (like RDSO/B-17161)
  - Low-DPI pixelated & JPEG-compressed raster images
  - Aged yellowed / sepia / linen-weave / faded blueprints (like N.R.H.Q.E.)
  - Thick-ink and thin-hairline CAD plots
  - Color CAD prints with red/blue strokes, stamps, and faint toner dropouts
  - Exact geometric flips & 90-deg rotations (rotating cos(2*theta), sin(2*theta) properly!)
"""

from __future__ import annotations

import math
import random
from typing import Tuple

import cv2
import numpy as np


def _apply_linen_weave(img: np.ndarray, rng: random.Random) -> np.ndarray:
    """Synthesize aged linen/drafting-paper weave texture + yellowed sepia tint."""
    H, W = img.shape[:2]
    out = img.astype(np.float32)

    # Warm yellowing / sepia paper tint (BGR -> RGB aware: image is RGB!)
    r_tint = rng.uniform(0.92, 1.00)
    g_tint = rng.uniform(0.84, 0.96)
    b_tint = rng.uniform(0.66, 0.86)
    out[:, :, 0] *= r_tint
    out[:, :, 1] *= g_tint
    out[:, :, 2] *= b_tint

    # Subtle periodic linen weave
    px = rng.uniform(3.5, 8.0)
    py = rng.uniform(3.5, 8.0)
    amp = rng.uniform(4.0, 14.0)
    xs = np.arange(W, dtype=np.float32)
    ys = np.arange(H, dtype=np.float32)
    weave = np.sin(2.0 * math.pi * xs[None, :] / px) * 0.5 + np.sin(2.0 * math.pi * ys[:, None] / py) * 0.5
    out -= amp * weave[:, :, None]

    # Uneven illumination gradient / scanner shadow
    gx = np.linspace(rng.uniform(-18, 6), rng.uniform(-18, 6), W, dtype=np.float32)
    gy = np.linspace(rng.uniform(-18, 6), rng.uniform(-18, 6), H, dtype=np.float32)
    out += (gx[None, :] + gy[:, None])[:, :, None]
    return np.clip(out, 0, 255).astype(np.uint8)


def _apply_faded_dropouts(img: np.ndarray, rng: random.Random) -> np.ndarray:
    """Randomly fade/break small patches of ink so Head 2 learns to heal line breaks!"""
    H, W = img.shape[:2]
    out = img.astype(np.float32)
    n_drops = rng.randint(2, 8)
    for _ in range(n_drops):
        cx = rng.randint(0, W - 1)
        cy = rng.randint(0, H - 1)
        rx = rng.randint(4, 18)
        ry = rng.randint(4, 18)
        y0, y1 = max(0, cy - ry), min(H, cy + ry)
        x0, x1 = max(0, cx - rx), min(W, cx + rx)
        fade = rng.uniform(0.35, 0.72)
        bg = float(np.median(out[y0:y1, x0:x1]))
        out[y0:y1, x0:x1] = out[y0:y1, x0:x1] * (1.0 - fade) + bg * fade
    return np.clip(out, 0, 255).astype(np.uint8)


def degrade_cad_tile(
    rgb: np.ndarray,
    rng: random.Random,
    is_val: bool = False,
) -> np.ndarray:
    """Transform a clean vector-PDF raster tile into a realistic scanned/pixelated CAD input."""
    img = rgb.copy()
    H, W = img.shape[:2]

    # 1. CRITICAL ANTI-CHEAT COLOR STRIPPING (72% pure monochrome/grayscale B&W plot!)
    # Forces Transformer to understand CAD geometry/context rather than red=proposed/blue=HFL!
    mode_p = rng.random()
    if mode_p < 0.72:
        # Convert ALL colored CAD strokes (red, blue, cyan, black) into uniform dark ink!
        # Using min-channel preserves bright red/blue/green lines as crisp dark ink (standard B&W CAD plotter!).
        min_ch = img.min(axis=2)
        gray = np.minimum(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), (0.65 * min_ch + 0.35 * img.mean(axis=2)).astype(np.uint8))
        # Darken thin light-gray strokes slightly to mimic B&W monochrome plotter CTB
        ink_gain = rng.uniform(0.55, 1.05)
        gray = np.clip(255.0 - (255.0 - gray.astype(np.float32)) * ink_gain, 0, 255).astype(np.uint8)
        img = np.stack([gray, gray, gray], axis=2)
    elif mode_p < 0.85:
        # Random channel permutation / hue shift on color prints so color never leaks class!
        perm = [0, 1, 2]
        rng.shuffle(perm)
        img = img[:, :, perm].copy()

    if is_val:
        # Deterministic moderate realistic scan degradation for honest validation!
        if rng.random() < 0.55:
            sc = rng.uniform(0.65, 0.88)
            small = cv2.resize(img, (int(W * sc), int(H * sc)), interpolation=cv2.INTER_AREA)
            img = cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR)
        if rng.random() < 0.40:
            img = _apply_linen_weave(img, rng)
        ok, enc = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), rng.randint(55, 85)])
        if ok:
            img = cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        return img

    # 2. Stroke-width diversity (simulate both thick 3-px scanned steelwork like 17161 & crisp 1-px CAD!)
    sw_p = rng.random()
    if sw_p < 0.38:
        # Thicken dark ink (morphological erosion on white-background image!)
        k = rng.choice([2, 3])
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        thick = cv2.erode(img, ker, iterations=1)
        alpha = rng.uniform(0.45, 1.0)
        img = np.clip(img.astype(np.float32) * (1 - alpha) + thick.astype(np.float32) * alpha, 0, 255).astype(np.uint8)
    elif sw_p < 0.52:
        # Faint thin ink
        f = rng.uniform(0.15, 0.42)
        img = np.clip(img.astype(np.float32) * (1 - f) + 255.0 * f, 0, 255).astype(np.uint8)

    # 3. Realistic DPI pixelation & aliasing (downscale + nearest/bilinear upscale!)
    if rng.random() < 0.65:
        sc = rng.uniform(0.46, 0.88)
        interp_down = rng.choice([cv2.INTER_AREA, cv2.INTER_LINEAR])
        interp_up = rng.choice([cv2.INTER_LINEAR, cv2.INTER_CUBIC, cv2.INTER_NEAREST])
        small = cv2.resize(img, (max(64, int(W * sc)), max(64, int(H * sc))), interpolation=interp_down)
        img = cv2.resize(small, (W, H), interpolation=interp_up)

    # 4. Scanner PSF blur
    if rng.random() < 0.45:
        ks = rng.choice([3, 5])
        sig = rng.uniform(0.4, 1.35)
        img = cv2.GaussianBlur(img, (ks, ks), sig)

    # 5. Faint/broken toner dropouts (forces Transformer to heal breaks using global context!)
    if rng.random() < 0.40:
        img = _apply_faded_dropouts(img, rng)

    # 6. Aged yellowed paper & linen-weave scan texture (matches N.R.H.Q.E.!)
    if rng.random() < 0.35:
        img = _apply_linen_weave(img, rng)

    # 7. Scanner sensor noise + dust speckles
    if rng.random() < 0.55:
        sigma = rng.uniform(2.5, 12.0)
        noise = np.random.normal(0.0, sigma, img.shape).astype(np.float32)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    # 8. JPEG compression ringing/blocking
    if rng.random() < 0.65:
        q = rng.randint(32, 88)
        ok, enc = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if ok:
            img = cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

    return img


def apply_exact_dihedral_aug(
    img: np.ndarray,
    sem: np.ndarray,
    geo: np.ndarray,
    udf: np.ndarray,
    orient: np.ndarray,
    kp: np.ndarray,
    rng: random.Random,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact 8-way dihedral symmetry (90-deg rotations + flips) transforming BOTH 2-theta & 4-RoSy 4-theta fields!"""
    k_rot = rng.randint(0, 3)
    do_hflip = rng.random() < 0.5

    has_4rosy = orient.shape[0] >= 4
    c2 = orient[0].astype(np.float32)
    s2 = orient[1].astype(np.float32)
    c4 = orient[2].astype(np.float32) if has_4rosy else None
    s4 = orient[3].astype(np.float32) if has_4rosy else None

    if k_rot > 0:
        img = np.rot90(img, k_rot)
        sem = np.rot90(sem, k_rot)
        geo = np.rot90(geo, k_rot)
        udf = np.rot90(udf, k_rot)
        c2 = np.rot90(c2, k_rot)
        s2 = np.rot90(s2, k_rot)
        if has_4rosy:
            # 4*(theta - k*pi/2) = 4*theta - 2*k*pi === 4*theta (4-RoSy is 90-deg rotationally invariant!)
            c4 = np.rot90(c4, k_rot)
            s4 = np.rot90(s4, k_rot)
        kp = np.rot90(kp, k_rot, axes=(1, 2))
        # 2*(theta - k*pi/2) = 2*theta - k*pi: odd k negates (cos2, sin2); even k keeps!
        if k_rot % 2 == 1:
            c2 = -c2
            s2 = -s2

    if do_hflip:
        img = np.ascontiguousarray(img[:, ::-1])
        sem = np.ascontiguousarray(sem[:, ::-1])
        geo = np.ascontiguousarray(geo[:, ::-1])
        udf = np.ascontiguousarray(udf[:, ::-1])
        c2 = np.ascontiguousarray(c2[:, ::-1])
        s2 = np.ascontiguousarray(-s2[:, ::-1])  # horizontal flip: theta -> pi - theta => sin(2*theta) flips sign!
        if has_4rosy:
            c4 = np.ascontiguousarray(c4[:, ::-1])
            s4 = np.ascontiguousarray(-s4[:, ::-1])  # sin(4*(pi - theta)) = -sin(4*theta)!
        kp = np.ascontiguousarray(kp[:, :, ::-1])

    ori_out = np.stack([c2, s2, c4, s4], axis=0) if has_4rosy else np.stack([c2, s2], axis=0)
    return (
        np.ascontiguousarray(img),
        np.ascontiguousarray(sem),
        np.ascontiguousarray(geo),
        np.ascontiguousarray(udf),
        ori_out,
        np.ascontiguousarray(kp),
    )
