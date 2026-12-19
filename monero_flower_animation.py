"""
Monero (XMR) Orange Flower Morph Animation
==========================================
High-detail procedural Python animation transforming a lush, multi-layered
botanical orange flower (with stem, veined leaves, 30 shaded & veined petals,
dewdrops, Fibonacci phyllotaxis center, golden stamens, and floating pollen)
seamlessly into the official Monero (XMR) cryptocurrency emblem.

Usage:
    python monero_flower_animation.py                  # Render HD MP4 + GIF + keyframes
    python monero_flower_animation.py --keyframes      # Fast render of 9 keyframe PNGs only
    python monero_flower_animation.py --live           # Open interactive Tkinter preview window
    python monero_flower_animation.py --size 720 --fps 30  # Custom resolution / framerate
"""

from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

# =============================================================================
# Configuration & Constants
# =============================================================================

DEFAULT_SIZE = 1080
DEFAULT_FPS = 60
DURATION = 11.0  # seconds

# Official Monero Brand Palette
MONERO_ORANGE = np.array([255.0, 102.0, 0.0], dtype=np.float32)    # #FF6600
MONERO_GREY = np.array([76.0, 76.0, 76.0], dtype=np.float32)       # #4C4C4C
MONERO_WHITE = np.array([255.0, 255.0, 255.0], dtype=np.float32)   # #FFFFFF

# Official Monero SVG normalized constants (viewBox 0 0 256 256 -> R=1 centered at 0,0)
# Derived directly from the official Monero vector paths:
# Orange upper: M128 0 ... (6.518,168.429) -> (44.8,168.429) -> (44.8,60.733) -> (128,143.933)
# Grey lower:   (18.623,194.516) -> (72.557,194.516) -> (72.557,126.751) -> (128,182.19)
M_ORANGE_Y_FOOT = (168.429 - 128.0) / 128.0      # +0.31585156
M_ORANGE_X_EDGE = math.sqrt(1.0 - M_ORANGE_Y_FOOT ** 2)  # 0.9488086
M_ORANGE_X_BAR = (128.0 - 44.8) / 128.0          # 0.6500000
M_ORANGE_Y_PEAK = (60.733 - 128.0) / 128.0       # -0.5255234
M_ORANGE_Y_V = (143.933 - 128.0) / 128.0         # +0.1244766  (= M_ORANGE_Y_PEAK + M_ORANGE_X_BAR)

M_GREY_Y_FOOT = (194.516 - 128.0) / 128.0        # +0.51965625
M_GREY_X_EDGE = math.sqrt(1.0 - M_GREY_Y_FOOT ** 2)      # 0.8543754
M_GREY_X_BAR = (128.0 - 72.557) / 128.0          # 0.4331484
M_GREY_Y_KNEE = (126.751 - 128.0) / 128.0        # -0.0097578
M_GREY_Y_V = (182.190 - 128.0) / 128.0           # +0.4233594  (= M_GREY_Y_KNEE + M_GREY_X_BAR)

CONTOUR_N = 64  # Vertices per morphed petal contour


# =============================================================================
# Easing & Math Utilities
# =============================================================================

def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if x < lo else (hi if x > hi else x)


def smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge1 == edge0:
        return 1.0 if x >= edge1 else 0.0
    t = clamp((x - edge0) / (edge1 - edge0))
    return t * t * (3.0 - 2.0 * t)


def smootherstep(edge0: float, edge1: float, x: float) -> float:
    if edge1 == edge0:
        return 1.0 if x >= edge1 else 0.0
    t = clamp((x - edge0) / (edge1 - edge0))
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def ease_out_cubic(t: float) -> float:
    t = clamp(t)
    return 1.0 - (1.0 - t) ** 3


def ease_out_back(t: float, s: float = 1.35) -> float:
    t = clamp(t)
    t1 = t - 1.0
    return 1.0 + (s + 1.0) * (t1 ** 3) + s * (t1 ** 2)


def ease_in_out_quint(t: float) -> float:
    t = clamp(t)
    if t < 0.5:
        return 16.0 * (t ** 5)
    return 1.0 - ((-2.0 * t + 2.0) ** 5) / 2.0


def ease_in_out_cubic(t: float) -> float:
    t = clamp(t)
    if t < 0.5:
        return 4.0 * t * t * t
    return 1.0 - ((-2.0 * t + 2.0) ** 3) / 2.0


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def signed_area(pts: np.ndarray) -> float:
    x = pts[:, 0]
    y = pts[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def ensure_ccw(pts: np.ndarray) -> np.ndarray:
    """Ensure consistent winding order (positive signed area in standard xy)."""
    if signed_area(pts) < 0:
        return pts[::-1].copy()
    return pts.copy()


def resample_closed_polygon(pts: np.ndarray, n: int = CONTOUR_N) -> np.ndarray:
    """Resample a closed 2D polygon uniformly by arc length to exactly n points."""
    pts = ensure_ccw(np.asarray(pts, dtype=np.float32))
    # Remove duplicate consecutive points
    diffs = np.diff(pts, axis=0, append=pts[:1])
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    keep = seg_lens > 1e-6
    pts = pts[keep]
    seg_lens = seg_lens[keep]
    if len(pts) < 3:
        return np.zeros((n, 2), dtype=np.float32)

    cum = np.concatenate(([0.0], np.cumsum(seg_lens)))
    total = cum[-1]
    targets = np.linspace(0.0, total, n, endpoint=False)

    pts_closed = np.vstack([pts, pts[:1]])
    out = np.empty((n, 2), dtype=np.float32)
    idx = np.searchsorted(cum, targets, side="right") - 1
    idx = np.clip(idx, 0, len(pts) - 1)
    seg_start = cum[idx]
    seg_len = np.maximum(seg_lens[idx], 1e-8)
    frac = ((targets - seg_start) / seg_len)[:, None]
    out = pts_closed[idx] * (1.0 - frac) + pts_closed[idx + 1] * frac
    return out.astype(np.float32)


def align_contours(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Cyclically shift dst vertices to minimize sum of squared distances to src."""
    # Center both around their centroids before matching shape correspondence
    src_c = src - src.mean(axis=0, keepdims=True)
    dst_c = dst - dst.mean(axis=0, keepdims=True)
    best_shift = 0
    best_cost = float("inf")
    n = len(dst)
    for k in range(n):
        shifted = np.roll(dst_c, -k, axis=0)
        cost = float(np.sum((src_c - shifted) ** 2))
        if cost < best_cost:
            best_cost = cost
            best_shift = k
    return np.roll(dst, -best_shift, axis=0).copy()


# =============================================================================
# Exact Official Monero Geometry Builders (Normalized R=1, center=(0,0))
# =============================================================================

def build_monero_orange_master(arc_pts: int = 140) -> np.ndarray:
    """Exact official Monero upper orange polygon (normalized to R=1)."""
    # Upper circular arc from right foot intersection counterclockwise (screen coords)
    # Screen coords: x right, y down. Angle 0 is right (+x), -pi/2 is top (-y).
    a_right = math.asin(M_ORANGE_Y_FOOT)          # +0.3213 rad (below right)
    a_left = math.pi - a_right                    # +2.8202 rad (below left)
    # Go across the TOP: from a_right down through -pi/2 to -(pi + a_right) = a_left - 2*pi
    angles = np.linspace(a_right, a_left - 2.0 * math.pi, arc_pts)
    arc = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    m_top = np.array([
        [-M_ORANGE_X_BAR, M_ORANGE_Y_FOOT],
        [-M_ORANGE_X_BAR, M_ORANGE_Y_PEAK],
        [0.0, M_ORANGE_Y_V],
        [M_ORANGE_X_BAR, M_ORANGE_Y_PEAK],
        [M_ORANGE_X_BAR, M_ORANGE_Y_FOOT],
    ], dtype=np.float32)
    return ensure_ccw(np.vstack([arc, m_top]).astype(np.float32))


def build_monero_grey_master(arc_pts: int = 100) -> np.ndarray:
    """Exact official Monero lower dark-grey polygon (normalized to R=1)."""
    a_right = math.asin(M_GREY_Y_FOOT)            # +0.5464 rad
    a_left = math.pi - a_right                    # +2.5952 rad
    # Bottom arc goes from a_left down through +pi/2 to a_right
    angles = np.linspace(a_left, a_right, arc_pts)
    arc = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    m_bot = np.array([
        [M_GREY_X_BAR, M_GREY_Y_FOOT],
        [M_GREY_X_BAR, M_GREY_Y_KNEE],
        [0.0, M_GREY_Y_V],
        [-M_GREY_X_BAR, M_GREY_Y_KNEE],
        [-M_GREY_X_BAR, M_GREY_Y_FOOT],
    ], dtype=np.float32)
    return ensure_ccw(np.vstack([arc, m_bot]).astype(np.float32))


def build_monero_white_m_master() -> np.ndarray:
    """Exact official Monero white M ribbon polygon (normalized to R=1)."""
    a_top_r = math.asin(M_ORANGE_Y_FOOT)
    a_bot_r = math.asin(M_GREY_Y_FOOT)
    a_top_l = math.pi - a_top_r
    a_bot_l = math.pi - a_bot_r

    left_arc = np.stack([
        np.cos(np.linspace(a_bot_l, a_top_l, 12)),
        np.sin(np.linspace(a_bot_l, a_top_l, 12)),
    ], axis=1)
    top_edge = np.array([
        [-M_ORANGE_X_BAR, M_ORANGE_Y_FOOT],
        [-M_ORANGE_X_BAR, M_ORANGE_Y_PEAK],
        [0.0, M_ORANGE_Y_V],
        [M_ORANGE_X_BAR, M_ORANGE_Y_PEAK],
        [M_ORANGE_X_BAR, M_ORANGE_Y_FOOT],
    ], dtype=np.float32)
    right_arc = np.stack([
        np.cos(np.linspace(a_top_r, a_bot_r, 12)),
        np.sin(np.linspace(a_top_r, a_bot_r, 12)),
    ], axis=1)
    bot_edge = np.array([
        [M_GREY_X_BAR, M_GREY_Y_FOOT],
        [M_GREY_X_BAR, M_GREY_Y_KNEE],
        [0.0, M_GREY_Y_V],
        [-M_GREY_X_BAR, M_GREY_Y_KNEE],
        [-M_GREY_X_BAR, M_GREY_Y_FOOT],
    ], dtype=np.float32)
    return ensure_ccw(np.vstack([left_arc, top_edge, right_arc, bot_edge]).astype(np.float32))


def _orange_slice(x0: float, x1: float, n_arc: int = 16) -> np.ndarray:
    """Build one exact vertical strip of the Monero orange dome for x in [x0, x1]."""
    # Tiny overlap of 0.004 to eliminate subpixel cracks between adjacent petals at morph end
    xa = max(-1.0, x0 - (0.004 if x0 > -0.999 else 0.0))
    xb = min(1.0, x1 + (0.004 if x1 < 0.999 else 0.0))

    # Top boundary: always the upper semicircle y = -sqrt(1 - x^2)
    # Parameterize smoothly by angle so steep circular edges near x=+-1 stay ultra smooth!
    th_a = math.acos(clamp(xa, -1.0, 1.0))  # angle in [0, pi], upper semicircle has y = -sin(th)
    th_b = math.acos(clamp(xb, -1.0, 1.0))
    top_thetas = np.linspace(th_a, th_b, n_arc)
    top_pts = np.stack([np.cos(top_thetas), -np.sin(top_thetas)], axis=1)

    # Bottom boundary from xb back to xa
    xs_bot = np.linspace(xb, xa, n_arc)
    ys_bot = np.empty_like(xs_bot)
    for i, x in enumerate(xs_bot):
        ax = abs(x)
        if ax >= M_ORANGE_X_EDGE:
            ys_bot[i] = math.sqrt(max(0.0, 1.0 - x * x))
        elif ax >= M_ORANGE_X_BAR:
            ys_bot[i] = M_ORANGE_Y_FOOT
        else:
            # 45-degree V-notch: at x=0 -> M_ORANGE_Y_V; at |x|=M_ORANGE_X_BAR -> M_ORANGE_Y_PEAK
            ys_bot[i] = M_ORANGE_Y_V - ax

    # Special handling if strip touches x=-1 or x=+1 so the circular lower-side curve is exact
    bot_pts_list = []
    if x0 <= -0.999:
        # From xb down to -M_ORANGE_X_EDGE along foot, then circle arc up to (-1, 0)
        xs_flat = np.linspace(xb, -M_ORANGE_X_EDGE, 8)
        for xv in xs_flat:
            bot_pts_list.append([xv, M_ORANGE_Y_FOOT])
        a_foot = math.pi - math.asin(M_ORANGE_Y_FOOT)
        arc_th = np.linspace(a_foot, math.pi, 10)
        for th in arc_th:
            bot_pts_list.append([math.cos(th), math.sin(th)])
    elif x1 >= 0.999:
        a_foot = math.asin(M_ORANGE_Y_FOOT)
        arc_th = np.linspace(0.0, a_foot, 10)
        for th in arc_th:
            bot_pts_list.append([math.cos(th), math.sin(th)])
        xs_flat = np.linspace(M_ORANGE_X_EDGE, xa, 8)
        for xv in xs_flat:
            bot_pts_list.append([xv, M_ORANGE_Y_FOOT])
    else:
        for xv, yv in zip(xs_bot, ys_bot):
            bot_pts_list.append([xv, yv])

    poly = np.vstack([top_pts, np.array(bot_pts_list, dtype=np.float32)])
    return resample_closed_polygon(poly, CONTOUR_N)


def build_monero_orange_slices() -> List[np.ndarray]:
    """Partition MONERO_ORANGE_POLY into 14 exact symmetric slices."""
    # Left wing: 3 slices, Center crown: 8 slices, Right wing: 3 slices = 14 total
    # Exact splits along x:
    splits = [
        (-1.000, -0.865),
        (-0.865, -0.755),
        (-0.755, -M_ORANGE_X_BAR),
        (-M_ORANGE_X_BAR, -0.490),
        (-0.490, -0.325),
        (-0.325, -0.162),
        (-0.162, 0.000),
        (0.000, 0.162),
        (0.162, 0.325),
        (0.325, 0.490),
        (0.490, M_ORANGE_X_BAR),
        (M_ORANGE_X_BAR, 0.755),
        (0.755, 0.865),
        (0.865, 1.000),
    ]
    return [_orange_slice(a, b) for a, b in splits]


def _grey_slice(x0: float, x1: float, is_foot: bool, n_arc: int = 16) -> np.ndarray:
    """Build one exact vertical strip of the Monero grey lower shield."""
    xa = max(-M_GREY_X_EDGE, x0 - (0.004 if x0 > -M_GREY_X_EDGE + 1e-4 else 0.0))
    xb = min(M_GREY_X_EDGE, x1 + (0.004 if x1 < M_GREY_X_EDGE - 1e-4 else 0.0))

    # Top boundary from xa to xb
    xs_top = np.linspace(xa, xb, 10)
    if is_foot:
        ys_top = np.full_like(xs_top, M_GREY_Y_FOOT)
    else:
        ys_top = M_GREY_Y_V - np.abs(xs_top)
    top_pts = np.stack([xs_top, ys_top], axis=1)

    # Bottom boundary: exact lower circular arc from xb back to xa
    th_b = math.acos(clamp(xb, -1.0, 1.0))
    th_a = math.acos(clamp(xa, -1.0, 1.0))
    bot_thetas = np.linspace(th_b, th_a, n_arc)
    bot_pts = np.stack([np.cos(bot_thetas), np.sin(bot_thetas)], axis=1)

    poly = np.vstack([top_pts, bot_pts])
    return resample_closed_polygon(poly, CONTOUR_N)


def build_monero_grey_slices() -> List[np.ndarray]:
    """Partition MONERO_GREY_POLY into 8 exact symmetric slices."""
    m = M_GREY_X_EDGE
    b = M_GREY_X_BAR
    mid_foot = 0.5 * (m + b)
    mid_bar = 0.5 * b
    specs = [
        (-m, -mid_foot, True),
        (-mid_foot, -b, True),
        (-b, -mid_bar, False),
        (-mid_bar, 0.0, False),
        (0.0, mid_bar, False),
        (mid_bar, b, False),
        (b, mid_foot, True),
        (mid_foot, m, True),
    ]
    return [_grey_slice(a, c, flag) for a, c, flag in specs]


def build_monero_white_m_slices() -> List[np.ndarray]:
    """Partition MONERO_WHITE_M_POLY into 8 exact symmetric segments."""
    a_top_r = math.asin(M_ORANGE_Y_FOOT)
    a_bot_r = math.asin(M_GREY_Y_FOOT)
    a_top_l = math.pi - a_top_r
    a_bot_l = math.pi - a_bot_r

    ox = M_ORANGE_X_BAR      # 0.65
    gx = M_GREY_X_BAR        # 0.43315
    y_of = M_ORANGE_Y_FOOT   # +0.31585
    y_gf = M_GREY_Y_FOOT     # +0.51966
    y_op = M_ORANGE_Y_PEAK   # -0.52552
    y_ov = M_ORANGE_Y_V      # +0.12448
    y_gk = M_GREY_Y_KNEE     # -0.00976
    y_gv = M_GREY_Y_V        # +0.42336
    y_diag_top_at_gx = y_ov - gx  # -0.30867
    y_mid_pillar = 0.14      # clean horizontal cut across vertical pillars

    # Left outer circular arc
    l_arc = np.stack([
        np.cos(np.linspace(a_bot_l, a_top_l, 10)),
        np.sin(np.linspace(a_bot_l, a_top_l, 10)),
    ], axis=1)

    # 1. Left horizontal foot
    s0 = np.vstack([
        l_arc,
        np.array([[-ox + 0.005, y_of], [-ox + 0.005, y_gf]], dtype=np.float32),
    ])
    # 2. Left vertical pillar (lower)
    s1 = np.array([
        [-ox, y_gf],
        [-ox, y_mid_pillar - 0.005],
        [-gx, y_mid_pillar - 0.005],
        [-gx, y_gf],
    ], dtype=np.float32)
    # 3. Left vertical pillar (upper + top-left 45-deg bevel)
    s2 = np.array([
        [-ox, y_mid_pillar + 0.005],
        [-ox, y_op],
        [-gx + 0.004, y_diag_top_at_gx + 0.004],
        [-gx + 0.004, y_gk],
        [-gx + 0.004, y_mid_pillar + 0.005],
    ], dtype=np.float32)
    # 4. Left 45-degree diagonal leg
    s3 = np.array([
        [-gx - 0.004, y_gk],
        [-gx - 0.004, y_diag_top_at_gx],
        [0.004, y_ov],
        [0.004, y_gv],
    ], dtype=np.float32)

    # Mirror all 4 for the right side (flip x -> -x)
    left_segs = [s0, s1, s2, s3]
    right_segs = []
    for seg in reversed(left_segs):
        m = seg.copy()
        m[:, 0] = -m[:, 0]
        right_segs.append(m)

    all_segs = left_segs + right_segs
    return [resample_closed_polygon(s, CONTOUR_N) for s in all_segs]


def build_monero_m_skeleton(n_pts: int = 160) -> np.ndarray:
    """Centerline spine of the white M for welding-spark light trails."""
    ox = M_ORANGE_X_BAR
    gx = M_GREY_X_BAR
    x_bar_mid = 0.5 * (ox + gx)
    y_foot_mid = 0.5 * (M_ORANGE_Y_FOOT + M_GREY_Y_FOOT)
    y_peak_mid = 0.5 * (M_ORANGE_Y_PEAK + (M_ORANGE_Y_V - gx)) - 0.02
    y_v_mid = 0.5 * (M_ORANGE_Y_V + M_GREY_Y_V)

    waypoints = np.array([
        [-0.90, y_foot_mid],
        [-x_bar_mid, y_foot_mid],
        [-x_bar_mid, y_peak_mid],
        [0.0, y_v_mid],
        [x_bar_mid, y_peak_mid],
        [x_bar_mid, y_foot_mid],
        [0.90, y_foot_mid],
    ], dtype=np.float32)

    diffs = np.diff(waypoints, axis=0)
    lens = np.hypot(diffs[:, 0], diffs[:, 1])
    cum = np.concatenate(([0.0], np.cumsum(lens)))
    ts = np.linspace(0.0, cum[-1], n_pts)
    out = np.empty((n_pts, 2), dtype=np.float32)
    for i, d in enumerate(ts):
        idx = int(np.searchsorted(cum, d, side="right") - 1)
        idx = max(0, min(idx, len(lens) - 1))
        f = (d - cum[idx]) / max(lens[idx], 1e-8)
        out[i] = waypoints[idx] * (1.0 - f) + waypoints[idx + 1] * f
    return out


# =============================================================================
# Botanical Petal & Scene Element Definitions
# =============================================================================

@dataclass
class PetalSpec:
    idx: int
    ring: int                 # 0 = outer (12), 1 = mid (10), 2 = inner (8)
    group: str                # 'orange', 'grey', 'white'
    angle: float              # radians (screen coords: 0=right, -pi/2=up, +pi/2=down)
    length: float             # normalized to R_logo
    width: float              # half-width normalized to R_logo
    base_offset: float        # distance from flower center where petal attaches
    tip_curl: float           # organic asymmetry / tip pinch
    ruffle_amp: float         # delicate petal edge wave
    ruffle_freq: float
    bloom_delay: float        # staggered unfurling time offset
    sway_phase: float         # wind phase
    morph_delay: float        # slight organic stagger during morph
    swirl_dir: float          # swirl direction/magnitude during morph
    flower_contour: np.ndarray     # (CONTOUR_N, 2) in normalized logo units at full bloom
    target_contour: np.ndarray     # (CONTOUR_N, 2) in normalized logo units (aligned!)
    flower_centroid: np.ndarray    # (2,)
    target_centroid: np.ndarray    # (2,)
    has_dewdrop: bool
    dew_s: float              # longitudinal position on petal [0.4..0.75]
    dew_w: float              # lateral position on petal [-0.35..0.35]
    dew_r: float              # relative droplet radius


def generate_botanical_petal_contour(
    angle: float,
    length: float,
    half_width: float,
    base_offset: float,
    tip_curl: float,
    ruffle_amp: float,
    ruffle_freq: float,
    open_factor: float = 1.0,
) -> np.ndarray:
    """
    Generate an organic, lush, lotus/dahlia-style petal contour in normalized coordinates.
    Returns (CONTOUR_N, 2) points around the perimeter.
    """
    # Longitudinal parameter s from 0 (base) to 1 (tip) along both sides
    half_n = CONTOUR_N // 2
    # Slightly denser sampling near tip and base via cosine spacing
    u = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, half_n + 1)))

    # Width profile: narrow tapered base -> lush broad rounded lotus belly -> graceful softly-pointed tip
    w_prof = (np.sin(math.pi * (u ** 0.70)) ** 0.76) * (1.0 + 0.16 * np.sin(math.pi * u))
    # Subtle organic petal edge ruffle (zero at base and tip)
    ruffle = ruffle_amp * np.sin(ruffle_freq * math.pi * u) * (np.sin(math.pi * u) ** 1.6)

    # Bloom opening scales length and width dramatically (tight glowing bud -> wide open lotus!)
    eff_len = length * (0.16 + 0.84 * open_factor)
    eff_w = half_width * (0.26 + 0.74 * open_factor)

    # Upper/left side (0 -> 1) and lower/right side (1 -> 0)
    along_pos = base_offset * (0.20 + 0.80 * open_factor) + u * eff_len
    curl_lat = tip_curl * (u ** 2.4) * eff_len * 0.14

    lat_left = (w_prof + ruffle) * eff_w + curl_lat
    lat_right = -(w_prof - ruffle * 0.7) * eff_w + curl_lat

    # Construct closed perimeter without duplicating tip/base
    xs_local = np.concatenate([along_pos[:-1], along_pos[:0:-1]])
    ys_local = np.concatenate([lat_left[:-1], lat_right[:0:-1]])

    ca, sa = math.cos(angle), math.sin(angle)
    gx = xs_local * ca - ys_local * sa
    gy = xs_local * sa + ys_local * ca
    pts = np.stack([gx, gy], axis=1).astype(np.float32)
    return resample_closed_polygon(pts, CONTOUR_N)


def build_all_petals() -> List[PetalSpec]:
    """Build all 30 layered petals and pair each 1-to-1 with its Monero target slice."""
    orange_targets = build_monero_orange_slices()   # 14 slices (left-to-right)
    grey_targets = build_monero_grey_slices()       # 8 slices (left-to-right)
    white_targets = build_monero_white_m_slices()   # 8 segments (left-to-right)

    raw_petals = []

    # --- Ring 0: Outer Ring (12 broad lush petals) ---
    # Angles symmetric around vertical axis (-90 deg = up, +90 deg = down)
    for k in range(12):
        deg = -165.0 + k * 30.0  # -165, -135, -105, -75, -45, -15, 15, 45, 75, 105, 135, 165
        ang = math.radians(deg)
        # Lower 4 petals (+45, +75, +105, +135) -> grey; other 8 -> orange
        group = "grey" if (35.0 <= deg <= 145.0) else "orange"
        raw_petals.append(dict(
            ring=0, group=group, angle=ang,
            length=1.08 + 0.04 * math.sin(k * 2.1),
            width=0.335 + 0.015 * math.cos(k * 1.7),
            base_offset=0.14,
            tip_curl=0.22 * math.sin(k * 1.9 + 0.4),
            ruffle_amp=0.055,
            ruffle_freq=3.0,
            bloom_delay=0.04 * abs(math.cos(ang)),
            sway_phase=k * 0.73,
        ))

    # --- Ring 1: Mid Ring (10 sculptural cupped petals) ---
    # Angles: -144, -108, -72, -36, 0, +36, +72, +108, +144, +180 (perfectly symmetric!)
    mid_degs = [-144.0, -108.0, -72.0, -36.0, 0.0, 36.0, 72.0, 108.0, 144.0, 180.0]
    for k, deg in enumerate(mid_degs):
        ang = math.radians(deg)
        group = "grey" if (30.0 <= deg <= 150.0) else "orange"
        raw_petals.append(dict(
            ring=1, group=group, angle=ang,
            length=0.88 + 0.03 * math.cos(k * 2.3),
            width=0.295 + 0.012 * math.sin(k * 1.5),
            base_offset=0.11,
            tip_curl=-0.18 * math.sin(k * 2.1 + 1.1),
            ruffle_amp=0.045,
            ruffle_freq=2.5,
            bloom_delay=0.18 + 0.05 * abs(math.cos(ang)),
            sway_phase=k * 0.91 + 1.4,
        ))

    # --- Ring 2: Inner Crown Ring (8 luminous golden-orange heart petals -> White M!) ---
    # Angles symmetric left/right:
    # Left 4: +157.5, -157.5, -112.5, +112.5 ... wait order nicely by x
    inner_degs = [157.5, -157.5, -112.5, -67.5, -22.5, 22.5, 67.5, 112.5]
    for k, deg in enumerate(inner_degs):
        ang = math.radians(deg)
        raw_petals.append(dict(
            ring=2, group="white", angle=ang,
            length=0.64 + 0.025 * math.sin(k * 2.5),
            width=0.235,
            base_offset=0.075,
            tip_curl=0.15 * math.cos(k * 1.8),
            ruffle_amp=0.032,
            ruffle_freq=2.0,
            bloom_delay=0.38 + 0.04 * (k % 4),
            sway_phase=k * 1.15 + 2.7,
        ))

    # Build full-bloom contours first so we know centroids for optimal 1-to-1 matching
    for p in raw_petals:
        c = generate_botanical_petal_contour(
            p["angle"], p["length"], p["width"], p["base_offset"],
            p["tip_curl"], p["ruffle_amp"], p["ruffle_freq"], open_factor=1.0
        )
        p["flower_contour"] = c
        p["flower_centroid"] = c.mean(axis=0)

    # Optimal 1-to-1 pairing within each group by sorting along x (and angular order)
    # This guarantees clean mirror-symmetric motion with minimal crossing!
    def pair_group(group_name: str, targets: List[np.ndarray]) -> List[Tuple[dict, np.ndarray]]:
        gp = [p for p in raw_petals if p["group"] == group_name]
        assert len(gp) == len(targets), f"Mismatch in {group_name}: {len(gp)} vs {len(targets)}"

        # Compute target centroids
        t_cents = [t.mean(axis=0) for t in targets]

        if group_name == "white":
            # Pair left-half inner petals with left 4 M segments, right-half with right 4
            # Targets 0..3: left foot, left pillar low, left pillar high, left diag
            # Targets 4..7: right diag, right pillar high, right pillar low, right foot
            # Match by brute-force minimum cost on left 4 (only 4!=24 perms) & right 4!
            left_p = [p for p in gp if p["flower_centroid"][0] < 0]
            right_p = [p for p in gp if p["flower_centroid"][0] >= 0]
            from itertools import permutations
            def best_match(plist, tlist, tc_list):
                best = None
                best_cost = float("inf")
                for perm in permutations(range(len(plist))):
                    cost = sum(
                        float(np.sum((plist[i]["flower_centroid"] - tc_list[perm[i]]) ** 2))
                        for i in range(len(plist))
                    )
                    if cost < best_cost:
                        best_cost = cost
                        best = [(plist[i], tlist[perm[i]]) for i in range(len(plist))]
                return best
            return best_match(left_p, targets[:4], t_cents[:4]) + best_match(right_p, targets[4:], t_cents[4:])
        else:
            # Sort left-to-right by angular coordinate around top/bottom + centroid x
            if group_name == "orange":
                # Sort by angle clockwise from bottom-left (+pi) through top (-pi/2) to bottom-right (0)
                def orange_key(pt_xy):
                    # angle from (0, +0.35) so leftmost wing is smallest, rightmost wing is largest
                    return math.atan2(pt_xy[1] - 0.35, pt_xy[0])  # in (-pi, 0] roughly
                # Actually simpler & strictly symmetric: sort by atan2(x, -(y - 0.32))!
                def sym_key_orange(xy):
                    return math.atan2(xy[0], -(xy[1] - 0.32))
                gp_sorted = sorted(gp, key=lambda p: sym_key_orange(p["flower_centroid"]))
                t_sorted = sorted(targets, key=lambda t: sym_key_orange(t.mean(axis=0)))
                return list(zip(gp_sorted, t_sorted))
            else:
                # Grey lower base: strictly left-to-right by x centroid!
                gp_sorted = sorted(gp, key=lambda p: p["flower_centroid"][0])
                t_sorted = sorted(targets, key=lambda t: t.mean(axis=0)[0])
                return list(zip(gp_sorted, t_sorted))

    paired = (
        pair_group("orange", orange_targets)
        + pair_group("grey", grey_targets)
        + pair_group("white", white_targets)
    )

    # Select 8 well-distributed petals to host glistening water dewdrops
    dew_indices = {2, 5, 9, 13, 15, 19, 23, 27}

    specs: List[PetalSpec] = []
    for idx, (p, target_raw) in enumerate(paired):
        fc = p["flower_contour"]
        tc = align_contours(fc, target_raw)
        fc_cent = fc.mean(axis=0)
        tc_cent = tc.mean(axis=0)

        # Ultra-smooth cohesive stagger so adjacent dome slices stay silky-continuous
        ring = p["ring"]
        if p["group"] == "orange":
            m_delay = 0.00 + 0.014 * abs(tc_cent[0])
        elif p["group"] == "grey":
            m_delay = 0.01 + 0.014 * abs(tc_cent[0])
        else:
            m_delay = 0.015 + 0.012 * abs(tc_cent[0])

        # Synchronized cohesive clockwise vortex swirl across all 30 petals!
        swirl_mag = 0.52

        has_dew = idx in dew_indices
        specs.append(PetalSpec(
            idx=idx,
            ring=ring,
            group=p["group"],
            angle=p["angle"],
            length=p["length"],
            width=p["width"],
            base_offset=p["base_offset"],
            tip_curl=p["tip_curl"],
            ruffle_amp=p["ruffle_amp"],
            ruffle_freq=p["ruffle_freq"],
            bloom_delay=p["bloom_delay"],
            sway_phase=p["sway_phase"],
            morph_delay=m_delay,
            swirl_dir=swirl_mag,
            flower_contour=fc,
            target_contour=tc,
            flower_centroid=fc_cent,
            target_centroid=tc_cent,
            has_dewdrop=has_dew,
            dew_s=0.56 + 0.16 * ((idx * 37) % 10) / 10.0,
            dew_w=-0.24 + 0.48 * ((idx * 53) % 10) / 10.0,
            dew_r=0.028 + 0.012 * ((idx * 19) % 5) / 4.0,
        ))

    # Draw order: Ring 0 (outer) back -> Ring 1 (mid) -> Ring 2 (inner) front
    specs.sort(key=lambda sp: (sp.ring, sp.idx))
    return specs


# =============================================================================
# Precomputed Scene State (Deterministic Particles, Florets, Background)
# =============================================================================

class SceneAssets:
    def __init__(self, size: int):
        self.size = size
        self.cx = size * 0.5
        self.cy = size * 0.50
        self.r_logo = size * 0.295

        self.petals = build_all_petals()
        self.orange_master = build_monero_orange_master()
        self.grey_master = build_monero_grey_master()
        self.white_m_master = build_monero_white_m_master()
        self.m_skeleton = build_monero_m_skeleton(180)

        # Precompute pixel grid for background & lighting effects
        yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
        self.nx = (xx - self.cx) / self.r_logo
        self.ny = (yy - self.cy) / self.r_logo
        self.nr = np.hypot(self.nx, self.ny)

        # Base dark obsidian-velvet radial backdrop + subtle vignette
        # Center warmer charcoal-umber, outer edges deep midnight obsidian
        r_screen = np.hypot((xx - size * 0.5) / (size * 0.68), (yy - size * 0.47) / (size * 0.68))
        bg_falloff = np.exp(-1.55 * (r_screen ** 1.6))
        self.bg_base = np.zeros((size, size, 3), dtype=np.float32)
        self.bg_base[:, :, 0] = 7.0 + 20.0 * bg_falloff
        self.bg_base[:, :, 1] = 8.0 + 13.0 * bg_falloff
        self.bg_base[:, :, 2] = 13.0 + 10.0 * bg_falloff

        # Vignette multiplier
        self.vignette = np.clip(1.04 - 0.28 * (r_screen ** 2.1), 0.58, 1.0).astype(np.float32)

        # Warm ambient aura profile centered on flower/emblem
        self.aura_wide = np.exp(-0.55 * (self.nr ** 2)).astype(np.float32)
        self.aura_tight = np.exp(-2.10 * ((self.nr - 0.85) ** 2)).astype(np.float32)
        self.circle_mask_sdf = self.nr  # exact normalized distance from emblem center

        # Precompute crisp 2x supersampled master Monero layer masks
        self._build_master_monero_masks()

        # Deterministic random generator for botanical details & particles
        rng = np.random.default_rng(20260418)

        # 85 Fibonacci phyllotaxis florets in flower center
        n_florets = 85
        golden_angle = math.pi * (3.0 - math.sqrt(5.0))
        ks = np.arange(n_florets, dtype=np.float32)
        r_fl = 0.215 * np.sqrt((ks + 0.5) / n_florets)
        th_fl = ks * golden_angle
        self.floret_x = r_fl * np.cos(th_fl)
        self.floret_y = r_fl * np.sin(th_fl)
        self.floret_r = (0.014 + 0.011 * (ks / n_florets))
        self.floret_norm = ks / n_florets
        # Target point on M skeleton for each floret
        skel_idx = np.linspace(0, len(self.m_skeleton) - 1, n_florets).astype(int)
        self.floret_m_target = self.m_skeleton[skel_idx]
        self.floret_burst_ang = rng.uniform(0, 2 * math.pi, n_florets).astype(np.float32)
        self.floret_burst_spd = rng.uniform(0.35, 1.35, n_florets).astype(np.float32)

        # 24 delicate curved stamens radiating from center
        n_stamens = 24
        st_th = np.linspace(0, 2 * math.pi, n_stamens, endpoint=False) + rng.uniform(-0.07, 0.07, n_stamens)
        self.stamen_ang = st_th.astype(np.float32)
        self.stamen_len = rng.uniform(0.24, 0.34, n_stamens).astype(np.float32)
        self.stamen_curve = rng.uniform(-0.22, 0.22, n_stamens).astype(np.float32)
        self.stamen_m_idx = np.linspace(0, len(self.m_skeleton) - 1, n_stamens).astype(int)

        # 95 ambient pollen / bokeh / ember particles
        n_part = 95
        self.p_x0 = rng.uniform(-1.9, 1.9, n_part).astype(np.float32)
        self.p_y0 = rng.uniform(-1.7, 1.9, n_part).astype(np.float32)
        self.p_speed = rng.uniform(0.05, 0.18, n_part).astype(np.float32)
        self.p_phase = rng.uniform(0, 2 * math.pi, n_part).astype(np.float32)
        self.p_size = rng.uniform(1.5, 6.5, n_part).astype(np.float32)
        self.p_depth = rng.uniform(0.25, 1.0, n_part).astype(np.float32)  # bokeh vs sharp
        self.p_warmth = rng.uniform(0.0, 1.0, n_part).astype(np.float32)

        # 70 crystallization burst sparks emitted at t = 6.35s
        n_burst = 75
        b_ang = rng.uniform(0, 2 * math.pi, n_burst).astype(np.float32)
        self.b_ang = b_ang
        self.b_r0 = rng.uniform(0.94, 1.03, n_burst).astype(np.float32)
        self.b_spd = rng.uniform(0.32, 1.15, n_burst).astype(np.float32)
        self.b_size = rng.uniform(1.6, 4.4, n_burst).astype(np.float32)
        self.b_white = rng.uniform(0.0, 1.0, n_burst) > 0.65

        # 65 stem/leaf dissolve dust particles (emitted along stem & leaves during t=3.3..4.3)
        n_stem_p = 65
        self.sp_u = rng.uniform(0.0, 1.0, n_stem_p).astype(np.float32)   # position along stem/leaves
        self.sp_kind = rng.integers(0, 3, n_stem_p)  # 0=stem, 1=left leaf, 2=right leaf
        self.sp_spread = rng.uniform(-0.18, 0.18, n_stem_p).astype(np.float32)
        self.sp_phase = rng.uniform(0, 2 * math.pi, n_stem_p).astype(np.float32)
        self.sp_size = rng.uniform(1.8, 4.2, n_stem_p).astype(np.float32)

        # Fonts for typography
        self.font_title = self._load_font(["bahnschrift.ttf", "segoeuib.ttf", "arialbd.ttf"], int(size * 0.056))
        self.font_sub = self._load_font(["bahnschrift.ttf", "segoeui.ttf", "arial.ttf"], int(size * 0.021))

    def _load_font(self, candidates: List[str], px: int) -> ImageFont.FreeTypeFont:
        win_fonts = Path(r"C:\Windows\Fonts")
        for name in candidates:
            p = win_fonts / name
            if p.exists():
                try:
                    return ImageFont.truetype(str(p), px)
                except OSError:
                    pass
        return ImageFont.load_default()

    def _rasterize_norm_poly(self, poly_norm: np.ndarray, supersample: int = 2) -> np.ndarray:
        """Rasterize a normalized polygon onto a full-canvas float32 mask in [0, 1]."""
        s = self.size * supersample
        img = Image.new("L", (s, s), 0)
        draw = ImageDraw.Draw(img)
        pts = [
            ((self.cx + float(x) * self.r_logo) * supersample,
             (self.cy + float(y) * self.r_logo) * supersample)
            for x, y in poly_norm
        ]
        draw.polygon(pts, fill=255)
        if supersample > 1:
            img = img.resize((self.size, self.size), Image.Resampling.LANCZOS)
        return np.asarray(img, dtype=np.float32) / 255.0

    def _build_master_monero_masks(self) -> None:
        """Precompute 2x supersampled master masks for the official Monero emblem."""
        self.mask_orange_master = self._rasterize_norm_poly(self.orange_master, supersample=2)
        self.mask_grey_master = self._rasterize_norm_poly(self.grey_master, supersample=2)
        # Circle disc mask
        s = self.size * 2
        img = Image.new("L", (s, s), 0)
        draw = ImageDraw.Draw(img)
        r = self.r_logo * 2.0
        cx2, cy2 = self.cx * 2.0, self.cy * 2.0
        draw.ellipse([cx2 - r, cy2 - r, cx2 + r, cy2 + r], fill=255)
        img = img.resize((self.size, self.size), Image.Resampling.LANCZOS)
        self.mask_circle_master = np.asarray(img, dtype=np.float32) / 255.0
        # Exact white M mask = circle minus orange minus grey (zero seams!)
        self.mask_white_m_master = np.clip(
            self.mask_circle_master - self.mask_orange_master - self.mask_grey_master,
            0.0, 1.0
        )

    def to_px(self, x_norm: float, y_norm: float, y_shift: float = 0.0) -> Tuple[float, float]:
        return (self.cx + x_norm * self.r_logo, self.cy + (y_norm + y_shift) * self.r_logo)


# =============================================================================
# Vectorized Shaded Petal & Botanical Renderers
# =============================================================================

def render_shaded_polygon_onto(
    canvas: np.ndarray,
    poly_px: np.ndarray,
    axis_origin_px: Tuple[float, float],
    axis_angle: float,
    petal_len_px: float,
    petal_half_w_px: float,
    group: str,
    ring: int,
    color_morph: float,
    vein_strength: float,
    emissive_seam: float,
    shadow_alpha: float = 0.24,
) -> None:
    """
    Rasterize a single detailed botanical/morphing petal onto canvas (H, W, 3) float32
    with 2x supersampled edges, 3D multi-stop shading, botanical veins, cast shadow,
    and seamless color metamorphosis into Monero orange / charcoal / white!
    """
    H, W, _ = canvas.shape
    xs = poly_px[:, 0]
    ys = poly_px[:, 1]

    pad = 14
    x0 = max(0, int(math.floor(float(xs.min()))) - pad)
    y0 = max(0, int(math.floor(float(ys.min()))) - pad)
    x1 = min(W, int(math.ceil(float(xs.max()))) + pad)
    y1 = min(H, int(math.ceil(float(ys.max()))) + pad)
    bw, bh = x1 - x0, y1 - y0
    if bw <= 2 or bh <= 2:
        return

    # 2x supersampled local polygon mask
    ss = 2
    m_img = Image.new("L", (bw * ss, bh * ss), 0)
    draw = ImageDraw.Draw(m_img)
    pts_local = [((float(x) - x0) * ss, (float(y) - y0) * ss) for x, y in poly_px]
    draw.polygon(pts_local, fill=255)
    mask_pil = m_img.resize((bw, bh), Image.Resampling.BILINEAR)
    mask = np.asarray(mask_pil, dtype=np.float32) / 255.0

    # Soft cast shadow underneath petal (fades out as morph completes)
    eff_shadow = shadow_alpha * (1.0 - color_morph * 0.92)
    if eff_shadow > 0.01:
        sh_pil = mask_pil.filter(ImageFilter.GaussianBlur(radius=4.5))
        sh = np.asarray(sh_pil, dtype=np.float32) / 255.0
        # Slight downward-right shadow offset
        ox, oy = 3, 5
        sx0 = max(0, x0 + ox)
        sy0 = max(0, y0 + oy)
        sx1 = min(W, x1 + ox)
        sy1 = min(H, y1 + oy)
        if sx1 > sx0 and sy1 > sy0:
            sh_crop = sh[(sy0 - y0 - oy):(sy1 - y0 - oy), (sx0 - x0 - ox):(sx1 - x0 - ox)]
            dark = 1.0 - eff_shadow * sh_crop[:, :, None]
            canvas[sy0:sy1, sx0:sx1] *= dark

    # Local coordinate grids in petal axis frame
    gy, gx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    dx = gx - axis_origin_px[0]
    dy = gy - axis_origin_px[1]
    ca, sa = math.cos(axis_angle), math.sin(axis_angle)
    along = dx * ca + dy * sa
    across = -dx * sa + dy * ca

    inv_len = 1.0 / max(petal_len_px, 1.0)
    inv_hw = 1.0 / max(petal_half_w_px, 1.0)
    s = np.clip(along * inv_len, 0.0, 1.0)         # 0 at base -> 1 at tip
    w = np.clip(across * inv_hw, -1.2, 1.2)        # -1..+1 across width
    aw = np.abs(w)

    # --- Rich Multi-Stop Botanical Monero-Orange Gradient ---
    # Deep velvety vermilion-crimson base -> lush Monero #FF6600 tangerine -> warm golden-amber tip
    ring_lift = 1.0 + 0.065 * ring
    c_base = np.array([152.0, 24.0, 2.0], dtype=np.float32) * (0.88 + 0.14 * ring)
    c_mid = np.array([255.0, 96.0, 0.0], dtype=np.float32)
    c_hi = np.array([255.0, 142.0, 18.0], dtype=np.float32)
    c_tip = np.array([255.0, 198.0, 74.0], dtype=np.float32)

    # Piecewise smooth gradient along s
    t1 = np.clip(s / 0.42, 0.0, 1.0)[:, :, None]
    t2 = np.clip((s - 0.42) / 0.36, 0.0, 1.0)[:, :, None]
    t3 = np.clip((s - 0.78) / 0.22, 0.0, 1.0)[:, :, None]
    bot_col = c_base * (1.0 - t1) + c_mid * t1
    bot_col = bot_col * (1.0 - t2) + c_hi * t2
    bot_col = bot_col * (1.0 - t3) + c_tip * t3

    # 3D cupped curvature shading across petal width + subtle top-left directional studio lighting
    cup = 0.87 + 0.17 * np.cos(np.clip(w, -1.0, 1.0) * (math.pi * 0.55))
    # Subtle studio light from top-left (-0.7, -0.7)
    dir_light = 1.0 + 0.10 * (-0.707 * ca - 0.707 * sa) * (0.35 + 0.65 * s)
    # Central petal fold highlight + slight velvet darkening right near outer lateral rim
    velvet = cup * dir_light * ring_lift
    bot_col *= velvet[:, :, None]

    # --- Fine Botanical Venation (translucent longitudinal & branching veins) ---
    if vein_strength > 0.01:
        # Central midrib vein (subtle warm gold highlight)
        midrib = np.exp(-((aw / 0.085) ** 2)) * (1.0 - 0.55 * s) * (0.4 + 0.6 * np.clip(s * 3.0, 0, 1))
        # Fine curving lateral veins fanning out along s
        vein_phase = (aw * 9.5 - s * 4.2) * math.pi
        side_veins = (np.maximum(0.0, np.cos(vein_phase)) ** 8) * np.sin(math.pi * s) * (1.0 - 0.35 * aw)
        # Micro-striations
        fine_ribs = (0.5 + 0.5 * np.cos(w * 28.0)) * 0.045 * np.sin(math.pi * s)

        vein_add = (midrib * 38.0 + side_veins * 22.0) * vein_strength
        vein_dark = (fine_ribs * 32.0) * vein_strength
        bot_col[:, :, 0] += vein_add * 1.0 - vein_dark * 0.4
        bot_col[:, :, 1] += vein_add * 0.72 - vein_dark * 0.7
        bot_col[:, :, 2] += vein_add * 0.25 - vein_dark * 0.2

        # Glowing energy pulse along central midrib right before morph starts!
        if emissive_seam > 0.01:
            energy = np.exp(-((aw / 0.11) ** 2)) * np.sin(math.pi * s) * emissive_seam
            bot_col[:, :, 0] += energy * 160.0
            bot_col[:, :, 1] += energy * 130.0
            bot_col[:, :, 2] += energy * 75.0

    # --- Luminous Rim Glint on Botanical Petals ---
    # Approximate inner edge glow via edge gradient of mask
    rim_factor = (1.0 - color_morph) * 0.35
    if rim_factor > 0.01:
        tip_glow = (s ** 2.6) * (0.4 + 0.6 * np.clip(aw, 0, 1)) * rim_factor
        bot_col[:, :, 0] += tip_glow * 70.0
        bot_col[:, :, 1] += tip_glow * 55.0
        bot_col[:, :, 2] += tip_glow * 25.0

    # --- Seamless Target Color Metamorphosis ---
    if color_morph > 0.001:
        if group == "orange":
            target_col = MONERO_ORANGE.reshape(1, 1, 3)
            # Subtle satin dome shading that smooths out cleanly
            final_col = bot_col * (1.0 - color_morph) + target_col * color_morph
        elif group == "grey":
            # Dramatic ember transition: orange -> fiery molten ember -> sleek Monero charcoal #4C4C4C
            ember_peak = math.sin(math.pi * color_morph)
            ember_col = np.array([195.0, 52.0, 8.0], dtype=np.float32).reshape(1, 1, 3)
            base_blend = bot_col * (1.0 - color_morph) + MONERO_GREY.reshape(1, 1, 3) * color_morph
            # Glowing molten rim during mid-cooling
            edge_heat = np.clip(1.0 - mask * 0.65, 0.0, 1.0) * ember_peak * 0.55
            final_col = base_blend * (1.0 - 0.35 * ember_peak) + ember_col * (0.35 * ember_peak + edge_heat[:, :, None])
        else:
            # Inner petals heat up from marigold-gold -> incandescent white-gold -> pure crisp white #FFFFFF!
            gold_boost = math.sin(math.pi * color_morph)
            warm_white = np.array([255.0, 236.0, 185.0], dtype=np.float32).reshape(1, 1, 3)
            final_col = bot_col * (1.0 - color_morph) + MONERO_WHITE.reshape(1, 1, 3) * color_morph
            final_col = final_col * (1.0 - 0.25 * gold_boost) + warm_white * (0.25 * gold_boost)
            # Slight incandescent core brightness during forging
            final_col += gold_boost * 24.0
    else:
        final_col = bot_col

    final_col = np.clip(final_col, 0.0, 255.0)
    alpha = mask[:, :, None]
    canvas[y0:y1, x0:x1] = canvas[y0:y1, x0:x1] * (1.0 - alpha) + final_col * alpha


def draw_dewdrop(
    canvas: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
    opacity: float,
) -> None:
    """Render a realistic translucent glistening water dewdrop with refraction & caustic."""
    if opacity <= 0.01 or radius < 1.5:
        return
    H, W, _ = canvas.shape
    pad = int(math.ceil(radius * 2.2)) + 2
    x0 = max(0, int(cx) - pad)
    y0 = max(0, int(cy) - pad)
    x1 = min(W, int(cx) + pad + 1)
    y1 = min(H, int(cy) + pad + 1)
    if x1 <= x0 or y1 <= y0:
        return

    gy, gx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    dx = (gx - cx) / radius
    dy = (gy - cy) / (radius * 0.88)  # subtly elliptical droplet
    r2 = dx * dx + dy * dy
    r = np.sqrt(r2)

    # Soft dark drop shadow offset slightly bottom-right
    sh_r2 = ((gx - (cx + radius * 0.28)) / (radius * 1.05)) ** 2 + ((gy - (cy + radius * 0.32)) / (radius * 0.92)) ** 2
    shadow = np.exp(-2.4 * sh_r2) * 0.42 * opacity
    region = canvas[y0:y1, x0:x1]
    region *= (1.0 - shadow[:, :, None])

    # Droplet body anti-aliased alpha
    aa = np.clip((1.0 - r) * (radius * 0.85) + 0.5, 0.0, 1.0) * opacity

    # Subtle internal refraction darkening near top-left + warm golden caustic crescent at bottom-right!
    top_dark = np.clip((-dx * 0.65 - dy * 0.65) * 0.5 + 0.25, 0.0, 1.0) * (r ** 1.2)
    region *= (1.0 - 0.30 * top_dark[:, :, None] * aa[:, :, None])

    # Bright warm inner caustic glow on bottom-right rim (light focused through water lens!)
    caustic = np.exp(-(((dx - 0.34) ** 2 + (dy - 0.36) ** 2) / 0.18)) * aa
    # Crisp pure-white top-left specular highlight pinpoint
    spec1 = np.exp(-(((dx + 0.34) ** 2 + (dy + 0.32) ** 2) / 0.055)) * aa
    spec2 = np.exp(-(((dx + 0.10) ** 2 + (dy + 0.48) ** 2) / 0.025)) * aa * 0.55

    # Thin glassy rim reflection
    rim = np.exp(-(((r - 0.92) / 0.10) ** 2)) * 0.22 * aa

    region[:, :, 0] += caustic * 120.0 + spec1 * 240.0 + spec2 * 180.0 + rim * 90.0
    region[:, :, 1] += caustic * 95.0 + spec1 * 240.0 + spec2 * 180.0 + rim * 75.0
    region[:, :, 2] += caustic * 35.0 + spec1 * 235.0 + spec2 * 175.0 + rim * 50.0
    np.clip(region, 0.0, 255.0, out=region)


def render_stem_and_leaves(
    canvas: np.ndarray,
    assets: SceneAssets,
    t: float,
    bloom_p: float,
    dissolve_p: float,
    y_shift: float,
) -> None:
    """
    Draw lush curved emerald botanical stem, 2 veined leaves, and 6 calyx sepals.
    Gracefully dissolves upward into dust during t = 3.3s -> 4.3s.
    """
    if dissolve_p >= 0.995:
        return
    S = assets.size
    R = assets.r_logo
    sway = math.sin(t * 1.45) * 0.035 * (1.0 - dissolve_p)

    # Render stem + leaves on a 2x supersampled RGBA overlay for ultra-clean curves
    overlay = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay, "RGBA")

    cx, cy = assets.cx, assets.cy + y_shift * R
    # Stem grows up from bottom of canvas to center of flower
    stem_grow = smoothstep(0.0, 1.15, t)
    n_seg = 40
    # Dissolve eats from the bottom (u=1) upward toward flower (u=0)
    vis_max_u = (1.0 - dissolve_p) * stem_grow
    if vis_max_u <= 0.01:
        return

    # Stem centerline points from flower base (u=0) down to bottom edge (u=1)
    us = np.linspace(0.0, 1.0, n_seg)
    stem_pts = []
    for u in us:
        # u=0 at flower center, u=1 at bottom of frame
        px = cx + R * (0.04 * math.sin(u * 2.5) + sway * (1.0 - u) * 1.3 - 0.07 * (u ** 1.4))
        py = cy + R * (0.10 + u * 2.05)
        stem_pts.append((px, py))

    # Draw 2 graceful veined leaves attached along stem
    def draw_leaf(attach_u: float, side: float, leaf_len: float, leaf_w: float, tilt: float):
        if attach_u > vis_max_u:
            return
        leaf_unfold = smoothstep(0.35 + attach_u * 0.4, 1.55 + attach_u * 0.4, t)
        leaf_fade = clamp((vis_max_u - attach_u) * 5.0)
        if leaf_unfold <= 0.01 or leaf_fade <= 0.01:
            return
        idx_f = attach_u * (n_seg - 1)
        i0 = min(n_seg - 2, int(idx_f))
        frac = idx_f - i0
        ax = lerp(stem_pts[i0][0], stem_pts[i0 + 1][0], frac)
        ay = lerp(stem_pts[i0][1], stem_pts[i0 + 1][1], frac)

        ang = tilt + side * (0.14 * (1.0 - leaf_unfold) + sway * 1.6)
        L = leaf_len * R * leaf_unfold
        W = leaf_w * R * leaf_unfold

        ca, sa = math.cos(ang), math.sin(ang)
        left_edge = []
        right_edge = []
        spine = []
        for k in range(21):
            s_v = k / 20.0
            # Graceful leaf silhouette with gentle arch
            arch = -0.14 * L * (s_v ** 1.8) * side
            wid = W * (math.sin(math.pi * (s_v ** 0.72)) ** 0.9) * (1.0 + 0.08 * math.sin(s_v * 18.0))
            lx = s_v * L
            # Spine point
            spx = ax + lx * ca - arch * sa
            spy = ay + lx * sa + arch * ca
            spine.append((spx, spy))
            # Edge points
            left_edge.append((ax + lx * ca - (arch + wid) * sa, ay + lx * sa + (arch + wid) * ca))
            right_edge.append((ax + lx * ca - (arch - wid) * sa, ay + lx * sa + (arch - wid) * ca))

        poly = left_edge + right_edge[::-1]
        alpha_i = int(245 * leaf_fade)
        # Shaded darker half & sunlit upper half
        draw.polygon(poly, fill=(36, 86, 44, alpha_i))
        upper_half = left_edge + spine[::-1] if side < 0 else spine + right_edge[::-1]
        draw.polygon(upper_half, fill=(58, 122, 58, int(215 * leaf_fade)))
        # Delicate central midrib & branching lateral veins
        vein_col = (128, 185, 98, int(170 * leaf_fade))
        draw.line(spine, fill=vein_col, width=max(2, S // 420))
        for k in range(3, 18, 3):
            sx, sy = spine[k]
            ex1, ey1 = left_edge[min(19, k + 2)]
            ex2, ey2 = right_edge[min(19, k + 2)]
            draw.line([(sx, sy), (lerp(sx, ex1, 0.78), lerp(sy, ey1, 0.78))], fill=vein_col, width=max(1, S // 750))
            draw.line([(sx, sy), (lerp(sx, ex2, 0.78), lerp(sy, ey2, 0.78))], fill=vein_col, width=max(1, S // 750))

    draw_leaf(0.58, -1.0, 0.78, 0.22, math.radians(-156))
    draw_leaf(0.68, +1.0, 0.74, 0.21, math.radians(-24))

    # Draw shaded curved stem polygon
    max_idx = max(2, int(vis_max_u * (n_seg - 1)))
    vis_stem = stem_pts[:max_idx + 1]
    stem_fade = clamp(1.0 - max(0.0, dissolve_p - 0.75) * 4.0)
    a_stem = int(250 * stem_fade)
    stem_l, stem_r, stem_hi = [], [], []
    for i, (px, py) in enumerate(vis_stem):
        u = i / max(1, n_seg - 1)
        thick = R * (0.036 + 0.012 * u)
        stem_l.append((px - thick, py))
        stem_r.append((px + thick, py))
        stem_hi.append((px - thick * 0.25, py))
    if len(stem_l) >= 2:
        draw.polygon(stem_l + stem_r[::-1], fill=(38, 88, 42, a_stem))
        draw.line(stem_hi, fill=(102, 162, 80, int(190 * stem_fade)), width=max(2, int(R * 0.022)))

    # 6 pointed botanical calyx sepals peeking right behind the outer orange petals
    sepal_vis = smoothstep(0.0, 0.7, bloom_p) * (1.0 - smoothstep(0.0, 0.55, dissolve_p))
    if sepal_vis > 0.01:
        for k in range(6):
            ang = math.radians(-150.0 + k * 60.0) + sway * 0.8
            L = R * 0.66 * (0.45 + 0.55 * sepal_vis)
            W = R * 0.14 * sepal_vis
            ca, sa = math.cos(ang), math.sin(ang)
            s_poly = []
            for j in range(13):
                sv = j / 12.0
                wid = W * math.sin(math.pi * (sv ** 0.65))
                s_poly.append((cx + sv * L * ca - wid * sa, cy + sv * L * sa + wid * ca))
            for j in range(11, 0, -1):
                sv = j / 12.0
                wid = -W * math.sin(math.pi * (sv ** 0.65))
                s_poly.append((cx + sv * L * ca - wid * sa, cy + sv * L * sa + wid * ca))
            draw.polygon(s_poly, fill=(46, 94, 42, int(220 * sepal_vis)))
            draw.line(
                [(cx, cy), (cx + L * 0.85 * ca, cy + L * 0.85 * sa)],
                fill=(96, 152, 74, int(165 * sepal_vis)),
                width=max(1, S // 600),
            )

    # Slightly soften & composite overlay onto canvas
    ov_arr = np.asarray(overlay, dtype=np.float32)
    alpha = (ov_arr[:, :, 3:4] / 255.0)
    canvas[:] = canvas * (1.0 - alpha) + ov_arr[:, :, :3] * alpha


def render_flower_center_and_stamens(
    canvas: np.ndarray,
    glow_buf: np.ndarray,
    assets: SceneAssets,
    t: float,
    bloom_p: float,
    morph_p: float,
    burst_t: float,
    y_shift: float,
) -> None:
    """
    Render the rich Fibonacci phyllotaxis floral center & 24 delicate golden stamens.
    During metamorphosis (morph_p > 0), florets & anthers stream smoothly along the
    Monero 'M' wireframe like molten light welding the monogram, then burst as sparks!
    """
    S = assets.size
    R = assets.r_logo
    cx, cy = assets.cx, assets.cy + y_shift * R

    # 1. Warm velvety floral receptacle disc (fades cleanly during mid-morph)
    disc_vis = smoothstep(0.05, 0.75, bloom_p) * (1.0 - smootherstep(0.18, 0.58, morph_p))
    if disc_vis > 0.01:
        r_disc = 0.24 * (0.45 + 0.55 * bloom_p)
        dist = np.hypot(assets.nx, assets.ny - y_shift)
        # Soft shaded espresso-amber heart disc
        disc_mask = np.clip((r_disc - dist) / 0.045 + 0.5, 0.0, 1.0) * disc_vis
        radial_grad = np.clip(dist / max(r_disc, 0.01), 0.0, 1.0)
        # Dark rich amber center -> warm golden rim
        dc0 = 58.0 + 135.0 * (radial_grad ** 1.6)
        dc1 = 22.0 + 75.0 * (radial_grad ** 1.5)
        dc2 = 6.0 + 16.0 * (radial_grad ** 1.8)
        m3 = disc_mask[:, :, None]
        canvas[:, :, 0] = canvas[:, :, 0] * (1.0 - disc_mask) + dc0 * disc_mask
        canvas[:, :, 1] = canvas[:, :, 1] * (1.0 - disc_mask) + dc1 * disc_mask
        canvas[:, :, 2] = canvas[:, :, 2] * (1.0 - disc_mask) + dc2 * disc_mask

    # 2. Delicate curved golden stamens (fade out gracefully into M-forge trails)
    stamen_vis = smoothstep(0.20, 0.90, bloom_p) * (1.0 - smootherstep(0.12, 0.52, morph_p))
    if stamen_vis > 0.01:
        ov = Image.new("RGBA", (S, S), (0, 0, 0, 0))
        dr = ImageDraw.Draw(ov, "RGBA")
        sway = math.sin(t * 2.1) * 0.05
        for i in range(len(assets.stamen_ang)):
            ang = float(assets.stamen_ang[i]) + sway * math.cos(i) + morph_p * 0.9
            slen = float(assets.stamen_len[i]) * R * (0.35 + 0.65 * bloom_p) * (1.0 + 0.3 * morph_p)
            crv = float(assets.stamen_curve[i]) * R
            r0 = 0.08 * R
            ca, sa = math.cos(ang), math.sin(ang)
            pts = []
            for j in range(10):
                u = j / 9.0
                d = r0 + u * slen
                bend = crv * (u ** 2)
                pts.append((cx + d * ca - bend * sa, cy + d * sa + bend * ca))
            dr.line(pts, fill=(255, 198, 86, int(190 * stamen_vis)), width=max(1, S // 620))
            # Glowing golden anther capsule at stamen tip
            tx, ty = pts[-1]
            ar = max(2.2, R * 0.016)
            dr.ellipse([tx - ar, ty - ar, tx + ar, ty + ar], fill=(255, 232, 132, int(245 * stamen_vis)))
            dr.ellipse([tx - ar * 0.45, ty - ar * 0.45, tx + ar * 0.45, ty + ar * 0.45],
                       fill=(255, 252, 220, int(240 * stamen_vis)))
        ov_arr = np.asarray(ov, dtype=np.float32)
        al = ov_arr[:, :, 3:4] / 255.0
        canvas[:] = canvas * (1.0 - al) + ov_arr[:, :, :3] * al
        glow_buf[:] += ov_arr[:, :, :3] * al * 0.45

    # 3. 85 Fibonacci Phyllotaxis Florets -> Stream onto the M wireframe -> Crystallize!
    floret_alpha = smoothstep(0.0, 0.55, bloom_p) * (1.0 - smootherstep(0.0, 1.3, burst_t))
    if floret_alpha > 0.01:
        ov = Image.new("RGBA", (S, S), (0, 0, 0, 0))
        gl = Image.new("RGBA", (S, S), (0, 0, 0, 0))
        dr = ImageDraw.Draw(ov, "RGBA")
        drg = ImageDraw.Draw(gl, "RGBA")

        spin = 0.08 * math.sin(t * 1.1) + (2.6 * morph_p * (1.0 - 0.5 * morph_p))
        c_sp, s_sp = math.cos(spin), math.sin(spin)
        stream_p = smootherstep(0.15, 0.92, morph_p)
        ignite = math.sin(math.pi * clamp(morph_p))

        for i in range(len(assets.floret_x)):
            # Flower phyllotaxis position
            fx0 = float(assets.floret_x[i]) * (0.38 + 0.62 * bloom_p)
            fy0 = float(assets.floret_y[i]) * (0.38 + 0.62 * bloom_p)
            fx = fx0 * c_sp - fy0 * s_sp
            fy = fx0 * s_sp + fy0 * c_sp

            # Target position on the Monero M centerline skeleton (rotated in lockstep with vortex!)
            mx0 = float(assets.floret_m_target[i, 0])
            my0 = float(assets.floret_m_target[i, 1])
            v_ang = math.sin(math.pi * clamp(morph_p)) * 0.52
            cv, sv = math.cos(v_ang), math.sin(v_ang)
            mx = mx0 * cv - my0 * sv
            my = mx0 * sv + my0 * cv

            # Curved swirl offset midway
            arc_swirl = math.sin(math.pi * stream_p) * 0.12 * (1.0 if (i % 2 == 0) else -1.0)
            nx = lerp(fx, mx, stream_p) + arc_swirl * math.cos(i * 0.7)
            ny = lerp(fy, my, stream_p) + arc_swirl * math.sin(i * 0.7)

            # Outward micro-burst after snap at t = 6.35s
            if burst_t > 0.0:
                ba = float(assets.floret_burst_ang[i])
                bd = float(assets.floret_burst_spd[i]) * ease_out_cubic(min(1.0, burst_t / 1.3)) * 0.45
                nx += math.cos(ba) * bd
                ny += math.sin(ba) * bd

            px = cx + nx * R
            py = cy + ny * R
            norm_k = float(assets.floret_norm[i])
            rad = float(assets.floret_r[i]) * R * (1.0 - 0.35 * stream_p) * (1.0 - 0.55 * clamp(burst_t / 1.3))
            if rad < 0.8:
                continue

            # Color: rich amber-gold in flower -> incandescent white-gold welding light during morph!
            cr = int(clamp(lerp(175.0 + 80.0 * norm_k, 255.0, max(stream_p, ignite)), 0, 255))
            cg = int(clamp(lerp(88.0 + 115.0 * norm_k, 245.0, max(stream_p * 0.9, ignite * 0.85)), 0, 255))
            cb = int(clamp(lerp(18.0 + 48.0 * norm_k, 210.0, stream_p * 0.92), 0, 255))
            al_i = int(245 * floret_alpha * (1.0 - 0.25 * stream_p if burst_t <= 0 else 1.0))

            dr.ellipse([px - rad, py - rad, px + rad, py + rad], fill=(cr, cg, cb, al_i))
            # Specular highlight dot on each floret during flower stage
            if stream_p < 0.5 and rad > 2.2:
                hr = rad * 0.42
                dr.ellipse(
                    [px - rad * 0.3 - hr, py - rad * 0.3 - hr, px - rad * 0.3 + hr, py - rad * 0.3 + hr],
                    fill=(255, 244, 190, int(190 * (1.0 - stream_p * 2.0) * floret_alpha)),
                )
            # Intense glow on welding florets during morph
            if ignite > 0.05 or burst_t > 0.0:
                gr = rad * (1.8 + 0.9 * ignite)
                ga = int(clamp((0.55 * ignite + 0.45 * (1.0 - clamp(burst_t))) * 220, 0, 255))
                drg.ellipse([px - gr, py - gr, px + gr, py + gr], fill=(255, 210, 110, ga))

        ov_arr = np.asarray(ov, dtype=np.float32)
        al = ov_arr[:, :, 3:4] / 255.0
        canvas[:] = canvas * (1.0 - al) + ov_arr[:, :, :3] * al

        gl_arr = np.asarray(gl, dtype=np.float32)
        gal = gl_arr[:, :, 3:4] / 255.0
        glow_buf[:] += gl_arr[:, :, :3] * gal


# =============================================================================
# Sacred Geometry, Shockwave, Sparks, Master Monero & Typography
# =============================================================================

def render_sacred_geometry_bg(
    canvas: np.ndarray,
    glow_buf: np.ndarray,
    assets: SceneAssets,
    t: float,
    morph_p: float,
    lock_p: float,
    y_shift: float,
) -> None:
    """Subtle orbital sacred-geometry halo & cryptographic rings behind flower/emblem."""
    S = assets.size
    R = assets.r_logo
    cx, cy = assets.cx, assets.cy + y_shift * R

    ov = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov, "RGBA")

    # Delicate expanding halo ring during morph; fades out completely once Monero icon locks
    ring_vis = (0.25 * smoothstep(0.6, 2.2, t) + 0.75 * math.sin(math.pi * clamp(morph_p))) * (1.0 - lock_p)
    ring_vis = clamp(ring_vis, 0.0, 1.0)
    if ring_vis > 0.01:
        r_outer = R * (1.28 - 0.14 * smootherstep(0.0, 1.0, morph_p) + 0.015 * math.sin(t * 1.5))
        al1 = int(58 * ring_vis)
        dr.ellipse([cx - r_outer, cy - r_outer, cx + r_outer, cy + r_outer],
                   outline=(255, 132, 36, al1), width=max(1, S // 720))

        # Second fine dashed/ticked orbital ring rotating slowly
        r_ticks = R * (1.36 - 0.12 * smootherstep(0.0, 1.0, morph_p))
        rot = t * 0.16 + morph_p * 1.1
        n_ticks = 72
        for k in range(n_ticks):
            a = rot + k * (2.0 * math.pi / n_ticks)
            is_major = (k % 6 == 0)
            tlen = R * (0.042 if is_major else 0.018)
            al_t = int((95 if is_major else 42) * ring_vis)
            x0 = cx + r_ticks * math.cos(a)
            y0 = cy + r_ticks * math.sin(a)
            x1 = cx + (r_ticks + tlen) * math.cos(a)
            y1 = cy + (r_ticks + tlen) * math.sin(a)
            dr.line([(x0, y0), (x1, y1)], fill=(255, 152, 58, al_t), width=max(1, S // 800))

        # Subtle hexagonal cryptographic ring peeking during peak morph
        hex_vis = math.sin(math.pi * clamp(morph_p)) * 0.85
        if hex_vis > 0.02:
            r_hex = R * (1.16 + 0.12 * (1.0 - hex_vis))
            h_rot = -t * 0.25 + math.pi / 6.0
            h_pts = [(cx + r_hex * math.cos(h_rot + k * math.pi / 3.0),
                      cy + r_hex * math.sin(h_rot + k * math.pi / 3.0)) for k in range(6)]
            dr.polygon(h_pts, outline=(255, 120, 24, int(92 * hex_vis)), width=max(1, S // 640))

    # Guide circle at exact R_logo illuminating as the petals lock onto the circular perimeter
    guide_vis = math.sin(math.pi * clamp(morph_p)) ** 1.2
    if guide_vis > 0.02:
        dr.ellipse([cx - R, cy - R, cx + R, cy + R],
                   outline=(255, 168, 72, int(130 * guide_vis)), width=max(2, S // 420))

    ov_arr = np.asarray(ov, dtype=np.float32)
    al = ov_arr[:, :, 3:4] / 255.0
    canvas[:] = np.clip(canvas + ov_arr[:, :, :3] * al, 0.0, 255.0)
    glow_buf[:] += ov_arr[:, :, :3] * al * 0.75


def render_bg_particles(
    canvas: np.ndarray,
    glow_buf: np.ndarray,
    assets: SceneAssets,
    t: float,
    morph_p: float,
    burst_t: float,
    y_shift: float,
) -> None:
    """Render soft ambient background pollen/bokeh/embers behind the flower, emblem & typography."""
    S = assets.size
    R = assets.r_logo
    cx, cy = assets.cx, assets.cy + y_shift * R

    ov = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    gl = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov, "RGBA")
    drg = ImageDraw.Draw(gl, "RGBA")

    # Fade out ambient background particles cleanly once Monero icon locks
    bg_fade = 1.0 - smootherstep(6.05, 6.85, t)
    if bg_fade <= 0.01:
        return

    vortex = math.sin(math.pi * clamp(morph_p))
    for i in range(len(assets.p_x0)):
        spd = float(assets.p_speed[i])
        ph = float(assets.p_phase[i])
        depth = float(assets.p_depth[i])
        warmth = float(assets.p_warmth[i])

        # Gentle upward organic curl drift (wrapped smoothly)
        x = float(assets.p_x0[i]) + 0.16 * math.sin(t * 0.65 + ph)
        y = ((float(assets.p_y0[i]) - t * spd + 1.9) % 3.8) - 1.9

        # During morph, pull particles into a cohesive orbital vortex around the emblem
        if vortex > 0.01:
            ang = math.atan2(y, x) + vortex * (0.95 / (0.5 + math.hypot(x, y)))
            rad = math.hypot(x, y) * (1.0 - 0.22 * vortex)
            x = rad * math.cos(ang)
            y = rad * math.sin(ang)

        # Gentle push outward after crystallization shockwave
        if burst_t > 0.0:
            ang = math.atan2(y, x)
            push = 0.26 * ease_out_cubic(min(1.0, burst_t / 1.4)) / (0.55 + math.hypot(x, y))
            x += math.cos(ang) * push
            y += math.sin(ang) * push

        px = cx + x * R
        py = cy + y * R
        if px < -20 or px > S + 20 or py < -20 or py > S + 20:
            continue

        # Gently dim background particles directly behind typography zone after reveal
        typo_dim = 1.0
        if t > 6.5 and py > assets.cy + R * 1.15 and abs(px - cx) < R * 1.25:
            typo_dim = 0.30

        twinkle = 0.45 + 0.55 * (0.5 + 0.5 * math.sin(t * (2.2 + spd * 8.0) + ph))
        rad_px = float(assets.p_size[i]) * (S / 1080.0) * (0.65 + 0.55 * depth)
        post = smoothstep(4.5, 6.8, t)
        cr = 255
        cg = int(lerp(lerp(180, 228, warmth), lerp(108, 170, warmth), post))
        cb = int(lerp(lerp(52, 120, warmth), lerp(12, 65, warmth), post))
        al_p = int(clamp((128 * depth + 48) * twinkle * typo_dim * bg_fade, 0, 225))

        dr.ellipse([px - rad_px, py - rad_px, px + rad_px, py + rad_px], fill=(cr, cg, cb, al_p))
        gr = rad_px * (2.2 if depth < 0.55 else 1.55)
        drg.ellipse([px - gr, py - gr, px + gr, py + gr], fill=(cr, cg, cb, int(al_p * 0.65)))

    ov_arr = np.asarray(ov, dtype=np.float32)
    al = ov_arr[:, :, 3:4] / 255.0
    canvas[:] = np.clip(canvas * (1.0 - al * 0.5) + ov_arr[:, :, :3] * al, 0.0, 255.0)
    gl_arr = np.asarray(gl, dtype=np.float32)
    gal = gl_arr[:, :, 3:4] / 255.0
    glow_buf[:] += gl_arr[:, :, :3] * gal


def render_fg_effects(
    canvas: np.ndarray,
    glow_buf: np.ndarray,
    assets: SceneAssets,
    t: float,
    dissolve_p: float,
    burst_t: float,
    y_shift: float,
) -> None:
    """Render foreground stem-dissolve stardust, crystallization shockwave & burst sparks."""
    S = assets.size
    R = assets.r_logo
    cx, cy = assets.cx, assets.cy + y_shift * R

    has_stem_dust = (3.25 < t < 5.45)
    has_burst = (0.0 < burst_t < 2.2)
    if not has_stem_dust and not has_burst:
        return

    ov = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    gl = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov, "RGBA")
    drg = ImageDraw.Draw(gl, "RGBA")

    # 1. Stem & leaf dissolve stardust (t = 3.25s .. 5.35s)
    if has_stem_dust:
        dt_stem = t - 3.25
        if 0.0 < dt_stem < 2.1:
            for i in range(len(assets.sp_u)):
                u = float(assets.sp_u[i])
                release_t = (1.0 - u) * 0.85
                age = dt_stem - release_t
                if age <= 0.0 or age > 1.25:
                    continue
                life = age / 1.25
                fade = math.sin(math.pi * life)
                kind = int(assets.sp_kind[i])
                spr = float(assets.sp_spread[i])
                ph = float(assets.sp_phase[i])
                if kind == 0:
                    x0_n = 0.04 * math.sin(u * 2.5) - 0.07 * (u ** 1.4) + spr * 0.25
                    y0_n = 0.10 + u * 1.95
                elif kind == 1:
                    x0_n = -0.10 - u * 0.65
                    y0_n = 1.25 - u * 0.30 + spr * 0.4
                else:
                    x0_n = 0.06 + u * 0.60
                    y0_n = 1.45 - u * 0.26 + spr * 0.4

                e = ease_in_out_cubic(life)
                x = lerp(x0_n, 0.35 * math.cos(ph + life * 3.0), e * 0.85)
                y = lerp(y0_n, 0.25 * math.sin(ph + life * 3.0), e * 0.85) - 0.25 * life
                px = cx + x * R
                py = cy + y * R
                rp = float(assets.sp_size[i]) * (S / 1080.0) * (1.0 - 0.35 * life)

                cr = int(lerp(95, 255, e))
                cg = int(lerp(185, 138, e))
                cb = int(lerp(92, 24, e))
                al_s = int(230 * fade)
                dr.ellipse([px - rp, py - rp, px + rp, py + rp], fill=(cr, cg, cb, al_s))
                drg.ellipse([px - rp * 2.0, py - rp * 2.0, px + rp * 2.0, py + rp * 2.0],
                            fill=(cr, cg, cb, int(al_s * 0.7)))

    # 2. Crystallization shockwave ring & micro-spark burst at t = 6.35s
    if has_burst:
        if burst_t < 1.35:
            p_ring = ease_out_cubic(burst_t / 1.35)
            ring_r = R * (1.00 + 0.68 * p_ring)
            ring_al = (1.0 - p_ring) ** 1.6
            w_ring = max(1, int((S / 170.0) * (1.0 - 0.65 * p_ring)))
            dr.ellipse([cx - ring_r, cy - ring_r, cx + ring_r, cy + ring_r],
                       outline=(255, 152, 52, int(235 * ring_al)), width=w_ring)
            drg.ellipse([cx - ring_r, cy - ring_r, cx + ring_r, cy + ring_r],
                        outline=(255, 118, 18, int(240 * ring_al)), width=max(2, w_ring + 3))
        if burst_t < 0.85:
            p2 = ease_out_cubic(burst_t / 0.85)
            r2 = R * (0.98 + 0.38 * p2)
            a2 = (1.0 - p2) ** 1.8
            dr.ellipse([cx - r2, cy - r2, cx + r2, cy + r2],
                       outline=(255, 245, 225, int(195 * a2)), width=max(1, S // 420))

        spark_p = clamp(burst_t / 1.85)
        dist_f = ease_out_cubic(spark_p)
        fade_f = (1.0 - spark_p) ** 1.4
        for i in range(len(assets.b_ang)):
            ba = float(assets.b_ang[i])
            rad_n = float(assets.b_r0[i]) + float(assets.b_spd[i]) * dist_f * 0.78
            px = cx + math.cos(ba) * rad_n * R
            py = cy + math.sin(ba) * rad_n * R + 0.08 * (spark_p ** 2) * R
            rad_prev = max(float(assets.b_r0[i]), rad_n - float(assets.b_spd[i]) * 0.045 * (1.0 - spark_p))
            px0 = cx + math.cos(ba) * rad_prev * R
            py0 = cy + math.sin(ba) * rad_prev * R + 0.08 * (spark_p ** 2) * R

            is_w = bool(assets.b_white[i])
            col = (255, 248, 232) if is_w else (255, 134, 28)
            al_b = int(245 * fade_f)
            rp = float(assets.b_size[i]) * (S / 1080.0) * (1.0 - 0.5 * spark_p)
            dr.line([(px0, py0), (px, py)], fill=(*col, int(al_b * 0.7)), width=max(1, int(rp * 1.1)))
            dr.ellipse([px - rp, py - rp, px + rp, py + rp], fill=(*col, al_b))
            drg.ellipse([px - rp * 2.2, py - rp * 2.2, px + rp * 2.2, py + rp * 2.2],
                        fill=(*col, int(al_b * 0.75)))

    ov_arr = np.asarray(ov, dtype=np.float32)
    al = ov_arr[:, :, 3:4] / 255.0
    canvas[:] = np.clip(canvas * (1.0 - al * 0.65) + ov_arr[:, :, :3] * al, 0.0, 255.0)
    gl_arr = np.asarray(gl, dtype=np.float32)
    gal = gl_arr[:, :, 3:4] / 255.0
    glow_buf[:] += gl_arr[:, :, :3] * gal


def render_master_monero_emblem(
    canvas: np.ndarray,
    glow_buf: np.ndarray,
    assets: SceneAssets,
    t: float,
    blend_alpha: float,
    burst_t: float,
    y_shift: float,
) -> None:
    """
    Composite the razor-sharp 2x supersampled official Monero (XMR) emblem seamlessly
    over the locked morph slices, adding subtle metallic studio rim bevel & specular light sweeps!
    """
    if blend_alpha <= 0.001:
        return

    # Subtle levitation shift in pixels (integer/fractional shift of master masks)
    dy_px = int(round(y_shift * assets.r_logo))
    if dy_px != 0:
        m_orange = np.roll(assets.mask_orange_master, dy_px, axis=0)
        m_grey = np.roll(assets.mask_grey_master, dy_px, axis=0)
        m_white = np.roll(assets.mask_white_m_master, dy_px, axis=0)
        m_circle = np.roll(assets.mask_circle_master, dy_px, axis=0)
    else:
        m_orange = assets.mask_orange_master
        m_grey = assets.mask_grey_master
        m_white = assets.mask_white_m_master
        m_circle = assets.mask_circle_master

    # Pure official Monero colors with an ultra-subtle luxury studio depth gradient (~4-6%)
    ny_s = assets.ny - y_shift
    nx_s = assets.nx
    # Subtle top-left studio lighting across the coin face (keeps #FF6600/#4C4C4C unmistakably authentic!)
    studio = 1.0 + 0.055 * (-0.65 * nx_s - 0.75 * ny_s)

    emblem = np.zeros_like(canvas)
    # Upper orange (#FF6600)
    emblem[:, :, 0] += m_orange * np.clip(255.0 * studio, 0, 255)
    emblem[:, :, 1] += m_orange * np.clip(102.0 * studio, 0, 255)
    emblem[:, :, 2] += m_orange * np.clip(0.0 + 10.0 * np.maximum(0.0, studio - 1.0), 0, 255)

    # Lower charcoal grey (#4C4C4C)
    emblem[:, :, 0] += m_grey * np.clip(76.0 * studio, 0, 255)
    emblem[:, :, 1] += m_grey * np.clip(76.0 * studio, 0, 255)
    emblem[:, :, 2] += m_grey * np.clip(78.0 * studio, 0, 255)

    # Crisp pure white M (#FFFFFF)
    emblem[:, :, 0] += m_white * 255.0
    emblem[:, :, 1] += m_white * 255.0
    emblem[:, :, 2] += m_white * 255.0

    # Crisp subtle beveled outer rim highlight (top-left warm glint, bottom-right subtle shadow)
    r_dist = np.hypot(nx_s, ny_s)
    rim_band = np.exp(-(((r_dist - 0.985) / 0.018) ** 2)) * m_circle
    rim_light = np.clip(-0.7 * nx_s - 0.7 * ny_s, 0.0, 1.0)
    emblem += rim_band[:, :, None] * rim_light[:, :, None] * np.array([62.0, 48.0, 32.0], dtype=np.float32)

    # Animated diagonal luxury studio light sheen sweeping across the emblem!
    # Sweep 1: t in [6.45, 7.85], Sweep 2 (subtle glint): t in [8.85, 10.05]
    sheen = np.zeros((assets.size, assets.size), dtype=np.float32)
    diag = nx_s * 0.78 + ny_s * 0.62  # diagonal axis from top-left (-1.4) to bottom-right (+1.4)
    if 6.40 <= t <= 7.95:
        p1 = ease_in_out_cubic((t - 6.40) / 1.55)
        pos1 = lerp(-1.75, 1.75, p1)
        sheen += np.exp(-(((diag - pos1) / 0.22) ** 2)) * 0.42 * math.sin(math.pi * p1)
        sheen += np.exp(-(((diag - (pos1 - 0.28)) / 0.07) ** 2)) * 0.22 * math.sin(math.pi * p1)
    if 8.80 <= t <= 10.15:
        p2 = ease_in_out_cubic((t - 8.80) / 1.35)
        pos2 = lerp(-1.70, 1.70, p2)
        sheen += np.exp(-(((diag - pos2) / 0.18) ** 2)) * 0.24 * math.sin(math.pi * p2)

    sheen *= m_circle
    emblem[:, :, 0] = np.clip(emblem[:, :, 0] + sheen * 160.0, 0, 255)
    emblem[:, :, 1] = np.clip(emblem[:, :, 1] + sheen * 142.0, 0, 255)
    emblem[:, :, 2] = np.clip(emblem[:, :, 2] + sheen * 115.0, 0, 255)

    # Brief crystallization white-gold forge flash right at snap (burst_t in [0, 0.45])
    if 0.0 <= burst_t < 0.45:
        flash = ((1.0 - burst_t / 0.45) ** 2.2) * 0.55
        emblem = np.clip(emblem + m_white[:, :, None] * flash * 90.0 + rim_band[:, :, None] * flash * 200.0, 0, 255)
        glow_buf += (m_white[:, :, None] * np.array([255.0, 225.0, 175.0], dtype=np.float32) * (flash * 1.15))

    # Composite emblem over canvas using exact master circle mask * blend_alpha
    al = (m_circle * blend_alpha)[:, :, None]
    canvas[:] = canvas * (1.0 - al) + emblem * al

    # Subtle radiant glow emitted by the emblem's orange rim & white M
    pulse = 0.85 + 0.15 * math.sin(t * 2.2)
    glow_buf += (m_orange[:, :, None] * np.array([255.0, 96.0, 10.0], dtype=np.float32) * (0.14 * blend_alpha * pulse))
    glow_buf += (sheen[:, :, None] * np.array([255.0, 220.0, 165.0], dtype=np.float32) * (0.85 * blend_alpha))


def render_molten_m_outline(
    canvas: np.ndarray,
    glow_buf: np.ndarray,
    assets: SceneAssets,
    morph_p: float,
    y_shift: float,
) -> None:
    """Draw a soft luminous golden-white forging aura along the Monero 'M' rotating in lockstep with the vortex."""
    intensity = math.sin(math.pi * clamp((morph_p - 0.58) / 0.42)) ** 1.35
    if intensity <= 0.02:
        return
    S = assets.size
    R = assets.r_logo
    cx, cy = assets.cx, assets.cy + y_shift * R

    # Rotate in exact lockstep with the petals' unified vortex swirl!
    v_ang = math.sin(math.pi * clamp(morph_p)) * 0.52
    rad_breathe = 1.0 - 0.05 * math.sin(math.pi * clamp(morph_p))
    cv, sv = math.cos(v_ang) * rad_breathe, math.sin(v_ang) * rad_breathe

    ov = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov, "RGBA")
    pts = [
        (cx + (float(x) * cv - float(y) * sv) * R,
         cy + (float(x) * sv + float(y) * cv) * R)
        for x, y in assets.white_m_master
    ]
    pts.append(pts[0])
    w_outer = max(3, int(S / 135.0))
    w_inner = max(1, int(S / 340.0))
    dr.line(pts, fill=(255, 190, 95, int(145 * intensity)), width=w_outer, joint="curve")
    dr.line(pts, fill=(255, 252, 240, int(195 * intensity)), width=w_inner, joint="curve")

    ov_arr = np.asarray(ov, dtype=np.float32)
    al = ov_arr[:, :, 3:4] / 255.0
    canvas[:] = np.clip(canvas + ov_arr[:, :, :3] * al * 0.55, 0.0, 255.0)
    glow_buf[:] += ov_arr[:, :, :3] * al * 1.10


def render_typography(
    canvas: np.ndarray,
    glow_buf: np.ndarray,
    assets: SceneAssets,
    t: float,
) -> None:
    """Render sleek minimalist 'MONERO' + glowing orange divider + 'XMR' below emblem."""
    reveal = smootherstep(6.65, 7.75, t)
    if reveal <= 0.005:
        return
    S = assets.size
    cx = assets.cx
    base_y = assets.cy + assets.r_logo * 1.24

    ov = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov, "RGBA")

    # Gentle rise-in offset
    slide_y = (1.0 - ease_out_cubic(reveal)) * (S * 0.026)

    # Tracked letter-spacing for "MONERO"
    word = "MONERO"
    tracking = S * (0.022 + 0.010 * ease_out_cubic(reveal))
    char_widths = []
    for ch in word:
        bb = dr.textbbox((0, 0), ch, font=assets.font_title)
        char_widths.append(bb[2] - bb[0])
    total_w = sum(char_widths) + tracking * (len(word) - 1)
    cur_x = cx - total_w * 0.5
    ty = base_y + slide_y

    al_title = int(250 * reveal)
    for ch, cw in zip(word, char_widths):
        dr.text((cur_x, ty), ch, font=assets.font_title, fill=(252, 252, 255, al_title))
        cur_x += cw + tracking

    # Glowing Monero-orange accent rule expanding from center
    line_p = smootherstep(6.95, 7.95, t)
    if line_p > 0.01:
        half_len = (total_w * 0.52) * ease_out_cubic(line_p)
        ly = ty + S * 0.072
        al_l = int(235 * line_p)
        dr.line([(cx - half_len, ly), (cx + half_len, ly)],
                fill=(255, 102, 0, al_l), width=max(2, S // 380))
        # Subtle brighter center dot on the divider
        dr.line([(cx - half_len * 0.25, ly), (cx + half_len * 0.25, ly)],
                fill=(255, 195, 120, int(200 * line_p)), width=max(2, S // 380))

    # Subtitle: "X M R   •   P R I V A T E   D I G I T A L   C U R R E N C Y"
    sub_p = smootherstep(7.25, 8.20, t)
    if sub_p > 0.01:
        sub = "X M R   •   P R I V A T E   D I G I T A L   C U R R E N C Y"
        bb = dr.textbbox((0, 0), sub, font=assets.font_sub)
        sw = bb[2] - bb[0]
        sy = ty + S * 0.090 + (1.0 - ease_out_cubic(sub_p)) * (S * 0.012)
        dr.text((cx - sw * 0.5, sy), sub, font=assets.font_sub, fill=(212, 216, 226, int(228 * sub_p)))

    ov_arr = np.asarray(ov, dtype=np.float32)
    al = ov_arr[:, :, 3:4] / 255.0
    canvas[:] = canvas * (1.0 - al) + ov_arr[:, :, :3] * al
    # Subtle warm glow on the orange divider line
    glow_buf[:] += ov_arr[:, :, :3] * al * 0.28


# =============================================================================
# Full Frame Pipeline
# =============================================================================

def render_frame(assets: SceneAssets, t: float) -> np.ndarray:
    """Render a single RGB uint8 frame (H, W, 3) at timestamp t seconds."""
    S = assets.size
    R = assets.r_logo

    # --- Master Timeline Phasing ---
    # Act 1 (0.0 - 2.05s): Tight glowing orange bud unfurls gracefully into full multi-layered blossom
    # Act 2 (2.05 - 3.45s): Peak botanical showcase (breeze, veined leaves, glistening dewdrops, pollen)
    # Act 3 (3.45 - 6.35s): Cohesive vortex origami metamorphosis into the exact Monero (XMR) emblem
    # Act 4 (6.35 - 7.60s): Crystallization shockwave, studio light sweep, typography reveal
    # Act 5 (7.60 - 11.0s): Iconic Monero (XMR) hero showcase
    bloom_global = ease_in_out_cubic(clamp(t / 2.05))
    dissolve_p = smootherstep(3.25, 4.30, t)
    morph_global = ease_in_out_cubic(clamp((t - 3.55) / 2.80))
    lock_p = smootherstep(6.18, 6.40, t)      # seamless pixel-locked handoff -> master Monero vector
    burst_t = max(0.0, t - 6.35)

    # Flower sits slightly higher during bloom so both emerald veined leaves frame it cleanly below,
    # then settles smoothly onto the emblem's hero vertical balance!
    bloom_lift = -0.10 * (1.0 - morph_global)
    y_shift = (
        bloom_lift
        + 0.065 * (1.0 - ease_out_cubic(clamp(t / 1.7)))
        + 0.010 * math.sin(t * 1.55) * (1.0 - morph_global * 0.5)
    )

    # --- 1. Background & Dynamic Warm Aura ---
    canvas = assets.bg_base.copy()
    glow_buf = np.zeros((S, S, 3), dtype=np.float32)

    # Warm orange-amber backlight aura during flower & morph; fades cleanly on Monero lock
    aura_strength = (
        (0.20 + 0.36 * bloom_global + 0.44 * math.sin(math.pi * clamp(morph_global))) * (1.0 - lock_p * 0.85)
    )
    aura_col = np.array([255.0, 108.0, 18.0], dtype=np.float32)
    canvas += assets.aura_wide[:, :, None] * aura_col * (0.24 * aura_strength)
    halo_ring = 0.22 * math.sin(math.pi * clamp(morph_global)) * (1.0 - lock_p)
    canvas += assets.aura_tight[:, :, None] * np.array([255.0, 122.0, 26.0], dtype=np.float32) * halo_ring

    # Subtle sacred-geometry orbital rings & background floating bokeh/pollen behind subject
    render_sacred_geometry_bg(canvas, glow_buf, assets, t, morph_global, lock_p, y_shift)
    render_bg_particles(canvas, glow_buf, assets, t, morph_global, burst_t, y_shift)

    # --- 2. Botanical Stem, Veined Leaves & Calyx Sepals ---
    render_stem_and_leaves(canvas, assets, t, bloom_global, dissolve_p, y_shift)

    # --- 3. All 30 Layered Sculpted Petals (Morphing 1-to-1 into Monero!) ---
    if lock_p < 0.995:
        cx, cy = assets.cx, assets.cy + y_shift * R
        sway_global = 1.0 - smootherstep(3.45, 4.65, t)
        pre_ignite = math.sin(math.pi * clamp((t - 3.30) / 1.55)) if (3.30 < t < 4.85) else 0.0

        for sp in assets.petals:
            # Staggered dramatic bud-to-blossom unfurling per petal (with gentle spiral untwist!)
            p_bloom_raw = clamp((t - sp.bloom_delay * 1.15) / 1.55)
            p_bloom = ease_out_back(p_bloom_raw, s=0.72) if p_bloom_raw < 1.0 else 1.0
            p_bloom_clamped = clamp(p_bloom, 0.02, 1.05)
            bud_twist = (1.0 - smoothstep(0.0, 1.0, p_bloom_raw)) * (0.42 if sp.ring == 0 else (0.55 if sp.ring == 1 else 0.68))

            # Staggered cohesive vortex metamorphosis per petal (2.8s lush transformation locking at 6.35s!)
            t0_m = 3.55 + sp.morph_delay * 1.2
            t1_m = 6.33 + sp.morph_delay * 0.8
            p_morph = ease_in_out_cubic(clamp((t - t0_m) / max(0.01, t1_m - t0_m)))

            # Color transitions: white M petals stay luminous golden-orange until late align so no boxy blob!
            if sp.group == "white":
                p_color = smootherstep(0.36, 0.96, p_morph)
            else:
                p_color = smootherstep(0.18, 0.92, p_morph)
            vein_vis = (1.0 - smootherstep(0.12, 0.74, p_morph))

            # Organic breeze sway on each petal during bloom & showcase
            breeze = (
                0.042 * math.sin(t * 1.85 + sp.sway_phase)
                + 0.018 * math.cos(t * 2.95 + sp.sway_phase * 1.3)
            ) * sway_global * bloom_global

            # Build current flower contour (with dramatic bud opening, spiral untwist & breeze sway)
            if p_bloom_raw < 1.0 or sway_global > 0.001:
                cur_flower = generate_botanical_petal_contour(
                    sp.angle + breeze - bud_twist,
                    sp.length,
                    sp.width,
                    sp.base_offset,
                    sp.tip_curl,
                    sp.ruffle_amp,
                    sp.ruffle_freq,
                    open_factor=p_bloom_clamped,
                )
                cur_f_cent = cur_flower.mean(axis=0)
            else:
                cur_flower = sp.flower_contour
                cur_f_cent = sp.flower_centroid

            if p_morph <= 0.0001:
                poly_norm = cur_flower
                eff_ang = sp.angle + breeze - bud_twist
                eff_len = sp.length * (0.16 + 0.84 * p_bloom_clamped)
                eff_hw = sp.width * (0.26 + 0.74 * p_bloom_clamped)
                origin_norm = np.array([
                    math.cos(eff_ang) * sp.base_offset * (0.20 + 0.80 * p_bloom_clamped),
                    math.sin(eff_ang) * sp.base_offset * (0.20 + 0.80 * p_bloom_clamped),
                ], dtype=np.float32)
            else:
                # Cohesive Unified Vortex + Local Shape Morph!
                loc_f = cur_flower - cur_f_cent
                loc_t = sp.target_contour - sp.target_centroid

                # Smooth unified clockwise vortex rotation peaking at mid-morph, unwinding to 0 at lock!
                swirl_ang = math.sin(math.pi * p_morph) * sp.swirl_dir
                cs, sn = math.cos(swirl_ang), math.sin(swirl_ang)

                # Slight graceful radial breathing contraction midway into crisp circle lock
                rad_breathe = 1.0 - 0.05 * math.sin(math.pi * p_morph)
                c_lin = (cur_f_cent * (1.0 - p_morph) + sp.target_centroid * p_morph) * rad_breathe
                cent_now = np.array([
                    c_lin[0] * cs - c_lin[1] * sn,
                    c_lin[0] * sn + c_lin[1] * cs,
                ], dtype=np.float32)

                # Smoothly morph local shape and rotate cohesively with the vortex!
                loc_mix = loc_f * (1.0 - p_morph) + loc_t * p_morph
                loc_rot = np.empty_like(loc_mix)
                loc_rot[:, 0] = loc_mix[:, 0] * cs - loc_mix[:, 1] * sn
                loc_rot[:, 1] = loc_mix[:, 0] * sn + loc_mix[:, 1] * cs
                poly_norm = loc_rot + cent_now

                eff_ang = sp.angle + breeze + swirl_ang
                eff_len = sp.length
                eff_hw = sp.width
                origin_norm = cent_now - np.array([math.cos(eff_ang), math.sin(eff_ang)], dtype=np.float32) * (eff_len * 0.45)

            # Convert to pixel coordinates
            poly_px = np.empty_like(poly_norm)
            poly_px[:, 0] = cx + poly_norm[:, 0] * R
            poly_px[:, 1] = cy + poly_norm[:, 1] * R
            orig_px = (cx + float(origin_norm[0]) * R, cy + float(origin_norm[1]) * R)

            render_shaded_polygon_onto(
                canvas=canvas,
                poly_px=poly_px,
                axis_origin_px=orig_px,
                axis_angle=eff_ang,
                petal_len_px=eff_len * R,
                petal_half_w_px=eff_hw * R,
                group=sp.group,
                ring=sp.ring,
                color_morph=p_color,
                vein_strength=vein_vis,
                emissive_seam=pre_ignite,
                shadow_alpha=(0.24 if sp.ring == 0 else (0.28 if sp.ring == 1 else 0.30)),
            )

            # Glistening water dewdrops on select petals (during bloom & showcase)
            if sp.has_dewdrop and t > 0.95 and p_morph < 0.14:
                dew_al = smoothstep(0.95, 1.90, t) * (1.0 - smoothstep(0.0, 0.14, p_morph))
                ca, sa = math.cos(eff_ang), math.sin(eff_ang)
                along_d = sp.base_offset * (0.20 + 0.80 * p_bloom_clamped) + sp.dew_s * eff_len
                across_d = sp.dew_w * eff_hw
                dx_px = cx + (along_d * ca - across_d * sa) * R
                dy_px = cy + (along_d * sa + across_d * ca) * R
                draw_dewdrop(canvas, dx_px, dy_px, sp.dew_r * R, dew_al)

    # --- 4. Soft Luminous Forging Aura on the Monero 'M' right as petals lock ---
    if 0.60 < morph_global < 1.0 and lock_p < 0.99:
        render_molten_m_outline(canvas, glow_buf, assets, morph_global, y_shift)

    # --- 5. Master Crisp Official Monero (XMR) Emblem Lock + Studio Sheen ---
    if lock_p > 0.001:
        render_master_monero_emblem(canvas, glow_buf, assets, t, lock_p, burst_t, y_shift)

    # --- 6. Fibonacci Phyllotaxis Floral Center & Stamens -> Welding Sparks ---
    render_flower_center_and_stamens(canvas, glow_buf, assets, t, bloom_global, morph_global, burst_t, y_shift)

    # --- 7. Foreground Stem Stardust only (clean Monero icon with no extra clutter!) ---
    if t < 5.45:
        render_fg_effects(canvas, glow_buf, assets, t, dissolve_p, 0.0, y_shift)

    # --- 8. Typography removed — clean iconic Monero symbol only ---

    # --- 9. Cinematic Multi-Scale Optical Bloom & Subtle Vignette ---
    # Also extract very bright warm highlights (> 210) into the bloom buffer
    bright = np.maximum(0.0, canvas - 205.0) * 1.15
    bloom_src = np.clip(glow_buf + bright * 0.45, 0.0, 255.0).astype(np.uint8)
    bloom_img = Image.fromarray(bloom_src, mode="RGB")
    # Downscale 4x -> blur -> upscale for ultra-fast, creamy studio optical bloom!
    small_w = max(64, S // 4)
    b_small = bloom_img.resize((small_w, small_w), Image.Resampling.BILINEAR)
    b_tight = b_small.filter(ImageFilter.GaussianBlur(radius=3.5)).resize((S, S), Image.Resampling.BILINEAR)
    b_wide = b_small.filter(ImageFilter.GaussianBlur(radius=11.0)).resize((S, S), Image.Resampling.BILINEAR)

    bloom_comb = (
        np.asarray(b_tight, dtype=np.float32) * 0.48
        + np.asarray(b_wide, dtype=np.float32) * 0.34
    )
    # Soft screen-like additive blend (avoids ugly channel clipping)
    canvas = canvas + bloom_comb * (1.0 - canvas / 310.0)

    # Subtle obsidian vignette for gallery-grade framing
    canvas *= assets.vignette[:, :, None]

    # Gentle fade-in at t in [0, 0.35s]
    if t < 0.35:
        canvas *= smootherstep(0.0, 0.35, t)

    return np.clip(canvas, 0.0, 255.0).astype(np.uint8)


# =============================================================================
# Parallel Worker & Video/GIF/Keyframe Exporters
# =============================================================================

_WORKER_ASSETS: Optional[SceneAssets] = None


def _init_worker(size: int) -> None:
    global _WORKER_ASSETS
    _WORKER_ASSETS = SceneAssets(size)


def _render_worker_frame(args: Tuple[int, float]) -> Tuple[int, bytes]:
    idx, t = args
    assert _WORKER_ASSETS is not None
    frame = render_frame(_WORKER_ASSETS, t)
    return idx, frame.tobytes()


def export_keyframes(out_dir: Path, size: int) -> List[Path]:
    """Render 9 showcase keyframes across all acts + a 3x3 contact sheet."""
    out_dir.mkdir(parents=True, exist_ok=True)
    times = [0.35, 1.10, 2.65, 3.85, 4.65, 5.25, 5.85, 6.75, 8.90]
    assets = SceneAssets(size)
    paths: List[Path] = []
    thumbs: List[Image.Image] = []

    print(f"Rendering {len(times)} keyframes at {size}x{size}...")
    t0 = time.perf_counter()
    for i, ts in enumerate(times):
        arr = render_frame(assets, ts)
        img = Image.fromarray(arr, mode="RGB")
        p = out_dir / f"keyframe_{i+1:02d}_t{ts:04.2f}s.png"
        img.save(p)
        paths.append(p)
        thumbs.append(img.resize((420, 420), Image.Resampling.LANCZOS))
        print(f"  [{i+1}/{len(times)}] t={ts:.2f}s -> {p.name}")

    # Build 3x3 contact sheet for quick full-story inspection
    sheet = Image.new("RGB", (420 * 3 + 24, 420 * 3 + 24), (10, 10, 14))
    for i, th in enumerate(thumbs):
        r, c = divmod(i, 3)
        sheet.paste(th, (c * (420 + 8) + 4, r * (420 + 8) + 4))
    sheet_path = out_dir / "contact_sheet.png"
    sheet.save(sheet_path)
    paths.append(sheet_path)
    print(f"Keyframes + contact sheet saved in {time.perf_counter() - t0:.1f}s -> {sheet_path}")
    return paths


def export_video_and_gif(
    out_mp4: Path,
    out_gif: Optional[Path],
    size: int,
    fps: int,
    workers: int,
) -> None:
    """Render full animation frames in parallel and encode high-quality MP4 + GIF via FFmpeg."""
    n_frames = int(round(DURATION * fps))
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    t_start = time.perf_counter()

    print(f"Rendering {n_frames} frames ({size}x{size} @ {fps} FPS, {DURATION:.1f}s) using {workers} workers...")

    cmd = [
        ffmpeg_exe,
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", f"{size}x{size}",
        "-pix_fmt", "rgb24",
        "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264",
        "-preset", "slow",
        "-crf", "16",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    tasks = [(i, i / fps) for i in range(n_frames)]
    if workers <= 1:
        assets = SceneAssets(size)
        for i, ts in tasks:
            proc.stdin.write(render_frame(assets, ts).tobytes())
            if (i + 1) % max(1, fps) == 0 or i == n_frames - 1:
                elapsed = time.perf_counter() - t_start
                print(f"  Frame {i+1:4d}/{n_frames} ({100*(i+1)/n_frames:5.1f}%) - {elapsed:.1f}s")
    else:
        # Submit in bounded batches so RAM stays lean while keeping all cores saturated
        batch_size = max(workers * 4, 24)
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(size,)) as ex:
            for start in range(0, n_frames, batch_size):
                chunk = tasks[start:start + batch_size]
                results = list(ex.map(_render_worker_frame, chunk))
                results.sort(key=lambda item: item[0])
                for _, raw in results:
                    proc.stdin.write(raw)
                done = min(n_frames, start + batch_size)
                elapsed = time.perf_counter() - t_start
                rate = done / max(elapsed, 0.01)
                eta = (n_frames - done) / max(rate, 0.01)
                print(f"  Frame {done:4d}/{n_frames} ({100*done/n_frames:5.1f}%) - {rate:.1f} fps - ETA {eta:.1f}s")

    proc.stdin.close()
    stderr_out = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"FFmpeg MP4 encoding failed (code {ret}):\n{stderr_out}")

    mp4_mb = out_mp4.stat().st_size / (1024 * 1024)
    print(f"MP4 complete in {time.perf_counter() - t_start:.1f}s -> {out_mp4} ({mp4_mb:.2f} MB)")

    if out_gif is not None:
        print(f"Encoding high-quality looping GIF -> {out_gif}...")
        gif_size = min(size, 600)
        gif_fps = min(fps, 30)
        vf = (
            f"fps={gif_fps},scale={gif_size}:{gif_size}:flags=lanczos,"
            "split[s0][s1];[s0]palettegen=max_colors=256:stats_mode=diff[p];"
            "[s1][p]paletteuse=dither=sierra2_4a"
        )
        gif_cmd = [
            ffmpeg_exe,
            "-y",
            "-i", str(out_mp4),
            "-vf", vf,
            "-loop", "0",
            str(out_gif),
        ]
        res = subprocess.run(gif_cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"FFmpeg GIF encoding failed:\n{res.stderr}")
        gif_mb = out_gif.stat().st_size / (1024 * 1024)
        print(f"GIF complete -> {out_gif} ({gif_mb:.2f} MB)")


def run_live_preview(size: int = 560, fps: int = 24) -> None:
    """Play the animation interactively in a native Python Tkinter window."""
    import tkinter as tk
    from PIL import ImageTk

    root = tk.Tk()
    root.title("Orange Flower → Monero (XMR) Animation")
    root.configure(bg="#07080D")
    root.resizable(False, False)

    canvas_lbl = tk.Label(root, bg="#07080D", bd=0)
    canvas_lbl.pack()

    info = tk.Label(
        root,
        text="Space: Pause/Resume  •  R: Restart  •  Esc: Quit",
        fg="#B8BDC8",
        bg="#07080D",
        font=("Segoe UI", 10),
        pady=6,
    )
    info.pack()

    assets = SceneAssets(size)
    state = {"t": 0.0, "paused": False, "photo": None, "last": time.perf_counter()}

    def toggle_pause(_event=None):
        state["paused"] = not state["paused"]
        state["last"] = time.perf_counter()

    def restart(_event=None):
        state["t"] = 0.0
        state["paused"] = False
        state["last"] = time.perf_counter()

    root.bind("<space>", toggle_pause)
    root.bind("r", restart)
    root.bind("R", restart)
    root.bind("<Escape>", lambda _e: root.destroy())

    delay_ms = max(1, int(1000 / fps))

    def tick():
        now = time.perf_counter()
        dt = min(0.12, now - state["last"])
        state["last"] = now
        if not state["paused"]:
            state["t"] = (state["t"] + dt) % (DURATION + 0.6)
        arr = render_frame(assets, min(state["t"], DURATION))
        img = Image.fromarray(arr, mode="RGB")
        photo = ImageTk.PhotoImage(img)
        state["photo"] = photo
        canvas_lbl.configure(image=photo)
        root.after(delay_ms, tick)

    tick()
    root.mainloop()


# =============================================================================
# CLI Entrypoint
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="High-detail Python animation: Orange Flower transforming into the Monero (XMR) logo."
    )
    parser.add_argument("--size", type=int, default=DEFAULT_SIZE, help="Square resolution in pixels (default: 1080)")
    parser.add_argument("--fps", type=int, default=DEFAULT_FPS, help="Video framerate (default: 60)")
    parser.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 4))),
                        help="Parallel worker processes (default: auto up to 8)")
    parser.add_argument("--keyframes", action="store_true", help="Only render 9 keyframe PNGs + contact sheet")
    parser.add_argument("--no-gif", action="store_true", help="Skip GIF export (MP4 only)")
    parser.add_argument("--live", action="store_true", help="Open interactive Tkinter preview window")
    parser.add_argument("--out-dir", type=str, default=".", help="Output directory")
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.live:
        run_live_preview(size=min(args.size, 640), fps=min(args.fps, 24))
        return

    if args.keyframes:
        export_keyframes(out_dir / "keyframes", size=args.size)
        return

    # Default: export keyframes + full HD MP4 + optimized GIF
    export_keyframes(out_dir / "keyframes", size=min(args.size, 1080))
    export_video_and_gif(
        out_mp4=out_dir / "monero_flower_morph.mp4",
        out_gif=None if args.no_gif else (out_dir / "monero_flower_morph.gif"),
        size=args.size,
        fps=args.fps,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
