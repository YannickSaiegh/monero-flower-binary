"""
Monero (XMR) Binary (0 & 1) Orange Flower Morph Animation
=========================================================
Transforms a detailed botanical orange flower (curved emerald stem, veined leaves,
30 layered 3D-shaded petals with veins & glistening dewdrops, Fibonacci center,
golden stamens, and Matrix-style binary pollen rain) seamlessly into the official
Monero (XMR) cryptocurrency emblem — rendered ENTIRELY in glowing 0s and 1s!

Usage:
    python monero_binary_animation.py              # Play LIVE in terminal (TrueColor 0 & 1)
    python monero_binary_animation.py --window     # Play LIVE in a Python GUI window
    python monero_binary_animation.py --render     # Export HD 1080x1080 MP4 + GIF + keyframes
    python monero_binary_animation.py --keyframes  # Fast preview of 9 HD binary keyframes
"""

from __future__ import annotations

import argparse
import ctypes
import math
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import List, Optional, Tuple

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

# Reuse exact botanical flower & official Monero geometry engine
import monero_flower_animation as base

# =============================================================================
# Configuration
# =============================================================================

DEFAULT_SIZE = 1080
DEFAULT_FPS = 60
DURATION = base.DURATION  # 11.0 seconds

# Real ASCII binary signature of "MONERO XMR " woven into the emblem's bits!
MONERO_ASCII_BITS = np.array(
    [int(b) for ch in "MONERO XMR PRIVATE " for b in f"{ord(ch):08b}"],
    dtype=np.int32,
)
BITCOIN_ASCII_BITS = np.array(
    [int(b) for ch in "BITCOIN BTC 21M " for b in f"{ord(ch):08b}"],
    dtype=np.int32,
)


# =============================================================================
# Windows Terminal VT100 TrueColor Support
# =============================================================================

def enable_windows_ansi() -> None:
    """Enable 24-bit TrueColor ANSI escape codes in Windows PowerShell / CMD."""
    if os.name != "nt":
        return
    try:
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
        mode = ctypes.c_uint32()
        if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            # ENABLE_VIRTUAL_TERMINAL_PROCESSING = 0x0004
            kernel32.SetConsoleMode(handle, mode.value | 0x0004)
    except Exception:
        pass


# =============================================================================
# Binary Grid & Crisp Glyph Atlas Renderer (100% Vectorized NumPy)
# =============================================================================

class BinarySceneAssets:
    """Precomputed glyph atlas, Matrix rain columns, and source scene engine."""

    def __init__(self, out_size: int = DEFAULT_SIZE, cell_w: int = 10, cell_h: int = 14):
        self.out_size = out_size
        self.cell_w = cell_w
        self.cell_h = cell_h
        self.cols = out_size // cell_w
        self.rows = out_size // cell_h
        self.grid_w = self.cols * cell_w
        self.grid_h = self.rows * cell_h
        self.pad_x = (out_size - self.grid_w) // 2
        self.pad_y = (out_size - self.grid_h) // 2

        # Render the underlying high-detail flower-to-Monero simulation at a crisp
        # intermediate square size (~3.5x grid density) for clean area-averaged sampling!
        self.sim_size = max(320, min(420, self.cols * 3))
        self.sim = base.SceneAssets(self.sim_size)

        # Precompute crisp bold & light monospace '0' and '1' glyph alpha masks
        self.glyphs_bold = self._build_glyph_pair(bold=True)    # shape (2, cell_h, cell_w)
        self.glyphs_dim = self._build_glyph_pair(bold=False)    # shape (2, cell_h, cell_w)

        # Deterministic per-cell phase & Matrix falling rain parameters
        rng = np.random.default_rng(774209)
        self.cell_hash = rng.integers(0, 10000, size=(self.rows, self.cols), dtype=np.int32)
        self.cell_flip_rate = rng.uniform(3.5, 9.5, size=(self.rows, self.cols)).astype(np.float32)

        # Matrix rain per column: speed, phase, trail length, and visibility weight
        self.col_speed = rng.uniform(5.0, 14.0, size=(1, self.cols)).astype(np.float32)
        self.col_phase = rng.uniform(0.0, float(self.rows), size=(1, self.cols)).astype(np.float32)
        self.col_trail = rng.uniform(9.0, 22.0, size=(1, self.cols)).astype(np.float32)
        self.col_active = (rng.uniform(0.0, 1.0, size=(1, self.cols)) < 0.72).astype(np.float32)

        rr, cc = np.mgrid[0:self.rows, 0:self.cols].astype(np.float32)
        self.rr = rr
        self.cc = cc

        # Normalized coordinates per cell relative to emblem center
        cx_c = self.cols * 0.5
        cy_c = self.rows * 0.50
        r_c = self.cols * 0.295
        self.cell_nx = (cc - cx_c) / max(r_c, 1.0)
        self.cell_ny = (rr - cy_c) / max(r_c, 1.0)
        self.cell_nr = np.hypot(self.cell_nx, self.cell_ny)

        # Real ASCII binary pattern of "MONERO XMR PRIVATE " tiled across the grid
        idx_flat = (np.arange(self.rows * self.cols) % len(MONERO_ASCII_BITS)).reshape(self.rows, self.cols)
        self.monero_bit_grid = MONERO_ASCII_BITS[idx_flat]

        # Subtle CRT-like vignette for HD frame polish
        yy, xx = np.mgrid[0:out_size, 0:out_size].astype(np.float32)
        rs = np.hypot((xx - out_size * 0.5) / (out_size * 0.68), (yy - out_size * 0.48) / (out_size * 0.68))
        self.vignette = np.clip(1.04 - 0.25 * (rs ** 2.2), 0.62, 1.0).astype(np.float32)

        # Precompute binary typography bitmaps for ultra-crisp "MONERO / XMR" title
        self._build_binary_title_masks()

    def _load_mono_font(self, bold: bool, px: int) -> ImageFont.FreeTypeFont:
        win_fonts = Path(r"C:\Windows\Fonts")
        names = (
            ["consolab.ttf", "bahnschrift.ttf", "courbd.ttf", "lucon.ttf"]
            if bold
            else ["consola.ttf", "cour.ttf", "lucon.ttf"]
        )
        for name in names:
            p = win_fonts / name
            if p.exists():
                try:
                    return ImageFont.truetype(str(p), px)
                except OSError:
                    pass
        return ImageFont.load_default()

    def _build_glyph_pair(self, bold: bool) -> np.ndarray:
        """Rasterize 2x supersampled crisp '0' and '1' masks of shape (2, cell_h, cell_w)."""
        ss = 2
        w2, h2 = self.cell_w * ss, self.cell_h * ss
        font_px = int(round(self.cell_h * ss * (0.96 if bold else 0.88)))
        font = self._load_mono_font(bold=bold, px=font_px)
        out = np.zeros((2, self.cell_h, self.cell_w), dtype=np.float32)

        for digit_idx, ch in enumerate(("0", "1")):
            img = Image.new("L", (w2, h2), 0)
            dr = ImageDraw.Draw(img)
            bb = dr.textbbox((0, 0), ch, font=font)
            tw, th = bb[2] - bb[0], bb[3] - bb[1]
            tx = (w2 - tw) * 0.5 - bb[0]
            ty = (h2 - th) * 0.5 - bb[1]
            dr.text((tx, ty), ch, font=font, fill=255)
            small = img.resize((self.cell_w, self.cell_h), Image.Resampling.LANCZOS)
            arr = np.asarray(small, dtype=np.float32) / 255.0
            # Slight contrast boost so individual 0 and 1 strokes look razor-sharp!
            arr = np.clip(arr * (1.22 if bold else 1.05), 0.0, 1.0)
            out[digit_idx] = arr
        return out

    def _build_binary_title_masks(self) -> None:
        """Precompute clean crisp monospace title overlays for the Monero reveal."""
        S = self.out_size
        self.font_title = self._load_mono_font(bold=True, px=int(S * 0.050))
        self.font_sub = self._load_mono_font(bold=False, px=int(S * 0.019))


def sample_scene_to_binary_grid(
    b_assets: BinarySceneAssets,
    t: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute per-cell (rows, cols) color RGB float32, bit value (0 or 1),
    foreground weight [0..1], and glow intensity [0..1] at time t.
    """
    rows, cols = b_assets.rows, b_assets.cols

    # 1. Render the full detailed botanical flower -> Monero morph frame at sim_size
    raw = base.render_frame(b_assets.sim, t)

    # Downsample smoothly to (cols, rows) using LANCZOS area sampling
    grid_rgb = np.asarray(
        Image.fromarray(raw, mode="RGB").resize((cols, rows), Image.Resampling.LANCZOS),
        dtype=np.float32,
    )

    # 2. Separate subject (flower / leaves / morph / Monero emblem / shockwave) from dark backdrop
    # Background base has max channel around ~27; anything brighter or strongly colored is foreground
    bg_grid = np.asarray(
        Image.fromarray(np.clip(b_assets.sim.bg_base, 0, 255).astype(np.uint8), mode="RGB")
        .resize((cols, rows), Image.Resampling.BILINEAR),
        dtype=np.float32,
    )
    diff = np.maximum(0.0, grid_rgb - bg_grid)
    diff_max = np.max(diff, axis=2)
    lum = 0.299 * grid_rgb[:, :, 0] + 0.587 * grid_rgb[:, :, 1] + 0.114 * grid_rgb[:, :, 2]

    # Foreground presence mask [0..1] — tight threshold keeps petal & circular logo boundaries
    # razor-sharp instead of turning the soft background aura into fuzzy outer digits!
    fg_weight = np.clip((diff_max - 38.0) / 36.0, 0.0, 1.0)

    # 3. Matrix-style falling binary rain in the dark background (fades out cleanly once Monero icon locks!)
    morph_p = base.ease_in_out_cubic(base.clamp((t - 3.55) / 2.80))
    rain_fade = 1.0 - base.smootherstep(5.95, 6.70, t)
    head_y = (b_assets.col_phase + t * b_assets.col_speed) % (rows + 18.0) - 6.0
    dist_behind = (head_y - b_assets.rr) % (rows + 18.0)
    rain_trail = np.clip(1.0 - dist_behind / b_assets.col_trail, 0.0, 1.0) ** 2.2
    rain_head = np.exp(-((dist_behind / 1.15) ** 2))
    rain_mask = (rain_trail * 0.60 + rain_head * 0.90) * b_assets.col_active * rain_fade

    # Subtle ambient dim binary field (also fades to pure dark backdrop on Monero icon)
    ambient_dim = (0.07 + 0.05 * np.sin(t * 1.4 + b_assets.cell_hash * 0.01)) * rain_fade

    # Rain color shifts subtly from warm amber-gold during flower bloom to Monero orange/slate during morph
    post = base.smoothstep(4.2, 6.8, t)
    rain_r = (48.0 + 88.0 * rain_mask + 76.0 * rain_head) * (0.55 + 0.45 * post)
    rain_g = (28.0 + 44.0 * rain_mask + 50.0 * rain_head) * (0.70 - 0.15 * post)
    rain_b = (14.0 + 16.0 * rain_mask + 24.0 * rain_head) * (0.65 + 0.35 * post)

    bg_digit_rgb = np.stack([
        rain_r * (ambient_dim + rain_mask),
        rain_g * (ambient_dim + rain_mask),
        rain_b * (ambient_dim + rain_mask),
    ], axis=2)

    # 4. Boost foreground glyph colors cleanly so discrete 0/1 strokes look rich, vibrant & readable!
    #    (Lift #4C4C4C Monero charcoal to crisp metallic slate so its 0s & 1s pop cleanly!)
    r_c, g_c, b_c = grid_rgb[:, :, 0], grid_rgb[:, :, 1], grid_rgb[:, :, 2]
    is_charcoal = (
        (np.abs(r_c - g_c) < 18.0)
        & (np.abs(g_c - b_c) < 18.0)
        & (lum > 42.0)
        & (lum < 140.0)
    )
    fg_rgb = np.clip(grid_rgb * 1.38, 0.0, 255.0)
    # Keep vibrant Monero orange (#FF6600) rich and punchy in binary strokes
    fg_rgb[is_charcoal, 0] = np.clip(grid_rgb[is_charcoal, 0] * 1.78, 0.0, 185.0)
    fg_rgb[is_charcoal, 1] = np.clip(grid_rgb[is_charcoal, 1] * 1.82, 0.0, 190.0)
    fg_rgb[is_charcoal, 2] = np.clip(grid_rgb[is_charcoal, 2] * 1.94, 0.0, 205.0)

    # Combine background Matrix binary rain + glowing foreground flower/Monero binary digits
    fg_w3 = fg_weight[:, :, None]
    cell_rgb = bg_digit_rgb * (1.0 - fg_w3 * 0.92) + fg_rgb * fg_w3

    # 5. Dynamic Binary Bit Selection ('0' vs '1')!
    #    - Energetic flickering during the vortex morph
    #    - Real ASCII binary of "MONERO XMR PRIVATE " woven into EVERY region (orange, white M, grey)!
    flicker_speed = 1.0 + 2.4 * math.sin(math.pi * base.clamp(morph_p))
    tick = np.floor(t * b_assets.cell_flip_rate * flicker_speed).astype(np.uint32)
    dynamic_bits = (((b_assets.cell_hash.astype(np.uint32) ^ (tick * np.uint32(2654435761))) >> np.uint32(3)) & np.uint32(1)).astype(np.int32)

    lock_p = base.smootherstep(5.9, 6.7, t)
    if lock_p > 0.01:
        lock_wave = (b_assets.cell_nr < (lock_p * 1.65)) & (fg_weight > 0.35)
        twinkle_flip = ((b_assets.cell_hash + np.floor(t * 2.2).astype(np.int32)) % 11) == 0
        locked_bits = b_assets.monero_bit_grid ^ twinkle_flip.astype(np.int32)
        bits = np.where(lock_wave, locked_bits, dynamic_bits)
    else:
        bits = dynamic_bits

    # Keep mixed crisp 0s AND 1s inside the white Monero M — only flash '1' on tiny dewdrop glints
    if t < 4.5:
        dew_glint = (lum > 246.0) & (fg_weight > 0.8)
        bits = np.where(dew_glint, 1, bits)

    # Glow weight for optical bloom pass (clean Monero icon only, no outer shockwave)
    glow_w = np.clip((lum - 135.0) / 115.0, 0.0, 1.0) * fg_weight

    return cell_rgb.astype(np.float32), bits.astype(np.int32), fg_weight.astype(np.float32), glow_w.astype(np.float32)


def render_binary_frame(b_assets: BinarySceneAssets, t: float) -> np.ndarray:
    """Render a full 1080x1080 RGB uint8 binary (0 & 1) frame with glowing optical bloom."""
    S = b_assets.out_size
    rows, cols = b_assets.rows, b_assets.cols
    ch, cw = b_assets.cell_h, b_assets.cell_w

    cell_rgb, bits, fg_w, glow_w = sample_scene_to_binary_grid(b_assets, t)

    # Vectorized glyph stamping: bold '0'/'1' for foreground subject, lighter '0'/'1' for rain!
    # Shape: (rows, cols, ch, cw)
    g_bold = b_assets.glyphs_bold[bits]
    g_dim = b_assets.glyphs_dim[bits]
    w_bold = fg_w[:, :, None, None]
    glyph_alpha = g_dim * (1.0 - w_bold) + g_bold * w_bold

    # Multiply glyph masks by per-cell RGB -> (rows, cols, ch, cw, 3) -> (grid_h, grid_w, 3)
    grid_img = (
        glyph_alpha[:, :, :, :, None] * cell_rgb[:, :, None, None, :]
    ).transpose(0, 2, 1, 3, 4).reshape(b_assets.grid_h, b_assets.grid_w, 3)

    # Dark velvet-obsidian base — pure clean Monero icon only (no text or divider below)
    canvas = np.full((S, S, 3), (5.0, 6.0, 10.0), dtype=np.float32)
    py, px = b_assets.pad_y, b_assets.pad_x
    canvas[py:py + b_assets.grid_h, px:px + b_assets.grid_w] += grid_img

    # Multi-scale optical bloom around luminous 0s & 1s (makes the binary matrix truly glow!)
    bloom_grid = (
        glyph_alpha[:, :, :, :, None]
        * cell_rgb[:, :, None, None, :]
        * (0.28 + 0.95 * glow_w[:, :, None, None, None])
    ).transpose(0, 2, 1, 3, 4).reshape(b_assets.grid_h, b_assets.grid_w, 3)

    glow_canvas = np.zeros((S, S, 3), dtype=np.float32)
    glow_canvas[py:py + b_assets.grid_h, px:px + b_assets.grid_w] = bloom_grid
    b_img = Image.fromarray(np.clip(glow_canvas, 0, 255).astype(np.uint8), mode="RGB")
    small_s = max(64, S // 4)
    b_s = b_img.resize((small_s, small_s), Image.Resampling.BILINEAR)
    b_tight = b_s.filter(ImageFilter.GaussianBlur(radius=2.8)).resize((S, S), Image.Resampling.BILINEAR)
    b_wide = b_s.filter(ImageFilter.GaussianBlur(radius=9.5)).resize((S, S), Image.Resampling.BILINEAR)

    bloom_add = (
        np.asarray(b_tight, dtype=np.float32) * 0.55
        + np.asarray(b_wide, dtype=np.float32) * 0.42
    )
    canvas = canvas + bloom_add * (1.0 - canvas / 300.0)
    canvas *= b_assets.vignette[:, :, None]

    if t < 0.35:
        canvas *= base.smootherstep(0.0, 0.35, t)

    return np.clip(canvas, 0.0, 255.0).astype(np.uint8)


# =============================================================================
# Mode 1: LIVE TrueColor Terminal Player (Pure 0 and 1 in your console!)
# =============================================================================

def _build_terminal_assets(term_cols: int, term_rows: int) -> Tuple[BinarySceneAssets, int, int, int, int]:
    """Build BinarySceneAssets sized for FULLSCREEN centered terminal playback."""
    # Reserve full terminal height & width; terminal chars are ~2.05x taller than wide
    avail_rows = max(16, term_rows)
    avail_cols = max(32, term_cols)

    # Square visual canvas filling the ENTIRE fullscreen height (or width if narrow)
    grid_rows = avail_rows
    grid_cols = int(round(grid_rows * 2.05))
    if grid_cols > avail_cols:
        grid_cols = avail_cols
        grid_rows = max(12, int(round(grid_cols / 2.05)))

    pad_left = max(0, (avail_cols - grid_cols) // 2)
    pad_top = max(0, (avail_rows - grid_rows) // 2)

    b_assets = BinarySceneAssets(out_size=max(grid_cols * 8, grid_rows * 16), cell_w=8, cell_h=16)
    b_assets.cols = grid_cols
    b_assets.rows = grid_rows

    rng = np.random.default_rng(774209)
    b_assets.cell_hash = rng.integers(0, 10000, size=(grid_rows, grid_cols), dtype=np.int32)
    b_assets.cell_flip_rate = rng.uniform(3.5, 9.5, size=(grid_rows, grid_cols)).astype(np.float32)
    b_assets.col_speed = rng.uniform(4.5, 12.0, size=(1, grid_cols)).astype(np.float32)
    b_assets.col_phase = rng.uniform(0.0, float(grid_rows), size=(1, grid_cols)).astype(np.float32)
    b_assets.col_trail = rng.uniform(7.0, 18.0, size=(1, grid_cols)).astype(np.float32)
    b_assets.col_active = (rng.uniform(0.0, 1.0, size=(1, grid_cols)) < 0.68).astype(np.float32)

    rr, cc = np.mgrid[0:grid_rows, 0:grid_cols].astype(np.float32)
    b_assets.rr, b_assets.cc = rr, cc
    b_assets.cell_nx = (cc - grid_cols * 0.5) / max(grid_cols * 0.38, 1.0)
    b_assets.cell_ny = (rr - grid_rows * 0.5) / max(grid_rows * 0.38, 1.0)
    b_assets.cell_nr = np.hypot(b_assets.cell_nx, b_assets.cell_ny)
    idx_flat = (np.arange(grid_rows * grid_cols) % len(MONERO_ASCII_BITS)).reshape(grid_rows, grid_cols)
    b_assets.monero_bit_grid = MONERO_ASCII_BITS[idx_flat]

    # Larger logo radius in fullscreen terminal so flower & Monero icon fill ~80% of screen height!
    b_assets.sim_size = 280
    b_assets.sim = base.SceneAssets(280)
    b_assets.sim.r_logo = 280 * 0.385
    b_assets.sim.cy = 280 * 0.50
    b_assets.sim._build_master_monero_masks()

    return b_assets, grid_rows, grid_cols, pad_left, pad_top


def run_terminal_animation(fps: int = 20, loop: bool = True) -> None:
    """Play the 0 & 1 orange flower -> Monero animation FULLSCREEN centered in the terminal!"""
    enable_windows_ansi()
    has_msvcrt = False
    if os.name == "nt":
        try:
            import msvcrt
            has_msvcrt = True
        except ImportError:
            pass

    term = shutil.get_terminal_size(fallback=(140, 42))
    last_term = (term.columns, term.lines)
    b_assets, rows, cols, pad_left, pad_top = _build_terminal_assets(*last_term)

    out = sys.stdout
    # Alternate screen buffer + clear + hide cursor (clean fullscreen with no scrollbars)
    out.write("\x1b[?1049h\x1b[2J\x1b[?25l")
    out.flush()
    t0 = time.perf_counter()
    frame_dt = 1.0 / max(1, fps)
    left_spaces = " " * pad_left

    try:
        while True:
            # Allow Esc or Q to exit cleanly on Windows
            if has_msvcrt and msvcrt.kbhit():
                ch = msvcrt.getch()
                if ch in (b"\x1b", b"q", b"Q", b"\x03"):
                    break

            # Automatically adapt if the user toggles F11 fullscreen or resizes the terminal!
            cur_term = shutil.get_terminal_size(fallback=last_term)
            if (cur_term.columns, cur_term.lines) != last_term:
                last_term = (cur_term.columns, cur_term.lines)
                b_assets, rows, cols, pad_left, pad_top = _build_terminal_assets(*last_term)
                left_spaces = " " * pad_left
                out.write("\x1b[2J")

            now = time.perf_counter()
            elapsed = now - t0
            if elapsed > DURATION + 0.8:
                if not loop:
                    break
                t0 = now
                elapsed = 0.0
            t = min(elapsed, DURATION)

            cell_rgb, bits, _fg_w, _gl = sample_scene_to_binary_grid(b_assets, t)
            rgb_u8 = np.clip(cell_rgb, 0, 255).astype(np.uint8)

            # Position cursor cleanly per centered row (zero scrolling, zero status text!)
            buf = []
            for r in range(rows):
                row_parts = [f"\x1b[{pad_top + r + 1};1H{left_spaces}"]
                prev_c = (-1, -1, -1)
                row_rgb = rgb_u8[r]
                row_bits = bits[r]
                for c in range(cols):
                    R = int(row_rgb[c, 0])
                    G = int(row_rgb[c, 1])
                    B = int(row_rgb[c, 2])
                    if R < 14 and G < 14 and B < 16:
                        row_parts.append(" ")
                        continue
                    q = (R & 0xF8, G & 0xF8, B & 0xF8)
                    if q != prev_c:
                        row_parts.append(f"\x1b[38;2;{q[0]};{q[1]};{q[2]}m")
                        prev_c = q
                    row_parts.append("1" if row_bits[c] else "0")
                row_parts.append("\x1b[0m\x1b[K")
                buf.append("".join(row_parts))

            out.write("".join(buf))
            out.flush()

            spent = time.perf_counter() - now
            if spent < frame_dt:
                time.sleep(frame_dt - spent)
    except KeyboardInterrupt:
        pass
    finally:
        out.write("\x1b[0m\x1b[?25h\x1b[?1049l")
        out.flush()


# =============================================================================
# Mode 2: Native Python Fullscreen GUI Window (Tkinter)
# =============================================================================

def _build_bitcoin_masks(cols: int, rows: int) -> Tuple[np.ndarray, np.ndarray]:
    """Build crisp circle & tilted '₿' masks of shape (rows, cols) in [0, 1]."""
    ss = 6
    w, h = cols * ss, rows * ss
    # Render on a square supersampled canvas then resize to (cols, rows)
    sq = max(w, h)
    c_img = Image.new("L", (sq, sq), 0)
    b_img = Image.new("L", (sq, sq), 0)
    dc = ImageDraw.Draw(c_img)
    db = ImageDraw.Draw(b_img)

    cx, cy = sq * 0.5, sq * 0.5
    r = sq * 0.44
    dc.ellipse([cx - r, cy - r, cx + r, cy + r], fill=255)

    # Draw classic Bitcoin '₿' (vertical stem, twin top/bottom bars, two rounded bowls)
    # Drawn upright first, then rotated +14 degrees clockwise just like the official BTC logo!
    upright = Image.new("L", (sq, sq), 0)
    du = ImageDraw.Draw(upright)
    s = r  # scale unit = coin radius

    # Twin vertical protruding bars (top & bottom)
    bw = s * 0.095
    for bx in (-0.17, 0.09):
        du.rectangle([cx + bx * s - bw * 0.5, cy - 0.72 * s, cx + bx * s + bw * 0.5, cy + 0.72 * s], fill=255)
    # Main B stem + serifs
    du.rectangle([cx - 0.42 * s, cy - 0.50 * s, cx + 0.14 * s, cy - 0.36 * s], fill=255)
    du.rectangle([cx - 0.42 * s, cy + 0.36 * s, cx + 0.18 * s, cy + 0.50 * s], fill=255)
    du.rectangle([cx - 0.32 * s, cy - 0.50 * s, cx - 0.16 * s, cy + 0.50 * s], fill=255)

    # Upper rounded bowl (slightly smaller)
    du.ellipse([cx - 0.14 * s, cy - 0.50 * s, cx + 0.40 * s, cy + 0.02 * s], fill=255)
    du.ellipse([cx - 0.14 * s, cy - 0.35 * s, cx + 0.20 * s, cy - 0.10 * s], fill=0)
    # Lower rounded bowl (slightly wider)
    du.ellipse([cx - 0.14 * s, cy - 0.05 * s, cx + 0.47 * s, cy + 0.50 * s], fill=255)
    du.ellipse([cx - 0.14 * s, cy + 0.09 * s, cx + 0.26 * s, cy + 0.36 * s], fill=0)
    # Clean inner cutout on left of bowls so stem is crisp
    du.rectangle([cx - 0.16 * s, cy - 0.35 * s, cx - 0.04 * s, cy - 0.10 * s], fill=0)
    du.rectangle([cx - 0.16 * s, cy + 0.09 * s, cx - 0.04 * s, cy + 0.36 * s], fill=0)

    # Tilt -14 deg (PIL rotates CCW, so -14 is 14 deg clockwise — official Bitcoin tilt!)
    tilted = upright.rotate(-14.0, resample=Image.Resampling.BICUBIC)
    b_img = tilted

    m_circle = np.asarray(c_img.resize((cols, rows), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    m_b = np.asarray(b_img.resize((cols, rows), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    return m_circle, np.clip(m_b * m_circle, 0.0, 1.0)


def run_window_animation(size: int = 0, fps: int = 24) -> None:
    """
    Play the glowing 0 & 1 binary animation LIVE in a true FULLSCREEN Python window.
    Hovering the mouse over any BLACK area reveals a glowing 0 & 1 Bitcoin (₿) icon!
    """
    import tkinter as tk
    from PIL import ImageTk

    root = tk.Tk()
    root.title("Monero (XMR) [0 & 1 Binary]")
    root.configure(bg="#05060A")
    root.attributes("-fullscreen", True)
    root.update_idletasks()

    scr_w = root.winfo_screenwidth()
    scr_h = root.winfo_screenheight()
    render_size = size if size > 0 else min(scr_w, scr_h)
    off_x = (scr_w - render_size) // 2
    off_y = (scr_h - render_size) // 2

    tk_canvas = tk.Canvas(root, width=scr_w, height=scr_h, bg="#05060A", highlightthickness=0, bd=0)
    tk_canvas.pack(fill="both", expand=True)

    cw = max(8, round(render_size / 104))
    ch = max(11, round(cw * 1.4))
    b_assets = BinarySceneAssets(out_size=render_size, cell_w=cw, cell_h=ch)

    # Prebuild crisp 0/1 Bitcoin icon masks sized ~190px diameter
    btc_px = max(130, int(render_size * 0.21))
    btc_cols = max(14, btc_px // cw)
    btc_rows = max(10, btc_px // ch)
    btc_w = btc_cols * cw
    btc_h = btc_rows * ch
    btc_circle, btc_b = _build_bitcoin_masks(btc_cols, btc_rows)
    btc_idx = (np.arange(btc_rows * btc_cols) % len(BITCOIN_ASCII_BITS)).reshape(btc_rows, btc_cols)
    btc_base_bits = BITCOIN_ASCII_BITS[btc_idx]
    btc_rng = np.random.default_rng(21000000)
    btc_hash = btc_rng.integers(0, 10000, size=(btc_rows, btc_cols), dtype=np.int32)

    img_main_id = tk_canvas.create_image(off_x, off_y, anchor="nw")
    img_btc_id = tk_canvas.create_image(-500, -500, anchor="center")

    state = {
        "t": 0.0,
        "paused": False,
        "fs": True,
        "photo": None,
        "btc_photo": None,
        "last": time.perf_counter(),
        "mx": -999,
        "my": -999,
        "m_last_move": -10.0,
        "btc_alpha": 0.0,
    }

    def on_motion(e):
        state["mx"] = e.x
        state["my"] = e.y
        state["m_last_move"] = time.perf_counter()

    def on_leave(_e):
        state["m_last_move"] = -10.0

    def toggle(_e=None):
        state["paused"] = not state["paused"]
        state["last"] = time.perf_counter()

    def restart(_e=None):
        state["t"] = 0.0
        state["paused"] = False
        state["last"] = time.perf_counter()

    def toggle_fs(_e=None):
        state["fs"] = not state["fs"]
        root.attributes("-fullscreen", state["fs"])

    tk_canvas.bind("<Motion>", on_motion)
    tk_canvas.bind("<Leave>", on_leave)
    root.bind("<space>", toggle)
    root.bind("r", restart)
    root.bind("R", restart)
    root.bind("<F11>", toggle_fs)
    root.bind("<Escape>", lambda _e: root.destroy())
    root.bind("q", lambda _e: root.destroy())

    delay_ms = max(1, int(1000 / fps))

    def render_btc_sprite(t_now: float, alpha: float, main_frame: np.ndarray, mx: int, my: int) -> Image.Image:
        """Render glowing 0/1 Bitcoin icon masked strictly to BLACK pixels!"""
        twinkle = ((btc_hash + int(t_now * 5.0)) % 9) == 0
        bits = btc_base_bits ^ twinkle.astype(np.int32)
        g_alpha = b_assets.glyphs_bold[bits]  # (btc_rows, btc_cols, ch, cw)

        # Official Bitcoin orange-gold (#F7931A) + pure white '₿'
        col = np.zeros((btc_rows, btc_cols, 3), dtype=np.float32)
        c_only = np.clip(btc_circle - btc_b, 0.0, 1.0)
        col[:, :, 0] = c_only * 255.0 + btc_b * 255.0
        col[:, :, 1] = c_only * 158.0 + btc_b * 255.0
        col[:, :, 2] = c_only * 28.0 + btc_b * 255.0

        rgb = (g_alpha[:, :, :, :, None] * col[:, :, None, None, :]).transpose(0, 2, 1, 3, 4).reshape(btc_h, btc_w, 3)
        a_pix = (g_alpha * btc_circle[:, :, None, None]).transpose(0, 2, 1, 3).reshape(btc_h, btc_w) * alpha

        # Mask out pixels where main animation is NOT black (flower or Monero icon!)
        bx0 = mx - btc_w // 2
        by0 = my - btc_h // 2
        ix0 = max(bx0, off_x)
        iy0 = max(by0, off_y)
        ix1 = min(bx0 + btc_w, off_x + render_size)
        iy1 = min(by0 + btc_h, off_y + render_size)
        if ix1 > ix0 and iy1 > iy0:
            crop = main_frame[(iy0 - off_y):(iy1 - off_y), (ix0 - off_x):(ix1 - off_x)]
            is_black = (crop.max(axis=2) < 28).astype(np.float32)
            a_pix[(iy0 - by0):(iy1 - by0), (ix0 - bx0):(ix1 - bx0)] *= is_black

        rgba = np.zeros((btc_h, btc_w, 4), dtype=np.uint8)
        rgba[:, :, :3] = np.clip(rgb, 0, 255).astype(np.uint8)
        rgba[:, :, 3] = np.clip(a_pix * 255.0, 0, 255).astype(np.uint8)
        return Image.fromarray(rgba, mode="RGBA")

    def tick():
        now = time.perf_counter()
        dt = min(0.12, now - state["last"])
        state["last"] = now
        if not state["paused"]:
            state["t"] = (state["t"] + dt) % (DURATION + 0.8)
        cur_t = min(state["t"], DURATION)
        arr = render_binary_frame(b_assets, cur_t)
        photo = ImageTk.PhotoImage(Image.fromarray(arr, mode="RGB"))
        state["photo"] = photo
        tk_canvas.itemconfigure(img_main_id, image=photo)

        # Smooth fade-in while moving mouse over black area, gentle fade-out after 1.2s idle
        active = (now - state["m_last_move"]) < 1.3 and state["mx"] >= 0
        target_a = 1.0 if active else 0.0
        state["btc_alpha"] += (target_a - state["btc_alpha"]) * min(1.0, dt * 8.0)

        if state["btc_alpha"] > 0.02:
            btc_img = render_btc_sprite(cur_t, state["btc_alpha"], arr, state["mx"], state["my"])
            btc_photo = ImageTk.PhotoImage(btc_img)
            state["btc_photo"] = btc_photo
            tk_canvas.itemconfigure(img_btc_id, image=btc_photo)
            tk_canvas.coords(img_btc_id, state["mx"], state["my"])
        else:
            tk_canvas.coords(img_btc_id, -500, -500)

        root.after(delay_ms, tick)

    tick()
    root.mainloop()


# =============================================================================
# Mode 3: Parallel HD Video / GIF / Keyframes Exporter
# =============================================================================

_W_ASSETS: Optional[BinarySceneAssets] = None


def _init_w(size: int) -> None:
    global _W_ASSETS
    cw = max(8, round(size / 108))
    ch = max(11, round(cw * 1.4))
    _W_ASSETS = BinarySceneAssets(out_size=size, cell_w=cw, cell_h=ch)


def _render_w(args: Tuple[int, float]) -> Tuple[int, bytes]:
    idx, ts = args
    assert _W_ASSETS is not None
    return idx, render_binary_frame(_W_ASSETS, ts).tobytes()


def export_binary_keyframes(out_dir: Path, size: int = DEFAULT_SIZE) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    times = [0.35, 1.15, 2.65, 3.85, 4.65, 5.25, 5.85, 6.75, 8.90]
    cw = max(8, round(size / 108))
    ch = max(11, round(cw * 1.4))
    b_assets = BinarySceneAssets(out_size=size, cell_w=cw, cell_h=ch)
    thumbs: List[Image.Image] = []
    paths: List[Path] = []

    print(f"Rendering {len(times)} binary (0/1) keyframes at {size}x{size} ({b_assets.cols}x{b_assets.rows} digits)...")
    t0 = time.perf_counter()
    for i, ts in enumerate(times):
        arr = render_binary_frame(b_assets, ts)
        img = Image.fromarray(arr, mode="RGB")
        p = out_dir / f"binary_kf_{i+1:02d}_t{ts:04.2f}s.png"
        img.save(p)
        paths.append(p)
        thumbs.append(img.resize((420, 420), Image.Resampling.LANCZOS))
        print(f"  [{i+1}/{len(times)}] t={ts:.2f}s -> {p.name}")

    sheet = Image.new("RGB", (420 * 3 + 24, 420 * 3 + 24), (5, 6, 10))
    for i, th in enumerate(thumbs):
        r, c = divmod(i, 3)
        sheet.paste(th, (c * (420 + 8) + 4, r * (420 + 8) + 4))
    sheet_path = out_dir / "contact_sheet_binary.png"
    sheet.save(sheet_path)
    paths.append(sheet_path)
    print(f"Binary keyframes + sheet done in {time.perf_counter() - t0:.1f}s -> {sheet_path}")
    return paths


def export_binary_video_and_gif(
    out_mp4: Path,
    out_gif: Optional[Path],
    size: int,
    fps: int,
    workers: int,
) -> None:
    n_frames = int(round(DURATION * fps))
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    t_start = time.perf_counter()
    print(f"Rendering {n_frames} binary (0/1) frames ({size}x{size} @ {fps} FPS) using {workers} workers...")

    cmd = [
        ffmpeg_exe, "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{size}x{size}", "-pix_fmt", "rgb24", "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264", "-preset", "medium", "-crf", "17",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    tasks = [(i, i / fps) for i in range(n_frames)]
    batch_size = max(workers * 4, 24)
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_w, initargs=(size,)) as ex:
        for start in range(0, n_frames, batch_size):
            chunk = tasks[start:start + batch_size]
            results = list(ex.map(_render_w, chunk))
            results.sort(key=lambda it: it[0])
            for _, raw in results:
                proc.stdin.write(raw)
            done = min(n_frames, start + batch_size)
            elapsed = time.perf_counter() - t_start
            rate = done / max(elapsed, 0.01)
            eta = (n_frames - done) / max(rate, 0.01)
            print(f"  Frame {done:4d}/{n_frames} ({100*done/n_frames:5.1f}%) - {rate:.1f} fps - ETA {eta:.1f}s")

    proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    if proc.wait() != 0:
        raise RuntimeError(f"FFmpeg MP4 failed:\n{err}")

    mp4_mb = out_mp4.stat().st_size / (1024 * 1024)
    print(f"Binary MP4 complete in {time.perf_counter() - t_start:.1f}s -> {out_mp4} ({mp4_mb:.2f} MB)")

    if out_gif is not None:
        print(f"Encoding looping binary GIF -> {out_gif}...")
        gif_size = min(size, 600)
        gif_fps = min(fps, 24)
        vf = (
            f"fps={gif_fps},scale={gif_size}:{gif_size}:flags=lanczos,"
            "split[s0][s1];[s0]palettegen=max_colors=192:stats_mode=diff[p];"
            "[s1][p]paletteuse=dither=bayer:bayer_scale=3"
        )
        res = subprocess.run([ffmpeg_exe, "-y", "-i", str(out_mp4), "-vf", vf, "-loop", "0", str(out_gif)],
                             capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"FFmpeg GIF failed:\n{res.stderr}")
        gif_mb = out_gif.stat().st_size / (1024 * 1024)
        print(f"Binary GIF complete -> {out_gif} ({gif_mb:.2f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Binary (0 & 1) Orange Flower -> Monero (XMR) Animation"
    )
    parser.add_argument("--window", action="store_true", help="Open native Python GUI window")
    parser.add_argument("--render", action="store_true", help="Render HD MP4 + GIF + keyframes")
    parser.add_argument("--keyframes", action="store_true", help="Render 9 HD binary keyframes only")
    parser.add_argument("--size", type=int, default=DEFAULT_SIZE, help="Output resolution (default: 1080)")
    parser.add_argument("--fps", type=int, default=DEFAULT_FPS, help="Video FPS (default: 60)")
    parser.add_argument("--workers", type=int, default=max(1, min(8, os.cpu_count() or 4)))
    parser.add_argument("--no-gif", action="store_true", help="Skip GIF when using --render")
    args = parser.parse_args()

    out_dir = Path(".").resolve()
    if args.window:
        run_window_animation(size=0 if args.size == DEFAULT_SIZE else args.size, fps=min(args.fps, 24))
    elif args.keyframes:
        export_binary_keyframes(out_dir / "keyframes_binary", size=args.size)
    elif args.render:
        export_binary_keyframes(out_dir / "keyframes_binary", size=args.size)
        export_binary_video_and_gif(
            out_mp4=out_dir / "monero_binary_morph.mp4",
            out_gif=None if args.no_gif else (out_dir / "monero_binary_morph.gif"),
            size=args.size,
            fps=args.fps,
            workers=args.workers,
        )
    else:
        run_terminal_animation(fps=min(args.fps, 22), loop=True)


if __name__ == "__main__":
    main()
