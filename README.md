# Monero (XMR) — Orange Flower Morph Animation (Binary `0` & `1` + HD Botanical)

Procedural Python animation transforming a detailed multi-layered orange flower (curved emerald stem, veined leaves, 30 3D-shaded petals with veins & dewdrops, Fibonacci center, and golden stamens) seamlessly into the official **Monero (XMR)** cryptocurrency emblem — available both in **glowing binary `0` & `1` (cypherpunk/Matrix style)** and **full HD vector/botanical shading**.

<p align="center">
  <img src="assets/preview_binary.gif" alt="Orange Flower to Monero XMR Binary 0 and 1 Animation" width="420" />
</p>

## Highlights

- **1-to-1 Geometric Petal Metamorphosis:** All 30 layered petals morph vertex-by-vertex in a cohesive clockwise vortex into the exact official Monero SVG proportions (`#FF6600` upper dome, `#FFFFFF` 45° monogram `M`, `#4C4C4C` lower shield).
- **Binary `0` & `1` Mode (`monero_binary_animation.py`):**
  - **Live TrueColor Terminal Player:** Runs directly in Windows Terminal / PowerShell / Linux / macOS with 24-bit ANSI colored `0` and `1` characters.
  - **Real ASCII Payload:** Encodes the live binary bits of `"MONERO XMR PRIVATE "` inside the locked emblem.
  - **Matrix Binary Rain + Optical Bloom:** Dynamic falling binary background columns, binary shockwave ripples, and binary-decoding `MONERO` typography.
- **Full Botanical HD Mode (`monero_flower_animation.py`):** 2× supersampled petals with botanical veins, translucent refractive dewdrops, Fibonacci phyllotaxis center, golden stamens, and studio specular light sweeps.
- **Zero-Install Web Demo (`index.html`):** Open `index.html` in any browser (or enable **GitHub Pages**) to play and scrub the live 60 FPS `0` & `1` animation interactively.

## Keyframes Preview

| Binary `0` & `1` Edition | Full Botanical HD Edition |
| :---: | :---: |
| ![Binary Contact Sheet](assets/contact_sheet_binary.png) | ![Botanical Contact Sheet](assets/contact_sheet.png) |

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Play LIVE in 0 and 1 directly in your terminal!
python monero_binary_animation.py

# 3. Play LIVE in a native Python GUI window (Space: pause, R: restart, Esc: quit)
python monero_binary_animation.py --window

# 4. Render 1080x1080 @ 60 FPS HD MP4 + looping GIF (binary 0 & 1)
python monero_binary_animation.py --render --size 1080 --fps 60
```

### Full Botanical (Non-Binary) Version

```bash
# Render 1080x1080 @ 60 FPS HD MP4 + looping GIF
python monero_flower_animation.py --size 1080 --fps 60

# Play live in a native Python GUI window
python monero_flower_animation.py --live
```

## Project Structure

- `monero_binary_animation.py` — Binary `0` & `1` engine (Live terminal TrueColor, Tkinter GUI window, and parallel HD MP4/GIF exporter).
- `monero_flower_animation.py` — Full botanical 30-petal & official Monero geometry/morph engine.
- `index.html` — Self-contained interactive 60 FPS web canvas version (GitHub Pages ready).
- `requirements.txt` — Python dependencies (`numpy`, `pillow`, `imageio-ffmpeg`).
- `assets/` — Lightweight preview GIF and 3×3 keyframe contact sheets for the README.

## License

MIT — see [LICENSE](LICENSE).
