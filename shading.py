"""Procedural shading and color-mixing utilities (no image textures)."""

import numpy as np


def clamp(x: np.ndarray | float, lo: float = 0.0, hi: float = 1.0) -> np.ndarray | float:
    return np.clip(x, lo, hi)


def mix(a: np.ndarray, b: np.ndarray, t: np.ndarray | float) -> np.ndarray:
    """Linearly interpolate between a and b by factor t."""
    t_arr = np.asarray(t, dtype=np.float32)
    if t_arr.ndim < a.ndim:
        t_arr = t_arr[..., np.newaxis]
    return a * (1.0 - t_arr) + b * t_arr


def smoothstep(edge0: float, edge1: float, x: np.ndarray | float) -> np.ndarray | float:
    """Hermite smoothstep interpolation."""
    t = clamp((np.asarray(x, dtype=np.float32) - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def smootherstep(edge0: float, edge1: float, x: np.ndarray | float) -> np.ndarray | float:
    """Ken Perlin's C2-continuous smootherstep."""
    t = clamp((np.asarray(x, dtype=np.float32) - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def hash_noise(u: np.ndarray, v: np.ndarray, seed: float = 0.0) -> np.ndarray:
    """Deterministic pseudo-random value noise in [0, 1] from 2D coordinates."""
    n = np.sin(u * 127.1 + v * 311.7 + seed * 74.7) * 43758.5453123
    return n - np.floor(n)


def shade_petal(
    u: np.ndarray,
    v: np.ndarray,
    is_outer: bool,
    hue_shift: float = 0.0,
) -> np.ndarray:
    """Compute procedural pink/rose gradient with subtle veins for tulip petals.

    u in [0, 1]: 0 at base/heart, 1 at tip.
    v in [-1, 1]: -1..1 across petal width, 0 at center rib.
    """
    n = u.shape[0]

    # Rich botanical rose-pink palette
    base_deep = np.array([0.62, 0.07, 0.28], dtype=np.float32)      # deep magenta-crimson heart
    mid_rose = np.array([0.92, 0.28, 0.50], dtype=np.float32)       # vibrant rose pink
    upper_blush = np.array([0.98, 0.64, 0.76], dtype=np.float32)    # soft blush pink
    tip_cream = np.array([1.00, 0.87, 0.90], dtype=np.float32)      # delicate pearl-blush tip

    if is_outer:
        # Outer petals have slightly deeper/cooler rose outer tones
        base_deep = np.array([0.56, 0.05, 0.26], dtype=np.float32)
        mid_rose = np.array([0.88, 0.24, 0.47], dtype=np.float32)

    # Subtle per-tulip warmth/coolness variation
    shift = np.array([hue_shift * 0.06, -hue_shift * 0.03, hue_shift * 0.05], dtype=np.float32)
    base_deep = np.clip(base_deep + shift, 0.0, 1.0)
    mid_rose = np.clip(mid_rose + shift, 0.0, 1.0)

    col = np.broadcast_to(base_deep, (n, 3)).copy()
    t_mid = smoothstep(0.04, 0.42, u)
    col = mix(col, np.broadcast_to(mid_rose, (n, 3)), t_mid)

    t_blush = smoothstep(0.38, 0.82, u)
    col = mix(col, np.broadcast_to(upper_blush, (n, 3)), t_blush)

    # Soften edges & tips into delicate blush-cream
    edge_dist = np.abs(v)
    tip_factor = smoothstep(0.75, 1.0, u) * 0.65 + smoothstep(0.68, 1.0, edge_dist) * smoothstep(0.30, 0.90, u) * 0.45
    col = mix(col, np.broadcast_to(tip_cream, (n, 3)), np.clip(tip_factor, 0.0, 0.85))

    # Subtle longitudinal vein lines radiating from base
    vein_freq = 16.0
    vein_phase = v * vein_freq + np.sin(u * 6.0) * 0.4
    vein_wave = np.power(0.5 + 0.5 * np.cos(vein_phase * np.pi), 6.0)
    vein_mask = smoothstep(0.08, 0.30, u) * (1.0 - smoothstep(0.80, 0.98, u))
    vein_tint = np.array([0.74, 0.14, 0.36], dtype=np.float32)
    col = mix(col, np.broadcast_to(vein_tint, (n, 3)), vein_wave * vein_mask * 0.24)

    # Central midrib highlight
    midrib = np.exp(- (v * 9.0) ** 2) * (1.0 - smoothstep(0.7, 1.0, u))
    col = np.clip(col + midrib[:, np.newaxis] * 0.05, 0.0, 1.0)

    # Subtle diamond-bead micro-sparkle variation per particle
    grain = (hash_noise(u * 40.0, v * 40.0, seed=1.3) - 0.5) * 0.05
    return np.clip(col + grain[:, np.newaxis], 0.0, 1.0).astype(np.float32)


def shade_stem(t: np.ndarray) -> np.ndarray:
    """Botanical green gradient along stem t in [0, 1] (bottom to flower base)."""
    n = t.shape[0]
    dark_olive = np.array([0.14, 0.30, 0.14], dtype=np.float32)
    sage_green = np.array([0.24, 0.48, 0.22], dtype=np.float32)
    upper_mint = np.array([0.36, 0.58, 0.28], dtype=np.float32)

    col = mix(
        np.broadcast_to(dark_olive, (n, 3)),
        np.broadcast_to(sage_green, (n, 3)),
        smoothstep(0.0, 0.6, t),
    )
    col = mix(col, np.broadcast_to(upper_mint, (n, 3)), smoothstep(0.72, 1.0, t))
    return col.astype(np.float32)


def shade_leaf(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Elongated tulip leaf shading with central midrib and waxy sheen."""
    n = u.shape[0]
    base_green = np.array([0.12, 0.28, 0.13], dtype=np.float32)
    mid_green = np.array([0.20, 0.44, 0.20], dtype=np.float32)
    tip_green = np.array([0.32, 0.56, 0.27], dtype=np.float32)

    col = mix(
        np.broadcast_to(base_green, (n, 3)),
        np.broadcast_to(mid_green, (n, 3)),
        smoothstep(0.05, 0.55, u),
    )
    col = mix(col, np.broadcast_to(tip_green, (n, 3)), smoothstep(0.65, 1.0, u))

    # Subtle paler central vein
    rib = np.exp(- (v * 7.5) ** 2) * (1.0 - smoothstep(0.85, 1.0, u))
    rib_col = np.array([0.42, 0.64, 0.34], dtype=np.float32)
    col = mix(col, np.broadcast_to(rib_col, (n, 3)), rib * 0.35)
    return col.astype(np.float32)


def shade_stamen(t: np.ndarray, is_pistil: bool = False) -> np.ndarray:
    """Warm golden-amber stamens and pale chartreuse-ivory pistil."""
    n = t.shape[0]
    if is_pistil:
        base = np.array([0.55, 0.72, 0.35], dtype=np.float32)
        tip = np.array([0.92, 0.94, 0.68], dtype=np.float32)
        return mix(
            np.broadcast_to(base, (n, 3)),
            np.broadcast_to(tip, (n, 3)),
            smoothstep(0.55, 0.95, t),
        ).astype(np.float32)

    filament = np.array([0.96, 0.88, 0.62], dtype=np.float32)
    anther_gold = np.array([0.95, 0.66, 0.14], dtype=np.float32)
    anther_dark = np.array([0.52, 0.25, 0.08], dtype=np.float32)
    col = mix(
        np.broadcast_to(filament, (n, 3)),
        np.broadcast_to(anther_gold, (n, 3)),
        smoothstep(0.55, 0.72, t),
    )
    col = mix(col, np.broadcast_to(anther_dark, (n, 3)), smoothstep(0.86, 1.0, t) * 0.55)
    return col.astype(np.float32)


def shade_kraft_paper(u: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Stylized kraft-paper cone shading (warm brownish-tan with subtle fiber grain)."""
    n = u.shape[0]
    tan_dark = np.array([0.52, 0.36, 0.22], dtype=np.float32)
    tan_mid = np.array([0.72, 0.53, 0.35], dtype=np.float32)
    tan_light = np.array([0.82, 0.64, 0.45], dtype=np.float32)

    col = mix(
        np.broadcast_to(tan_dark, (n, 3)),
        np.broadcast_to(tan_mid, (n, 3)),
        smoothstep(0.0, 0.55, u),
    )
    col = mix(col, np.broadcast_to(tan_light, (n, 3)), smoothstep(0.75, 1.0, u) * 0.6)

    # Paper fiber speckles + pleat shading
    pleat = 0.5 + 0.5 * np.sin(theta * 9.0 + u * 2.0)
    fiber = (hash_noise(u * 80.0, theta * 30.0, seed=4.2) - 0.5) * 0.09
    col = col * (0.90 + 0.14 * pleat[:, np.newaxis]) + fiber[:, np.newaxis]
    return np.clip(col, 0.0, 1.0).astype(np.float32)


def shade_ribbon(t: np.ndarray) -> np.ndarray:
    """Rich satin dusty-rose / burgundy-berry ribbon."""
    n = t.shape[0]
    deep_berry = np.array([0.54, 0.09, 0.22], dtype=np.float32)
    satin_rose = np.array([0.82, 0.22, 0.38], dtype=np.float32)
    sheen = np.power(np.sin(t * np.pi), 2.0)
    return mix(
        np.broadcast_to(deep_berry, (n, 3)),
        np.broadcast_to(satin_rose, (n, 3)),
        sheen * 0.75 + 0.15,
    ).astype(np.float32)
