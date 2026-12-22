"""3D directional lighting configuration and CPU/GPU lighting helpers."""

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class LightingConfig:
    """Directional 3D lighting parameters for the diamond-art bouquet."""

    key_dir: tuple[float, float, float] = (0.55, 0.72, 0.62)
    key_color: tuple[float, float, float] = (1.00, 0.96, 0.92)
    fill_dir: tuple[float, float, float] = (-0.65, 0.25, -0.45)
    fill_color: tuple[float, float, float] = (0.28, 0.32, 0.45)
    ambient_color: tuple[float, float, float] = (0.22, 0.20, 0.25)
    specular_strength: float = 0.38
    shininess: float = 28.0


def _norm_vec(v: tuple[float, float, float]) -> tuple[float, float, float]:
    arr = np.array(v, dtype=np.float32)
    arr = arr / (np.linalg.norm(arr) + 1e-8)
    return float(arr[0]), float(arr[1]), float(arr[2])


def compute_cpu_lighting(
    normals: np.ndarray,
    base_colors: np.ndarray,
    view_dir: np.ndarray,
    cfg: LightingConfig = LightingConfig(),
) -> np.ndarray:
    """Compute ambient + diffuse + subtle Blinn-Phong specular lighting on CPU."""
    k_dir = np.array(_norm_vec(cfg.key_dir), dtype=np.float32)
    f_dir = np.array(_norm_vec(cfg.fill_dir), dtype=np.float32)

    n_dot_k = np.maximum(np.sum(normals * k_dir, axis=-1, keepdims=True), 0.0)
    # Soft wrap lighting for petals so back-lit folds still read cleanly
    wrap_k = np.maximum((np.sum(normals * k_dir, axis=-1, keepdims=True) + 0.25) / 1.25, 0.0)
    n_dot_f = np.maximum(np.sum(normals * f_dir, axis=-1, keepdims=True), 0.0)

    half_vec = k_dir + view_dir
    half_vec = half_vec / (np.linalg.norm(half_vec, axis=-1, keepdims=True) + 1e-8)
    spec = np.power(np.maximum(np.sum(normals * half_vec, axis=-1, keepdims=True), 0.0), cfg.shininess)

    amb = np.array(cfg.ambient_color, dtype=np.float32)
    k_col = np.array(cfg.key_color, dtype=np.float32)
    f_col = np.array(cfg.fill_color, dtype=np.float32)

    lit = base_colors * (amb + wrap_k * k_col * 0.85 + n_dot_f * f_col * 0.45)
    lit = lit + k_col * (spec * cfg.specular_strength * (0.4 + 0.6 * n_dot_k))
    return np.clip(lit, 0.0, 1.0).astype(np.float32)


def get_shader_lighting_uniforms(cfg: LightingConfig = LightingConfig()) -> dict[str, tuple[float, float, float] | float]:
    """Return normalized lighting uniforms for the ModernGL shader."""
    return {
        "u_key_dir": _norm_vec(cfg.key_dir),
        "u_key_color": cfg.key_color,
        "u_fill_dir": _norm_vec(cfg.fill_dir),
        "u_fill_color": cfg.fill_color,
        "u_ambient_color": cfg.ambient_color,
        "u_spec_strength": cfg.specular_strength,
        "u_shininess": cfg.shininess,
    }
