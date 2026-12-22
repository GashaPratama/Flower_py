"""Parametric 3D geometry generator for the blooming tulip bouquet."""

from dataclasses import dataclass
import numpy as np

from shading import (
    shade_kraft_paper,
    shade_leaf,
    shade_petal,
    shade_ribbon,
    shade_stamen,
    shade_stem,
)


@dataclass
class ParticleCloud:
    """Packed particle buffers ready for GPU upload."""

    pos_closed: np.ndarray
    norm_closed: np.ndarray
    pos_opened: np.ndarray
    norm_opened: np.ndarray
    color: np.ndarray
    size: np.ndarray
    build_order: np.ndarray
    bloom_delay: np.ndarray
    kind: np.ndarray  # 0.0 = surface, 1.0 = dew droplet, 2.0 = ambient sparkle

    @property
    def count(self) -> int:
        return int(self.pos_closed.shape[0])


def _normalize(v: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(norms, 1e-8)


def _rotation_matrix_axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    """3x3 Rodrigues rotation matrix."""
    ax = axis / (np.linalg.norm(axis) + 1e-8)
    x, y, z = ax
    c = np.cos(angle)
    s = np.sin(angle)
    oc = 1.0 - c
    return np.array(
        [
            [c + x * x * oc, x * y * oc - z * s, x * z * oc + y * s],
            [y * x * oc + z * s, c + y * y * oc, y * z * oc - x * s],
            [z * x * oc - y * s, z * y * oc + x * s, c + z * z * oc],
        ],
        dtype=np.float32,
    )


def _align_y_to_dir(direction: np.ndarray) -> np.ndarray:
    """3x3 rotation matrix aligning +Y to `direction`."""
    d = direction / (np.linalg.norm(direction) + 1e-8)
    up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    dot = float(np.dot(up, d))
    if dot > 0.9999:
        return np.eye(3, dtype=np.float32)
    if dot < -0.9999:
        return _rotation_matrix_axis_angle(np.array([1.0, 0.0, 0.0], dtype=np.float32), np.pi)
    axis = np.cross(up, d)
    angle = float(np.arccos(np.clip(dot, -1.0, 1.0)))
    return _rotation_matrix_axis_angle(axis, angle)


def _sample_tube(
    points: np.ndarray,
    radii: np.ndarray,
    n_ring: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample a 3D curve as a dense particle tube with outward normals.

    Returns (positions, normals, t_along_curve).
    """
    m = points.shape[0]
    tangents = np.zeros_like(points)
    tangents[1:-1] = points[2:] - points[:-2]
    tangents[0] = points[1] - points[0]
    tangents[-1] = points[-1] - points[-2]
    tangents = _normalize(tangents)

    # Parallel transport frame to avoid twist artifacts
    normals_ref = np.zeros_like(points)
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    if abs(float(np.dot(ref, tangents[0]))) > 0.9:
        ref = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    n0 = np.cross(tangents[0], ref)
    n0 /= np.linalg.norm(n0) + 1e-8
    normals_ref[0] = n0
    for i in range(1, m):
        prev_n = normals_ref[i - 1]
        t_i = tangents[i]
        proj = prev_n - np.dot(prev_n, t_i) * t_i
        norm_p = np.linalg.norm(proj)
        if norm_p < 1e-6:
            proj = np.cross(t_i, np.array([0.0, 0.0, 1.0], dtype=np.float32))
            norm_p = np.linalg.norm(proj) + 1e-8
        normals_ref[i] = proj / norm_p

    binormals = _normalize(np.cross(tangents, normals_ref))

    # Jittered ring angles for organic voxel/diamond bead distribution
    theta = np.linspace(0.0, 2.0 * np.pi, n_ring, endpoint=False, dtype=np.float32)
    theta_grid = theta[np.newaxis, :] + rng.uniform(-0.18, 0.18, size=(m, n_ring)).astype(np.float32)

    cos_t = np.cos(theta_grid)[..., np.newaxis]
    sin_t = np.sin(theta_grid)[..., np.newaxis]

    rad_dirs = (
        normals_ref[:, np.newaxis, :] * cos_t + binormals[:, np.newaxis, :] * sin_t
    )
    pos = points[:, np.newaxis, :] + radii[:, np.newaxis, np.newaxis] * rad_dirs
    t_vals = np.repeat(np.linspace(0.0, 1.0, m, dtype=np.float32)[:, np.newaxis], n_ring, axis=1)

    return pos.reshape(-1, 3), _normalize(rad_dirs.reshape(-1, 3)), t_vals.reshape(-1)


def _petal_surface_local(
    u: np.ndarray,
    v: np.ndarray,
    bloom: float,
    is_outer: bool,
    scale: float,
) -> np.ndarray:
    """Parametric tulip petal in local flower space (base at origin, growing +Y, facing +Z)."""
    # Width envelope: classic tulip teardrop/spoon shape
    u_c = np.clip(u, 0.0, 1.0)
    base_width = 0.25 if is_outer else 0.22
    width = base_width * np.power(np.maximum(np.sin(np.pi * np.power(u_c, 0.68)), 0.0), 0.72) + 0.028 * (1.0 - u_c)
    x = v * width

    # Longitudinal height & chalice curvature
    height = (0.54 if is_outer else 0.56) * scale
    y_spine = height * (u_c - 0.06 * np.power(u_c, 3.0))

    # Closed vs opened radial profile (along +Z outward from flower axis)
    r_base = 0.045 if is_outer else 0.032
    belly_closed = 0.145 if is_outer else 0.118
    tip_in_closed = -0.055 if is_outer else -0.072
    z_closed = r_base + belly_closed * np.sin(np.pi * np.power(u_c, 0.75)) + tip_in_closed * np.power(u_c, 2.2)

    # Opened: flares outward with graceful tip recurve
    flare = 0.29 if is_outer else 0.19
    recurve = 0.07 * np.power(u_c, 2.6) if is_outer else 0.03 * np.power(u_c, 2.4)
    z_opened = r_base + flare * np.power(u_c, 0.95) + 0.08 * np.sin(np.pi * u_c) + recurve

    z_spine = (1.0 - bloom) * z_closed + bloom * z_opened

    # Transverse cupping (edges curl inward toward flower center)
    cup_strength = (0.095 if is_outer else 0.085) * (1.0 - 0.35 * bloom) * (0.35 + 0.65 * np.sin(np.pi * u_c))
    z_cup = -cup_strength * (v * v)

    # Subtle longitudinal pleat/fold along the petal
    fold = 0.008 * np.cos(v * np.pi * 2.5) * np.sin(np.pi * u_c)

    z = (z_spine + z_cup + fold) * scale
    y = y_spine - 0.04 * bloom * np.power(u_c, 2.0) * scale

    return np.stack([x * scale, y, z], axis=-1).astype(np.float32)


def _petal_with_normals(
    u: np.ndarray,
    v: np.ndarray,
    bloom: float,
    is_outer: bool,
    scale: float,
) -> tuple[np.ndarray, np.ndarray]:
    eps = 1e-3
    p = _petal_surface_local(u, v, bloom, is_outer, scale)
    pu = _petal_surface_local(u + eps, v, bloom, is_outer, scale) - _petal_surface_local(u - eps, v, bloom, is_outer, scale)
    pv = _petal_surface_local(u, v + eps, bloom, is_outer, scale) - _petal_surface_local(u, v - eps, bloom, is_outer, scale)
    # Cross product oriented outward (+Z)
    n = _normalize(np.cross(pv, pu))
    return p, n


def _leaf_surface_local(
    u: np.ndarray,
    v: np.ndarray,
    length: float,
    width: float,
    arch: float,
    twist: float,
) -> np.ndarray:
    """Parametric elongated tulip leaf with midrib V-fold and graceful arch."""
    u_c = np.clip(u, 0.0, 1.0)
    w = width * np.power(np.maximum(np.sin(np.pi * np.power(u_c, 0.62)), 0.0), 0.8) + 0.015 * (1.0 - u_c)
    x_raw = v * w
    y = length * (u_c - 0.16 * np.power(u_c, 2.8) * arch)
    z_raw = arch * 0.28 * length * np.power(u_c, 1.85) + 0.032 * np.abs(v) * np.sin(np.pi * u_c)

    ang = twist * u_c
    ca = np.cos(ang)
    sa = np.sin(ang)
    x = x_raw * ca - z_raw * sa
    z = x_raw * sa + z_raw * ca
    return np.stack([x, y, z], axis=-1).astype(np.float32)


def _kraft_surface(u: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Stylized pleated kraft-paper cone wrapping the lower bouquet."""
    # u in [0, 1]: 0 at bottom tip (-1.68), 1 at flared top rim (+0.02)
    y_bot = -1.68
    y_top = 0.02
    # Asymmetric back collar slightly taller like florist wrapping
    collar = 0.14 * np.power(np.clip(u - 0.55, 0.0, 1.0) / 0.45, 1.6) * (0.5 - 0.5 * np.cos(theta))
    y = y_bot + (y_top - y_bot) * u + collar

    # Waist pinched at ribbon (u ~ 0.50 -> y ~ -0.83)
    waist_pinch = 1.0 - 0.34 * np.exp(-((u - 0.50) / 0.13) ** 2)
    base_r = 0.06 + 0.56 * np.power(u, 1.15)
    # Lower skirt flares slightly below the ribbon
    skirt = 0.10 * np.exp(-((u - 0.18) / 0.16) ** 2)
    pleats = 1.0 + 0.075 * np.sin(theta * 9.0 + u * 2.2) * np.clip(u, 0.15, 1.0)
    r = (base_r * waist_pinch + skirt) * pleats

    x = r * np.cos(theta)
    z = r * np.sin(theta)
    return np.stack([x, y, z], axis=-1).astype(np.float32)


def generate_bouquet(seed: int = 42) -> ParticleCloud:
    """Build the entire 3D tulip bouquet, kraft wrap, ribbon, dew, and sparkles."""
    rng = np.random.default_rng(seed)

    pos_c_list: list[np.ndarray] = []
    norm_c_list: list[np.ndarray] = []
    pos_o_list: list[np.ndarray] = []
    norm_o_list: list[np.ndarray] = []
    col_list: list[np.ndarray] = []
    size_list: list[np.ndarray] = []
    delay_list: list[np.ndarray] = []
    kind_list: list[np.ndarray] = []

    def add_static(pos: np.ndarray, norm: np.ndarray, col: np.ndarray, sz: float = 1.0, kind: float = 0.0) -> None:
        n = pos.shape[0]
        pos_c_list.append(pos.astype(np.float32))
        norm_c_list.append(norm.astype(np.float32))
        pos_o_list.append(pos.astype(np.float32))
        norm_o_list.append(norm.astype(np.float32))
        col_list.append(col.astype(np.float32))
        size_list.append(np.full(n, sz, dtype=np.float32))
        delay_list.append(np.zeros(n, dtype=np.float32))
        kind_list.append(np.full(n, kind, dtype=np.float32))

    # 1. Define 7 tulips in a natural multi-tiered bouquet arrangement
    # (head_pos, tilt_dir, scale, yaw_offset, hue_shift, bloom_delay)
    tulip_specs = [
        # Central hero tulip
        (np.array([0.00, 1.38, 0.02]), np.array([0.03, 1.0, 0.04]), 1.06, 0.15, 0.0, 0.00),
        # Inner-mid ring (3 tulips)
        (np.array([-0.42, 1.10, 0.24]), np.array([-0.26, 0.94, 0.16]), 0.96, 0.70, 0.4, 0.08),
        (np.array([0.44, 1.06, 0.18]), np.array([0.28, 0.94, 0.14]), 0.95, 1.85, -0.3, 0.11),
        (np.array([-0.04, 1.14, -0.40]), np.array([-0.03, 0.93, -0.28]), 0.98, 2.90, 0.2, 0.06),
        # Outer ring (3 tulips)
        (np.array([-0.68, 0.78, -0.18]), np.array([-0.44, 0.86, -0.12]), 0.90, 1.10, -0.5, 0.16),
        (np.array([0.66, 0.74, -0.22]), np.array([0.42, 0.87, -0.15]), 0.90, 2.35, 0.5, 0.18),
        (np.array([0.08, 0.76, 0.52]), np.array([0.06, 0.86, 0.36]), 0.92, 0.45, -0.2, 0.14),
    ]

    gather_pt = np.array([0.0, -0.85, 0.0], dtype=np.float32)

    for idx, (head_pos, tilt_dir, scale, yaw_off, hue_shift, t_delay) in enumerate(tulip_specs):
        head_pos = head_pos.astype(np.float32)
        rot_head = _align_y_to_dir(tilt_dir.astype(np.float32))

        # --- Curved 3D Stem ---
        t_stem = np.linspace(0.0, 1.0, 95, dtype=np.float32)
        p0 = np.array([head_pos[0] * 0.12, -1.62, head_pos[2] * 0.12], dtype=np.float32)
        p1 = gather_pt + np.array([head_pos[0] * 0.18, 0.25, head_pos[2] * 0.18], dtype=np.float32)
        p2 = head_pos - (tilt_dir / (np.linalg.norm(tilt_dir) + 1e-8)) * 0.45
        p3 = head_pos

        om = (1.0 - t_stem)[:, np.newaxis]
        t_col = t_stem[:, np.newaxis]
        stem_pts = (om**3) * p0 + 3.0 * (om**2) * t_col * p1 + 3.0 * om * (t_col**2) * p2 + (t_col**3) * p3
        stem_rad = np.full(95, 0.024 * scale, dtype=np.float32)
        # Slight swelling at receptacle
        stem_rad[-8:] *= np.linspace(1.0, 1.45, 8, dtype=np.float32)
        s_pos, s_norm, s_t = _sample_tube(stem_pts, stem_rad, n_ring=12, rng=rng)
        add_static(s_pos, s_norm, shade_stem(s_t), sz=1.0)

        # --- Inner Stamens (6) & Central Pistil (1) ---
        for st_i in range(6):
            ang = yaw_off + st_i * (np.pi / 3.0)
            st_t = np.linspace(0.0, 1.0, 18, dtype=np.float32)
            st_r = 0.022 + 0.045 * np.sin(st_t * np.pi * 0.65)
            st_local = np.stack(
                [st_r * np.cos(ang), st_t * 0.26 * scale, st_r * np.sin(ang)],
                axis=-1,
            ).astype(np.float32)
            st_world = (st_local @ rot_head.T) + head_pos
            st_rad = np.where(st_t > 0.62, 0.013, 0.006).astype(np.float32) * scale
            p_st, n_st, t_st_val = _sample_tube(st_world, st_rad, n_ring=6, rng=rng)
            add_static(p_st, n_st, shade_stamen(t_st_val, is_pistil=False), sz=0.85)

        pis_t = np.linspace(0.0, 1.0, 20, dtype=np.float32)
        pis_local = np.stack([np.zeros_like(pis_t), pis_t * 0.29 * scale, np.zeros_like(pis_t)], axis=-1).astype(np.float32)
        pis_world = (pis_local @ rot_head.T) + head_pos
        pis_rad = (0.012 + 0.009 * np.exp(-((pis_t - 0.92) / 0.12) ** 2)) * scale
        p_pis, n_pis, t_pis_val = _sample_tube(pis_world, pis_rad.astype(np.float32), n_ring=7, rng=rng)
        add_static(p_pis, n_pis, shade_stamen(t_pis_val, is_pistil=True), sz=0.90)

        # --- 6 Parametric Petals (3 inner, 3 outer) ---
        nu, nv = 34, 24
        u_grid, v_grid = np.meshgrid(
            np.linspace(0.02, 1.0, nu, dtype=np.float32),
            np.linspace(-1.0, 1.0, nv, dtype=np.float32),
            indexing="ij",
        )
        u_flat = u_grid.ravel()
        v_flat = v_grid.ravel()

        for p_idx in range(6):
            is_outer = p_idx >= 3
            az = yaw_off + (p_idx % 3) * (2.0 * np.pi / 3.0) + (np.pi / 3.0 if is_outer else 0.0)
            rot_az = _rotation_matrix_axis_angle(np.array([0.0, 1.0, 0.0], dtype=np.float32), az)
            rot_petal = rot_head @ rot_az

            # Slight organic jitter on u, v for bead-grid richness
            u_j = np.clip(u_flat + rng.uniform(-0.008, 0.008, size=u_flat.shape).astype(np.float32), 0.01, 1.0)
            v_j = np.clip(v_flat + rng.uniform(-0.02, 0.02, size=v_flat.shape).astype(np.float32), -1.0, 1.0)

            pc_loc, nc_loc = _petal_with_normals(u_j, v_j, bloom=0.0, is_outer=is_outer, scale=scale)
            po_loc, no_loc = _petal_with_normals(u_j, v_j, bloom=1.0, is_outer=is_outer, scale=scale)

            pc_world = (pc_loc @ rot_petal.T) + head_pos
            nc_world = _normalize(nc_loc @ rot_petal.T)
            po_world = (po_loc @ rot_petal.T) + head_pos
            no_world = _normalize(no_loc @ rot_petal.T)

            petal_col = shade_petal(u_j, v_j, is_outer=is_outer, hue_shift=hue_shift)
            p_delay = t_delay + (0.0 if is_outer else 0.07)

            pos_c_list.append(pc_world)
            norm_c_list.append(nc_world)
            pos_o_list.append(po_world)
            norm_o_list.append(no_world)
            col_list.append(petal_col)
            size_list.append(np.full(u_j.shape[0], 1.0, dtype=np.float32))
            delay_list.append(np.full(u_j.shape[0], p_delay, dtype=np.float32))
            kind_list.append(np.zeros(u_j.shape[0], dtype=np.float32))

            # --- Procedural Dew Droplets on this petal ---
            n_drops = 8
            du = rng.uniform(0.30, 0.86, size=n_drops).astype(np.float32)
            dv = rng.uniform(-0.62, 0.62, size=n_drops).astype(np.float32)
            dc_loc, dnc_loc = _petal_with_normals(du, dv, bloom=0.0, is_outer=is_outer, scale=scale)
            do_loc, dno_loc = _petal_with_normals(du, dv, bloom=1.0, is_outer=is_outer, scale=scale)

            # Offset slightly outward along surface normal so droplets sit cleanly on top
            dc_world = ((dc_loc + dnc_loc * 0.012) @ rot_petal.T) + head_pos
            dnc_world = _normalize(dnc_loc @ rot_petal.T)
            do_world = ((do_loc + dno_loc * 0.012) @ rot_petal.T) + head_pos
            dno_world = _normalize(dno_loc @ rot_petal.T)

            dew_col = np.tile(np.array([0.92, 0.97, 1.00], dtype=np.float32), (n_drops, 1))
            pos_c_list.append(dc_world)
            norm_c_list.append(dnc_world)
            pos_o_list.append(do_world)
            norm_o_list.append(dno_world)
            col_list.append(dew_col)
            size_list.append(rng.uniform(0.85, 1.12, size=n_drops).astype(np.float32))
            delay_list.append(np.full(n_drops, p_delay, dtype=np.float32))
            kind_list.append(np.ones(n_drops, dtype=np.float32))

    # 2. Elongated Tulip Leaves emerging around the bouquet
    n_leaves = 14
    l_nu, l_nv = 72, 18
    lu_g, lv_g = np.meshgrid(
        np.linspace(0.0, 1.0, l_nu, dtype=np.float32),
        np.linspace(-1.0, 1.0, l_nv, dtype=np.float32),
        indexing="ij",
    )
    lu_f = np.clip(lu_g.ravel() + rng.uniform(-0.006, 0.006, size=lu_g.size).astype(np.float32), 0.0, 1.0)
    lv_f = np.clip(lv_g.ravel() + rng.uniform(-0.03, 0.03, size=lv_g.size).astype(np.float32), -1.0, 1.0)

    for lf in range(n_leaves):
        az = lf * (2.0 * np.pi / n_leaves) + rng.uniform(-0.14, 0.14)
        rot_az = _rotation_matrix_axis_angle(np.array([0.0, 1.0, 0.0], dtype=np.float32), az)
        length = float(rng.uniform(1.05, 1.48))
        width = float(rng.uniform(0.11, 0.16))
        arch = float(rng.uniform(0.55, 1.05))
        twist = float(rng.uniform(-0.45, 0.45))

        eps = 1e-3
        p_lf = _leaf_surface_local(lu_f, lv_f, length, width, arch, twist)
        pu = _leaf_surface_local(lu_f + eps, lv_f, length, width, arch, twist) - _leaf_surface_local(lu_f - eps, lv_f, length, width, arch, twist)
        pv = _leaf_surface_local(lu_f, lv_f + eps, length, width, arch, twist) - _leaf_surface_local(lu_f, lv_f - eps, length, width, arch, twist)
        n_lf = _normalize(np.cross(pv, pu))

        base_offset = np.array([np.cos(az) * 0.16, -0.58 + rng.uniform(-0.12, 0.14), np.sin(az) * 0.16], dtype=np.float32)
        p_lf_world = (p_lf @ rot_az.T) + base_offset
        n_lf_world = _normalize(n_lf @ rot_az.T)
        add_static(p_lf_world, n_lf_world, shade_leaf(lu_f, lv_f), sz=1.0)

    # 3. Kraft-Paper Cone Wrap
    k_nu, k_nt = 95, 180
    ku_g, kt_g = np.meshgrid(
        np.linspace(0.02, 1.0, k_nu, dtype=np.float32),
        np.linspace(0.0, 2.0 * np.pi, k_nt, endpoint=False, dtype=np.float32),
        indexing="ij",
    )
    ku_f = np.clip(ku_g.ravel() + rng.uniform(-0.004, 0.004, size=ku_g.size).astype(np.float32), 0.01, 1.0)
    kt_f = kt_g.ravel() + rng.uniform(-0.015, 0.015, size=kt_g.size).astype(np.float32)

    eps = 1e-3
    kp = _kraft_surface(ku_f, kt_f)
    kpu = _kraft_surface(ku_f + eps, kt_f) - _kraft_surface(ku_f - eps, kt_f)
    kpt = _kraft_surface(ku_f, kt_f + eps) - _kraft_surface(ku_f, kt_f - eps)
    kn = _normalize(np.cross(kpu, kpt))
    add_static(kp, kn, shade_kraft_paper(ku_f, kt_f), sz=1.02)

    # 4. Tied Satin Ribbon (waist band + 2 bow loops + 2 flowing tails)
    # Waist band
    r_nt = 140
    r_nv = 10
    rt_g, rv_g = np.meshgrid(
        np.linspace(0.0, 2.0 * np.pi, r_nt, endpoint=False, dtype=np.float32),
        np.linspace(-0.5, 0.5, r_nv, dtype=np.float32),
        indexing="ij",
    )
    rt_f = rt_g.ravel()
    rv_f = rv_g.ravel()
    ru_f = 0.50 + rv_f * 0.065
    # Sit just outside the kraft paper waist
    rb_pos = _kraft_surface(ru_f, rt_f)
    rb_pos[:, 0] *= 1.06
    rb_pos[:, 2] *= 1.06
    rb_norm = _normalize(np.stack([rb_pos[:, 0], np.zeros_like(rb_pos[:, 1]), rb_pos[:, 2]], axis=-1))
    add_static(rb_pos, rb_norm, shade_ribbon(rv_f + 0.5), sz=1.05)

    # Bow knot + 2 loops on front (+Z)
    knot_u = np.linspace(0.0, 1.0, 40, dtype=np.float32)
    for side in (-1.0, 1.0):
        # Bow loop parametric tube
        loop_t = np.linspace(0.0, 2.0 * np.pi, 55, dtype=np.float32)
        lx = side * (0.04 + 0.22 * np.power(np.maximum(np.sin(loop_t * 0.5), 0.0), 0.8) * np.cos(loop_t * 0.5 - 0.3))
        ly = -0.83 + 0.11 * np.sin(loop_t)
        lz = 0.31 + 0.06 * np.sin(loop_t * 0.5)
        loop_pts = np.stack([lx, ly, lz], axis=-1).astype(np.float32)
        loop_rad = np.full(55, 0.026, dtype=np.float32)
        p_lp, n_lp, t_lp = _sample_tube(loop_pts, loop_rad, n_ring=10, rng=rng)
        add_static(p_lp, n_lp, shade_ribbon(t_lp), sz=1.02)

        # Flowing ribbon tail
        tail_t = np.linspace(0.0, 1.0, 45, dtype=np.float32)
        tx = side * (0.03 + 0.16 * tail_t + 0.03 * np.sin(tail_t * 5.0))
        ty = -0.85 - 0.42 * tail_t
        tz = 0.31 + 0.04 * np.sin(tail_t * 4.0) + 0.03 * tail_t
        tail_pts = np.stack([tx, ty, tz], axis=-1).astype(np.float32)
        tail_rad = np.linspace(0.024, 0.015, 45, dtype=np.float32)
        p_tl, n_tl, t_tl = _sample_tube(tail_pts, tail_rad, n_ring=8, rng=rng)
        add_static(p_tl, n_tl, shade_ribbon(t_tl), sz=1.02)

    # Center knot
    knot_pts = np.stack(
        [np.zeros_like(knot_u), -0.85 + 0.04 * knot_u, np.full_like(knot_u, 0.31)],
        axis=-1,
    ).astype(np.float32)
    p_kn, n_kn, t_kn = _sample_tube(knot_pts, np.full(40, 0.038, dtype=np.float32), n_ring=10, rng=rng)
    add_static(p_kn, n_kn, shade_ribbon(t_kn), sz=1.05)

    # 5. Ambient Floating Sparkles / Micro-Petal Particles
    n_sp = 360
    sp_r = rng.uniform(0.65, 1.75, size=n_sp).astype(np.float32)
    sp_theta = rng.uniform(0.0, 2.0 * np.pi, size=n_sp).astype(np.float32)
    sp_y = rng.uniform(-1.55, 1.75, size=n_sp).astype(np.float32)
    sp_pos = np.stack([sp_r * np.cos(sp_theta), sp_y, sp_r * np.sin(sp_theta)], axis=-1).astype(np.float32)
    sp_norm = _normalize(sp_pos)

    # Mix of warm gold sparkles, pearl white, and soft rose motes
    sp_palette = np.array(
        [
            [1.00, 0.88, 0.62],
            [1.00, 0.72, 0.82],
            [0.98, 0.96, 1.00],
        ],
        dtype=np.float32,
    )
    sp_col = sp_palette[rng.integers(0, 3, size=n_sp)]
    add_static(sp_pos, sp_norm, sp_col, sz=1.10, kind=2.0)

    # Concatenate all buffers
    pos_c = np.concatenate(pos_c_list, axis=0)
    norm_c = np.concatenate(norm_c_list, axis=0)
    pos_o = np.concatenate(pos_o_list, axis=0)
    norm_o = np.concatenate(norm_o_list, axis=0)
    color = np.concatenate(col_list, axis=0)
    size = np.concatenate(size_list, axis=0)
    bloom_delay = np.concatenate(delay_list, axis=0)
    kind = np.concatenate(kind_list, axis=0)

    # Compute bottom-to-top build_order in [0, 1] for Phase 1 assembly
    y_min = float(np.min(pos_c[:, 1]))
    y_max = float(np.max(pos_c[:, 1]))
    y_norm = np.clip((pos_c[:, 1] - y_min) / (y_max - y_min + 1e-6), 0.0, 1.0)
    jitter = rng.uniform(-0.04, 0.04, size=pos_c.shape[0]).astype(np.float32)
    build_order = np.clip(y_norm + jitter, 0.0, 1.0).astype(np.float32)
    # Ambient sparkles fade/drift in gently near the end of Phase 1
    build_order[kind == 2.0] = rng.uniform(0.55, 0.98, size=int(np.sum(kind == 2.0))).astype(np.float32)

    return ParticleCloud(
        pos_closed=pos_c,
        norm_closed=norm_c,
        pos_opened=pos_o,
        norm_opened=norm_o,
        color=color,
        size=size,
        build_order=build_order,
        bloom_delay=bloom_delay,
        kind=kind,
    )
