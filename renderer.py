"""ModernGL diamond-art / voxel particle renderer (interactive + headless MP4)."""

from dataclasses import dataclass
import math
import time
import numpy as np
import moderngl

from geometry import ParticleCloud
from lighting import get_shader_lighting_uniforms


BG_VERT = """
#version 330 core
in vec2 in_pos;
out vec2 v_uv;
void main() {
    v_uv = in_pos * 0.5 + 0.5;
    gl_Position = vec4(in_pos, 0.9999, 1.0);
}
"""

BG_FRAG = """
#version 330 core
in vec2 v_uv;
out vec4 frag_color;
void main() {
    vec2 d = v_uv - vec2(0.5, 0.48);
    float dist = length(d * vec2(1.0, 1.35));
    vec3 center_col = vec3(0.055, 0.048, 0.082);
    vec3 edge_col = vec3(0.014, 0.014, 0.022);
    vec3 col = mix(center_col, edge_col, smoothstep(0.0, 0.95, dist));
    frag_color = vec4(col, 1.0);
}
"""

PARTICLE_VERT = """
#version 330 core
in vec3 in_pos_c;
in vec3 in_norm_c;
in vec3 in_pos_o;
in vec3 in_norm_o;
in vec3 in_color;
in float in_size;
in float in_build;
in float in_delay;
in float in_kind;

uniform mat4 u_proj;
uniform mat4 u_view;
uniform mat4 u_model;
uniform float u_time;
uniform float u_build_progress;
uniform float u_bloom;
uniform float u_point_scale;

out vec3 v_color;
out vec3 v_world_norm;
out vec3 v_world_pos;
out float v_kind;
out float v_alpha;

float smootherstep(float e0, float e1, float x) {
    float t = clamp((x - e0) / (e1 - e0), 0.0, 1.0);
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

void main() {
    // Phase 1: Bottom-to-top particle assembly
    float assemble = smootherstep(in_build - 0.14, in_build + 0.01, u_build_progress);
    if (assemble <= 0.002) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        gl_PointSize = 0.0;
        v_alpha = 0.0;
        return;
    }

    // Phase 2: Smooth closed -> opened petal bloom
    float bloom_t = smootherstep(in_delay, 1.0, u_bloom);
    vec3 local_pos = mix(in_pos_c, in_pos_o, bloom_t);
    vec3 local_norm = normalize(mix(in_norm_c, in_norm_o, bloom_t));

    // Assembly offset: particles rise and spiral gently into place
    float inv_a = 1.0 - assemble;
    if (inv_a > 0.001) {
        float ang = inv_a * 2.2 + in_build * 6.2831;
        float c = cos(ang);
        float s = sin(ang);
        vec2 swirl = vec2(local_pos.x * c - local_pos.z * s, local_pos.x * s + local_pos.z * c);
        local_pos.xz = mix(local_pos.xz, swirl * (1.0 + inv_a * 0.45), inv_a);
        local_pos.y -= inv_a * 0.55;
    }

    // Ambient floating sparkles & drifting micro-petals
    float twinkle = 1.0;
    if (in_kind > 1.5) {
        float phase = in_build * 31.4159 + in_pos_c.x * 5.0;
        local_pos.y += sin(u_time * 0.85 + phase) * 0.16 + mod(u_time * 0.06, 0.4);
        float orbit = u_time * 0.22;
        float co = cos(orbit);
        float so = sin(orbit);
        local_pos.xz = vec2(local_pos.x * co - local_pos.z * so, local_pos.x * so + local_pos.z * co);
        twinkle = 0.55 + 0.45 * sin(u_time * 3.2 + phase * 2.0);
    }

    vec4 world_pos = u_model * vec4(local_pos, 1.0);
    vec4 view_pos = u_view * world_pos;
    gl_Position = u_proj * view_pos;

    v_world_pos = world_pos.xyz;
    v_world_norm = normalize(mat3(u_model) * local_norm);
    v_color = in_color;
    v_kind = in_kind;
    v_alpha = assemble * twinkle;

    float depth = max(-view_pos.z, 0.5);
    gl_PointSize = max(1.5, (in_size * u_point_scale * assemble * (in_kind > 1.5 ? (0.75 + 0.45 * twinkle) : 1.0)) / depth);
}
"""

PARTICLE_FRAG = """
#version 330 core
in vec3 v_color;
in vec3 v_world_norm;
in vec3 v_world_pos;
in float v_kind;
in float v_alpha;

uniform vec3 u_cam_pos;
uniform vec3 u_key_dir;
uniform vec3 u_key_color;
uniform vec3 u_fill_dir;
uniform vec3 u_fill_color;
uniform vec3 u_ambient_color;
uniform float u_spec_strength;
uniform float u_shininess;

out vec4 frag_color;

void main() {
    if (v_alpha <= 0.01) discard;

    // Crisp square voxel / diamond-art bead coordinates in [-1, 1]
    vec2 uv = gl_PointCoord * 2.0 - 1.0;

    // Ambient sparkles
    if (v_kind > 1.5) {
        float manhattan = abs(uv.x) + abs(uv.y);
        if (manhattan > 1.15) discard;
        float core = smoothstep(0.9, 0.1, manhattan);
        frag_color = vec4(v_color * (0.65 + 0.75 * core) * v_alpha, 1.0);
        return;
    }

    // Subtle faceted diamond-art bevel on each crisp square particle
    vec3 facet_tilt = vec3(uv.x * 0.18, -uv.y * 0.18, 0.0);
    vec3 N = normalize(v_world_norm + facet_tilt);
    vec3 V = normalize(u_cam_pos - v_world_pos);

    float ndl_raw = dot(N, u_key_dir);
    float ndl = max(ndl_raw, 0.0);
    // Soft translucent wrap lighting so inner petal cups glow warmly
    float wrap_k = max((abs(ndl_raw) * 0.45 + ndl_raw * 0.55 + 0.30) / 1.30, 0.0);
    float ndf = max(dot(N, u_fill_dir), 0.0);

    vec3 H = normalize(u_key_dir + V);
    float spec = pow(max(dot(N, H), 0.0), u_shininess);

    // Subtle crisp border on the voxel square for bead definition
    float edge = max(abs(uv.x), abs(uv.y));
    float bevel_shade = 1.0 - smoothstep(0.72, 1.0, edge) * 0.20;

    vec3 lit = v_color * (u_ambient_color + wrap_k * u_key_color * 0.88 + ndf * u_fill_color * 0.48);
    lit += u_key_color * (spec * u_spec_strength * (0.35 + 0.65 * ndl));
    lit *= bevel_shade;

    // Dew droplets: glassy sheen + bright white specular highlight dot
    if (v_kind > 0.5) {
        float d_dot = length(uv - vec2(-0.28, -0.28));
        float glint = smoothstep(0.42, 0.10, d_dot);
        float rim = smoothstep(0.45, 0.95, length(uv)) * 0.25;
        lit = mix(lit * 1.15, vec3(1.0, 1.0, 1.0), clamp(glint * 0.95 + rim, 0.0, 1.0));
    }

    frag_color = vec4(clamp(lit, 0.0, 1.0), 1.0);
}
"""


@dataclass
class AnimationState:
    build_progress: float
    bloom: float
    yaw: float
    time: float


def compute_animation_state(t: float) -> AnimationState:
    """3-phase animation timeline:
    Phase 1 (0..5s):   Bottom-to-top particle assembly
    Phase 2 (5..9s):   Smooth petal bloom (closed -> opened)
    Phase 3 (9..15s+): Slow 360-degree turntable showcase
    """
    # Phase 1: 0 -> 5s
    build_progress = min(1.16, max(0.0, (t / 5.0) * 1.16))

    # Phase 2: 5s -> 9s
    bloom = min(1.0, max(0.0, (t - 5.0) / 4.0))

    # Gentle pre-turn during build/bloom, then exact 360 deg (2*pi) over 6s in Phase 3
    if t < 9.0:
        yaw = -0.35 + 0.35 * (t / 9.0)
    else:
        yaw = ((t - 9.0) / 6.0) * (2.0 * math.pi)

    return AnimationState(build_progress=build_progress, bloom=bloom, yaw=yaw, time=t)


def _perspective(fov_deg: float, aspect: float, near: float, far: float) -> np.ndarray:
    f = 1.0 / math.tan(math.radians(fov_deg) * 0.5)
    mat = np.zeros((4, 4), dtype=np.float32)
    mat[0, 0] = f / aspect
    mat[1, 1] = f
    mat[2, 2] = (far + near) / (near - far)
    mat[2, 3] = (2.0 * far * near) / (near - far)
    mat[3, 2] = -1.0
    return mat


def _look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    f = target - eye
    f = f / (np.linalg.norm(f) + 1e-8)
    s = np.cross(f, up)
    s = s / (np.linalg.norm(s) + 1e-8)
    u = np.cross(s, f)

    mat = np.eye(4, dtype=np.float32)
    mat[0, :3] = s
    mat[1, :3] = u
    mat[2, :3] = -f
    mat[0, 3] = -np.dot(s, eye)
    mat[1, 3] = -np.dot(u, eye)
    mat[2, 3] = np.dot(f, eye)
    return mat


def _rot_y_and_x(yaw: float, pitch: float) -> np.ndarray:
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    ry = np.array(
        [[cy, 0.0, sy, 0.0], [0.0, 1.0, 0.0, 0.0], [-sy, 0.0, cy, 0.0], [0.0, 0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    rx = np.array(
        [[1.0, 0.0, 0.0, 0.0], [0.0, cp, -sp, 0.0], [0.0, sp, cp, 0.0], [0.0, 0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    return rx @ ry


class BouquetRenderer:
    """ModernGL renderer for the diamond-art tulip bouquet."""

    def __init__(self, ctx: moderngl.Context, cloud: ParticleCloud) -> None:
        self.ctx = ctx
        self.cloud = cloud

        self.bg_prog = ctx.program(vertex_shader=BG_VERT, fragment_shader=BG_FRAG)
        self.pt_prog = ctx.program(vertex_shader=PARTICLE_VERT, fragment_shader=PARTICLE_FRAG)

        # Full-screen quad for dark atmospheric background
        quad = np.array([-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0], dtype=np.float32)
        self.bg_vbo = ctx.buffer(quad.tobytes())
        self.bg_vao = ctx.vertex_array(self.bg_prog, [(self.bg_vbo, "2f", "in_pos")])

        # Interleave particle attributes into a single VBO for cache-friendly rendering
        n = cloud.count
        dtype = np.dtype(
            [
                ("pos_c", np.float32, 3),
                ("norm_c", np.float32, 3),
                ("pos_o", np.float32, 3),
                ("norm_o", np.float32, 3),
                ("color", np.float32, 3),
                ("size", np.float32, 1),
                ("build", np.float32, 1),
                ("delay", np.float32, 1),
                ("kind", np.float32, 1),
            ]
        )
        packed = np.empty(n, dtype=dtype)
        packed["pos_c"] = cloud.pos_closed
        packed["norm_c"] = cloud.norm_closed
        packed["pos_o"] = cloud.pos_opened
        packed["norm_o"] = cloud.norm_opened
        packed["color"] = cloud.color
        packed["size"] = cloud.size[:, np.newaxis]
        packed["build"] = cloud.build_order[:, np.newaxis]
        packed["delay"] = cloud.bloom_delay[:, np.newaxis]
        packed["kind"] = cloud.kind[:, np.newaxis]

        self.pt_vbo = ctx.buffer(packed.tobytes())
        self.pt_vao = ctx.vertex_array(
            self.pt_prog,
            [
                (
                    self.pt_vbo,
                    "3f 3f 3f 3f 3f 1f 1f 1f 1f",
                    "in_pos_c",
                    "in_norm_c",
                    "in_pos_o",
                    "in_norm_o",
                    "in_color",
                    "in_size",
                    "in_build",
                    "in_delay",
                    "in_kind",
                )
            ],
        )

        # Upload static lighting uniforms
        for name, val in get_shader_lighting_uniforms().items():
            self.pt_prog[name].value = val

    def render(
        self,
        width: int,
        height: int,
        state: AnimationState,
        cam_pitch: float = 0.08,
        cam_yaw_offset: float = 0.0,
        cam_dist: float = 5.75,
    ) -> None:
        self.ctx.viewport = (0, 0, width, height)
        self.ctx.clear(0.015, 0.015, 0.024, 1.0, depth=1.0)

        # 1. Draw background gradient without depth write
        self.ctx.disable(moderngl.DEPTH_TEST)
        self.bg_vao.render(moderngl.TRIANGLE_STRIP)

        # 2. Draw diamond-voxel particles with Z-buffer & programmable point size
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.enable(moderngl.PROGRAM_POINT_SIZE)

        aspect = max(width, 1) / max(height, 1)
        fov = 40.0 if aspect >= 0.7 else 44.0
        proj = _perspective(fov, aspect, 0.1, 50.0)

        cam_pos = np.array([0.0, 0.20, cam_dist], dtype=np.float32)
        target = np.array([0.0, 0.02, 0.0], dtype=np.float32)
        view = _look_at(cam_pos, target, np.array([0.0, 1.0, 0.0], dtype=np.float32))
        model = _rot_y_and_x(state.yaw + cam_yaw_offset, cam_pitch)

        self.pt_prog["u_proj"].write(proj.T.tobytes())
        self.pt_prog["u_view"].write(view.T.tobytes())
        self.pt_prog["u_model"].write(model.T.tobytes())
        self.pt_prog["u_cam_pos"].value = tuple(float(v) for v in cam_pos)
        self.pt_prog["u_time"].value = state.time
        self.pt_prog["u_build_progress"].value = state.build_progress
        self.pt_prog["u_bloom"].value = state.bloom
        self.pt_prog["u_point_scale"].value = float(height) * 0.0195

        self.pt_vao.render(moderngl.POINTS)


def run_interactive(cloud: ParticleCloud, width: int = 860, height: int = 1040) -> None:
    """Open a 60 FPS interactive Pygame + ModernGL preview window."""
    import pygame

    pygame.init()
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MAJOR_VERSION, 3)
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MINOR_VERSION, 3)
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_PROFILE_MASK, pygame.GL_CONTEXT_PROFILE_CORE)
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_FORWARD_COMPATIBLE_FLAG, 1)

    screen = pygame.display.set_mode((width, height), pygame.DOUBLEBUF | pygame.OPENGL | pygame.RESIZABLE)
    pygame.display.set_caption("3D Diamond-Art Tulip Bouquet  |  Space: Pause  |  R: Replay  |  Drag: Orbit")

    ctx = moderngl.create_context()
    renderer = BouquetRenderer(ctx, cloud)
    clock = pygame.time.Clock()

    anim_t = 0.0
    paused = False
    dragging = False
    cam_yaw_off = 0.0
    cam_pitch = 0.08
    cam_dist = 5.75
    last_time = time.perf_counter()

    running = True
    while running:
        now = time.perf_counter()
        dt = min(now - last_time, 0.05)
        last_time = now

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_r:
                    anim_t = 0.0
                    paused = False
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                dragging = True
            elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                dragging = False
            elif event.type == pygame.MOUSEMOTION and dragging:
                dx, dy = event.rel
                cam_yaw_off += dx * 0.008
                cam_pitch = float(np.clip(cam_pitch + dy * 0.008, -0.65, 0.75))
            elif event.type == pygame.MOUSEWHEEL:
                cam_dist = float(np.clip(cam_dist - event.y * 0.25, 2.8, 9.0))

        if not paused:
            anim_t += dt

        fb_w, fb_h = ctx.screen.size if hasattr(ctx.screen, "size") else pygame.display.get_window_size()
        if fb_w <= 0 or fb_h <= 0:
            fb_w, fb_h = pygame.display.get_window_size()

        state = compute_animation_state(anim_t)
        renderer.render(fb_w, fb_h, state, cam_pitch=cam_pitch, cam_yaw_offset=cam_yaw_off, cam_dist=cam_dist)
        pygame.display.flip()
        clock.tick(60)

    pygame.quit()


def export_mp4(
    cloud: ParticleCloud,
    output_path: str = "tulip_bouquet.mp4",
    width: int = 1080,
    height: int = 1920,
    duration: float = 15.0,
    fps: int = 60,
) -> None:
    """Render an offscreen vertical 1080x1920 MP4 video using ModernGL + imageio/ffmpeg."""
    import imageio.v2 as imageio

    ctx = moderngl.create_standalone_context()
    renderer = BouquetRenderer(ctx, cloud)

    color_tex = ctx.texture((width, height), 3)
    depth_rb = ctx.depth_renderbuffer((width, height))
    fbo = ctx.framebuffer(color_attachments=[color_tex], depth_attachment=depth_rb)
    fbo.use()

    total_frames = int(round(duration * fps))
    print(f"Exporting {total_frames} frames ({width}x{height} @ {fps}fps) to {output_path}...")

    with imageio.get_writer(
        output_path,
        fps=fps,
        codec="libx264",
        quality=8,
        pixelformat="yuv420p",
        macro_block_size=8,
    ) as writer:
        for frame_idx in range(total_frames):
            t = (frame_idx / max(total_frames - 1, 1)) * duration
            state = compute_animation_state(t)
            renderer.render(width, height, state, cam_pitch=0.08, cam_yaw_offset=0.0, cam_dist=5.75)

            raw = fbo.read(components=3, alignment=1)
            img = np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 3))
            # Flip vertically because OpenGL origin is bottom-left
            writer.append_data(img[::-1])

            if (frame_idx + 1) % fps == 0 or frame_idx + 1 == total_frames:
                print(f"  Rendered {frame_idx + 1}/{total_frames} frames")

    fbo.release()
    color_tex.release()
    depth_rb.release()
    ctx.release()
    print(f"Saved {output_path}")
