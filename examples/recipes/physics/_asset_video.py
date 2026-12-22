"""Replay recorded Genesis poses and modal surface motion with a depth-buffered CPU camera."""

from typing import TYPE_CHECKING

import numpy as np
import trimesh as tm
from PIL import Image, ImageDraw

from eden.engine.solvers.vibration import SAMPLE_RATE

if TYPE_CHECKING or __package__:
    from examples.recipes.physics._instrument_video import raster
    from examples.recipes.physics._vibration_video import AMBER, FPS, MINT, MUTED, PAPER, encode, font
else:
    from _instrument_video import raster
    from _vibration_video import AMBER, FPS, MINT, MUTED, PAPER, encode, font


def frames(path, asset, patch, data, radius):
    case = path.name
    q = data["q"]
    stride = SAMPLE_RATE // FPS
    block = len(q) // len(data["poses"])
    norm = np.einsum("ij,ij->i", q, q)
    indices = np.array([i + np.argmax(norm[i : i + stride]) for i in range(0, len(q), stride)])
    displacements = q[indices] @ data["vectors"].T
    peak = max(1.0e-10, abs(displacements).max())
    gain = min(0.013 / peak, 500)
    sound = abs(data["stereo"]).max(1)
    bins = np.linspace(0, len(sound), 1691, dtype=int)
    envelope = np.maximum.reduceat(sound, bins[:-1]) / max(1.0e-10, sound.max())
    sphere = tm.creation.icosphere(subdivisions=3, radius=radius)
    parts = {k: m for k, m in asset.parts.items() if k != "stick"}
    colors = []
    vertices = []
    faces = []
    normals = []
    start = 0
    for name, mesh in parts.items():
        if name == patch.name:
            span = slice(start, start + len(mesh.vertices))
        vertices.append(mesh.vertices)
        normals.append(mesh.vertex_normals)
        faces.append(start + mesh.faces)
        colors.append(mesh.visual.vertex_colors[:, :3])
        start += len(mesh.vertices)
    rest = np.vstack(vertices)
    base = np.vstack(colors).astype(float)
    faces = np.vstack(faces)
    normals = np.vstack(normals)
    y, x = np.ogrid[:1080, :1920]
    glow = np.exp(-(((x - 710) / 750) ** 2 + ((y - 510) / 450) ** 2))
    bg = np.asarray([11, 19, 31] + glow[:, :, None] * [31, 48, 58], dtype=np.uint8)
    bg[:, 1390:] = [18, 30, 43]
    title = {"gong": "Curved gong", "plate": "Steel plate", "drum": "Drumhead", "guitar": "Guitar soundboard"}[case]
    phi = 0.31 if case == "guitar" else 1.12
    right = np.array([np.sin(phi), np.cos(phi), 0.0])
    view = np.array([0.68 * right[1], -0.68 * right[0], np.sqrt(1 - 0.68**2)])
    camera = np.stack((right, np.cross(right, view), view), axis=1)
    # Frame the whole rigid trajectory once so the camera never tracks away recoil.
    low = np.full(2, np.inf)
    high = -low
    for pose in data["poses"][indices // block]:
        xy = (rest @ pose[:, :3].T + pose[:, 3]) @ camera[:, :2]
        low = np.minimum(low, xy.min(0))
        high = np.maximum(high, xy.max(0))
    scale = np.min([1230, 655] / (high - low + 0.026))
    offset = np.r_[[692, 526] - scale * (low + high) / 2, 0.0]

    def shade(color, n):
        light = np.maximum(0.0, n @ [-0.4, -0.53, 0.74])
        spec = np.maximum(0.0, n @ [-0.19, -0.33, 0.925]) ** 32
        return np.clip(color * (0.55 + 0.56 * light[:, None]) + 55 * spec[:, None], 0, 255)

    for i, index in enumerate(indices):
        step = index // block
        pose = data["poses"][step]
        pos = rest.copy()
        color = base.copy()
        u = displacements[i]
        mixed = patch.weld
        active = patch.indices
        pos[span][active] += gain * (u[:, None] * patch.mesh.vertex_normals)[mixed]
        warm = np.where(u[:, None] > 0, [255, 114, 51], [27, 222, 226])
        weight = abs(u[:, None] / peak) ** 0.42
        color[span][active] = base[span][active] * (1 - weight[mixed]) + warm[mixed] * weight[mixed]
        part = parts[patch.name]
        part.vertices = pos[span].copy()
        normals[span] = part.vertex_normals
        world = pos @ pose[:, :3].T + pose[:, 3]
        canvas = bg.copy()
        depth = np.full(canvas.shape[:2], -np.inf)
        raster(
            canvas,
            depth,
            world @ camera * scale + offset,
            faces,
            shade(color, normals @ pose[:, :3].T @ camera),
        )
        ball = (sphere.vertices + data["centers"][step]) @ camera * scale + offset
        # Keep the rebounding sphere inside the viewport as it leaves the shot.
        depth[:165] = np.inf
        depth[:, 1390:] = np.inf
        raster(canvas, depth, ball, sphere.faces, shade(np.array([245, 147, 38]), sphere.vertex_normals @ camera))
        image = Image.fromarray(canvas)
        d = ImageDraw.Draw(image)

        def label(x, y, text, size=26, ink=PAPER):
            d.text((x, y), text, font=font(size), fill=ink, anchor="lm")

        label(96, 60, "EDEN     /     RIGID BODY + VIBRATION", 24, MINT)
        label(94, 126, title, 55)
        label(1440, 69, f"{i / FPS:.2f} s     /     48 kHz", 27, MUTED)
        label(1440, 169, "Native collision" if case == "plate" else "Two-way impact", 37, AMBER)
        label(1440, 238, f"Region     {patch.name}", 28)
        label(1440, 298, f"Surface gain     {gain:.1f}x", 26, MUTED)
        label(1440, 408, "VERTICAL SPEED", 22, MINT)
        bv, sv = data["velocity"][step]
        label(1440, 470, f"Sphere      {sv:+.3f} m/s", 30)
        label(1440, 526, f"Body          {bv:+.3f} m/s", 30)
        label(1440, 631, "IMPACT AND RESPONSE", 22, MINT)
        force = abs(data["force"][: (i + 1) * stride]).max()
        label(1440, 695, f"Peak load    {force:.2f} N", 29)
        label(1440, 753, f"Motion    {abs(u).max() * 1e6:.1f} um", 29)
        label(1440, 811, f"First mode    {data['frequency'][0]:.1f} Hz", 29)
        d.rectangle((0, 894, 1919, 1079), fill="#0d1520")
        col = round(1690 * (i + 1) / len(indices))
        for j, val in enumerate(envelope):
            h = 1 + 61 * val**0.48
            d.line((115 + j, 987 - h, 115 + j, 987 + h), fill=MINT if j < col else "#41596A")
        d.line((115 + col, 917, 115 + col, 1057), fill=AMBER, width=3)
        yield image


def render(path, asset, patch, data, radius):
    encode(path, frames(path, asset, patch, data, radius))
