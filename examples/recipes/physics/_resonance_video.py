"""Map actual modal displacement and pressure traces to synchronized video."""

import numpy as np
from PIL import Image, ImageDraw

from eden.engine.solvers.vibration import SAMPLE_RATE

if __package__:
    from examples.recipes.physics._vibration_video import AMBER, FPS, INK, MINT, MUTED, PAPER, encode, font
else:
    from _vibration_video import AMBER, FPS, INK, MINT, MUTED, PAPER, encode, font


def frames(case, dry, modes, response, points, force):
    drum = case == "drum"
    width, height = (0.33, 0.33) if drum else (0.34, 0.54)
    scale = 620 / height
    x, y = np.meshgrid(np.linspace(-width / 2, width / 2, 101), np.linspace(height / 2, -height / 2, 121))
    inside = np.hypot(x, y) < 0.1648 if drum else np.ones_like(x, dtype=bool)
    shapes = modes.at(np.column_stack([x[inside], y[inside]]))
    step = SAMPLE_RATE // FPS
    q = response.coordinates
    windows = [slice(i, i + step) for i in range(0, len(q), step)]
    # One simultaneous snapshot per frame, chosen at maximum mass-weighted displacement.
    norm = np.einsum("ij,ij->i", q, q)
    indices = [s.start + np.argmax(norm[s]) for s in windows]
    field = q[indices] @ shapes.T
    reference = max(abs(field).max(), 1e-15)
    # Group degenerate pairs so bars are independent of the eigenbasis orientation.
    freq, groups = np.unique(modes.frequency.round(1), return_inverse=True)
    levels = np.array([np.bincount(groups, np.mean(q[s] ** 2, axis=0) * modes.frequency**2) for s in windows])
    levels = (levels / max(levels.max(), 1e-30)) ** 0.25
    sound = np.max(abs(response.stereo), axis=1)
    bins = np.linspace(0, len(sound), 1701, dtype=int)
    envelope = np.maximum.reduceat(sound, bins[:-1]) / max(sound.max(), 1e-12)
    background = Image.new("RGB", (1920, 1080), INK)
    d = ImageDraw.Draw(background)

    def label(x, y, text, size=26, color=PAPER, anchor="lm"):
        d.text((x, y), text, font=font(size), fill=color, anchor=anchor)

    label(
        108,
        67,
        "EDEN    /    ACOUSTICS                                      FINITE ELEMENTS     +     MODAL RESPONSE",
        24,
        MINT,
    )
    label(105, 144, "Two strikes on a drumhead" if drum else "The harp soundboard", 66)
    label(
        1810,
        142,
        "Open back" if dry else ("14 L cavity   /   20 cm2 port" if drum else "24 L cavity   /   36 cm2 port"),
        34,
        AMBER,
        "rm",
    )
    d.line((110, 205, 1810, 205), fill="#3F5565", width=2)
    label(970, 355, "MODAL MOTION    /    RELATIVE LEVEL", 24, MUTED)
    for i, hz in enumerate(freq[:8]):
        top = 408 + 47 * i
        label(970, top, f"{hz:.1f} Hz", 26)
        d.rounded_rectangle((1130, top - 9, 1810, top + 9), 9, fill="#253645")
    label(970, 824, "Stereo pressure" if dry else "Cavity pressure", 29)
    for x0, val in enumerate(envelope):
        h = 1 + 60 * val**0.55
        d.line((110 + x0, 968 - h, 110 + x0, 968 + h), fill="#456278")
    played = background.crop((110, 900, 1810, 1036)).convert("L").point(lambda v: 255 if v > 55 else 0)
    size = (round(width * scale), 620)
    left = 490 - size[0] // 2
    box = (left, 240, left + size[0], 860)
    mask = Image.new("L", size, 255)
    if drum:
        mask = Image.new("L", size)
        ImageDraw.Draw(mask).ellipse((0, 0, size[0] - 1, 619), fill=255)
    pixels = np.zeros((*inside.shape, 3), dtype=np.uint8)
    for i, s in enumerate(windows):
        image = background.copy()
        d = ImageDraw.Draw(image)
        v = field[i] / reference
        tint = np.where(v[:, None] > 0, [255, 183, 81], [70, 226, 206])
        pixels[inside] = [32, 54, 74] + (tint - [32, 54, 74]) * abs(v[:, None]) ** 0.35
        image.paste(Image.fromarray(pixels).resize(size, Image.Resampling.BICUBIC), box, mask)
        outline = d.ellipse if drum else d.rectangle
        outline(box, outline="#B9C9CB", width=5)
        if drum:
            for angle in np.arange(12) * np.pi / 6:
                a, b = 490 + 322 * np.cos(angle), 550 + 322 * np.sin(angle)
                d.ellipse((a - 6, b - 6, a + 6, b + 6), fill=MUTED)
        for j, (px, py) in enumerate(points):
            a, b = 490 + px * scale, 550 - py * scale
            strength = abs(force[max(0, s.start - step * 3) : s.stop, j]).max()
            r = 7 + 15 * min(1, strength / 2)
            d.ellipse((a - r, b - r, a + r, b + r), outline=PAPER, width=3, fill=INK)
        t = s.start / SAMPLE_RATE
        title = ("01    Center strike" if t < 2.2 else "02    Off-center strike") if drum else "Eight bridge forces"
        label(970, 272, title, 46)
        label(1810, 272, f"{t:04.2f} s", 31, MINT, "rm")
        for j, val in enumerate(levels[i, :8]):
            top = 408 + 47 * j
            if val > 0.002:
                d.rounded_rectangle((1130, top - 9, 1130 + 680 * val, top + 9), 9, fill=MINT)
        pressure = response.stereo if dry else response.internal
        label(1810, 824, f"{np.sqrt(np.mean(pressure[s] ** 2)):.3f} Pa RMS", 30, AMBER, "rm")
        col = int(1700 * s.stop / len(q)) if s.stop < len(q) else 1700
        if col:
            image.paste(MINT, (110, 900, 110 + col, 1036), played.crop((0, 0, col, 136)))
        d.line((110 + col, 894, 110 + col, 1042), fill=AMBER, width=3)
        yield image


def render(path, case, dry, modes, response, points, force):
    encode(path, frames(case, dry, modes, response, points, force))
