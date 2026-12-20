"""Draw recorded string shapes, link motion and the stereo pickup in real time."""

import math
import subprocess
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from eden.engine.solvers.vibration import SAMPLE_RATE

FPS = 50
INK = "#101924"
PAPER = "#F5EFDF"
MUTED = "#A0B1BC"
MINT = "#81E5C2"
AMBER = "#FFC56D"
TITLES = {
    "release": ("01", "A string released", "A3    /    220 Hz     /     4 mm initial vertical displacement"),
    "pick": ("02", "Across the string", "A3    /    220 Hz     /     Two passes with a rigid pick"),
    "harp": ("03", "Eight-string harp", "G3 to C5     /     Sliding carriage and hinged finger"),
}


@lru_cache
def font(size):
    return ImageFont.load_default(size=size)


def frames(case, data, sound):
    number, title, subtitle = TITLES[case]
    shapes = data["displacement"]
    force = data["force"]
    length = data["length"]
    notes = ("G3", "A3", "C4", "D4", "E4", "G4", "A4", "C5") if case == "harp" else ("A3",)
    duration = len(sound) / SAMPLE_RATE
    waveform = sound.mean(1)
    waveform /= max(1e-8, abs(waveform).max())
    bins = np.linspace(0, len(waveform), 1701, dtype=int)
    envelope = np.array([abs(waveform[a : max(a + 1, b)]).max() for a, b in zip(bins, bins[1:])])
    background = Image.new("RGB", (1920, 1080), INK)
    d = ImageDraw.Draw(background)

    def label(x, y, value, size=24, color=PAPER, anchor="lm"):
        d.text((x, y), value, font=font(size), fill=color, anchor=anchor)

    def disc(x, y, r, c):
        d.ellipse((x - r, y - r, x + r, y + r), fill=c)

    def stroke(points, c, width=2):
        d.line([tuple(x) for x in points], fill=c, width=width, joint="curve")

    label(92, 66, f"EDEN     /     VIBRATION + ACOUSTICS      {number}", 25, MINT)
    label(90, 148, title, 66)
    label(94, 213, subtitle, 29, MUTED)
    label(1828, 68, "48 kHz     /     STEREO", 25, MUTED, "rm")
    d.rounded_rectangle((86, 269, 1834, 833), radius=28, fill="#192937")
    label(135, 313, "STRING MOTION", 22, MUTED)
    label(1780, 313, "BRIDGE FORCE    /    RMS", 22, MUTED, "rm")
    label(95, 886, "PICKUP SIGNAL", 23, MINT)
    label(1818, 886, "REAL TIME", 23, MUTED, "rm")
    label(110, 1040, "0 s", 20, MUTED)
    label(1810, 1040, f"{duration:.2f} s", 20, MUTED, "rm")
    for col, val in enumerate(envelope):
        h = 1 + 54 * val**0.65
        d.line((110 + col, 966 - h, 110 + col, 966 + h), fill="#445668")
    many = case == "harp"
    x0 = 225
    scale = 1140 / max(length)
    base_y = 759 if many else 575
    sy = 1240 if many else 3500
    ys = base_y - data["origin"][:, 1] * sy
    ends = x0 + length * scale
    # The tapered rail follows the actual speaking length of each string.
    if many:
        for width, color in ((35, "#885137"), (23, "#BD814D"), (4, "#E8B068")):
            stroke([(x0, ys[0] + 18), (x0, ys[-1] - 18)], color, width)
            stroke(list(zip(ends, ys)), color, width)
    else:
        for x in (x0, ends[0]):
            d.rounded_rectangle((x - 23, base_y - 72, x + 23, base_y + 72), 10, fill="#A86B42")
        for y in (base_y - 45, base_y + 45):
            stroke([(x0 + 25, y), (ends[0] - 25, y)], "#304554")
    for j, (end, y) in enumerate(zip(ends, ys)):
        label(139, y, notes[j], 25)
        label(1488, y, f"{data['pitch'][j]:.0f} Hz", 23, MUTED, "rm")
        for x in (x0, end):
            disc(x, y, 12, "#573C2E")
            disc(x, y, 8, "#E5BE83")
            disc(x - 2, y - 2, 3, "#FFF3CE")
    gain = 5 if many else 10
    label(750, 313, f"Vertical displacement {gain}x    /    sampled at {FPS} fps", 21, MUTED, "mm")
    for frame in range(math.ceil(duration * FPS)):
        image = background.copy()
        d = ImageDraw.Draw(image)
        t = frame / FPS
        k = round(t / duration * (len(shapes) - 1))
        end_sample = round(t * SAMPLE_RATE)
        recent = force[max(0, end_sample - 1440) : max(1, end_sample)]
        rms = np.sqrt(np.mean(np.sum(recent**2, axis=2), axis=0))
        label(1825, 157, f"{t:05.2f} s", 48, AMBER, "rm")
        for j, (end, y) in enumerate(zip(ends, ys)):
            x = np.linspace(x0, end, shapes.shape[-1])
            for lag in reversed(range(min(8, k) + 1)):
                dy, dz = shapes[k - lag, j]
                curve = np.stack([x, y - sy * (dy + gain * dz)], axis=1)
                stroke(curve, "#35505B" if lag else MINT if rms[j] > 0.035 else PAPER, 1 if lag else 3)
            d.rounded_rectangle((1515, y - 5, 1650, y + 5), 5, fill="#394C5C")
            d.rounded_rectangle((1515, y - 5, 1515 + 135 * min(1, rms[j] / 1.5), y + 5), 5, fill=AMBER)
            label(1782, y, f"{rms[j]:.3f} N", 22, PAPER, "rm")
        if len(data["tip"]):

            def project(point):
                px, py, pz = point
                return x0 + px * scale + 0.92 * pz * scale, base_y - sy * py

            tip = project(data["tip"][k])
            if many:
                a, b = project(data["pivot"][k])
                stroke([(a, b), tip], "#0E1921", 26)
                stroke([(a, b), tip], "#B1BFC7", 15)
                disc(a, b, 18, "#758A9A")
                disc(a, b, 10, "#DCE8E9")
            disc(*tip, 17, "#A36736")
            disc(*tip, 14, AMBER)
            disc(tip[0] - 4, tip[1] - 5, 5, "#FFF1BF")
        col = round(t / duration * 1700)
        for offset, val in enumerate(envelope[:col]):
            h = 1 + 54 * val**0.65
            d.line((110 + offset, 966 - h, 110 + offset, 966 + h), fill=MINT)
        d.line((110 + col, 907, 110 + col, 1024), fill=AMBER, width=3)
        yield image


def render(path, case, data, sound):
    encode(path, frames(case, data, sound))


def encode(path, images):
    command = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1920x1080",
        "-r",
        str(FPS),
        "-i",
        "pipe:0",
        "-i",
        str(path.with_suffix(".wav")),
        "-c:v",
        "libx264",
        "-threads",
        "4",
        "-preset",
        "fast",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "256k",
        "-movflags",
        "+faststart",
        str(path.with_suffix(".mp4")),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        with proc.stdin as stream:
            for frame in images:
                stream.write(frame.tobytes())
        if proc.wait():
            raise subprocess.CalledProcessError(proc.returncode, command)
