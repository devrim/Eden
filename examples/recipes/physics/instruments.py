"""Play a double-headed drum, acoustic guitar or harp and export the vibrating 3D geometry.

---
tier: recipe
capabilities: [solver.vibration]
hardware: cpu
optional_deps: []
run: uv run python examples/recipes/physics/instruments.py
---
"""

import argparse
import shutil
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

import eden as en
from eden.engine.solvers.vibration import SAMPLE_RATE, String, VibrationSolver
from eden.extensions.acoustics import render_body, strike, write_wav

if TYPE_CHECKING or __package__:
    from examples.recipes.physics import _instrument_assets as assets
else:
    import _instrument_assets as assets


def percussion(smoke):
    scene, modes = assets.drum()
    points = np.array([[0.0, 0.0], [0.095, 0.0]])
    n = SAMPLE_RATE // 2 if smoke else SAMPLE_RATE * 2
    force = np.zeros((2 * n, 2))
    height = np.empty(2 * n)
    for i, point in enumerate(points):
        hit = strike(modes, point, n, height=0.24, speed=1.0)
        force[i * n : (i + 1) * n, i] = hit.force
        height[i * n : (i + 1) * n] = hit.height
    return scene, modes, dict(points=points, force=force, height=height)


def plucks(pitch, length, smoke):
    """Release independent pinned strings together, then stagger the responses in time."""
    strings = [String(f, length=size, loss=2.2) for f, size in zip(pitch, length)]
    solver = VibrationSolver(strings, device="cpu", oversample=2, stiffness=0, damping=0)
    for i in range(len(strings)):
        solver.pluck(i, fraction=0.24, displacement=(0.0004, 0.0014))
    blocks = 10 if smoke else 100
    offsets = np.arange(len(strings)) * (1 if smoke else 20) + 5
    count = blocks + offsets[-1]
    force = np.zeros((count * 960, len(strings)))
    shape = np.zeros((count, len(strings), 2, 65))
    for k in range(blocks):
        u = solver.state[0, :, :2].numpy().copy()
        f = solver.advance(960)[0, :, :, 1].numpy()
        for j, start in enumerate(offsets + k):
            force[start * 960 : (start + 1) * 960, j] = f[:, j]
            shape[start, j] = u[j]
    return force, shape


def strings(case, path, smoke):
    if case == "guitar":
        pitch = np.array([82.41, 110.0, 146.83, 196.0, 246.94, 329.63])
        scene, modes, points, length, z = assets.guitar()
    else:
        pitch = np.array([196.0, 220.0, 261.63, 293.66, 329.63, 392.0, 440.0, 523.25])
        scene, modes, points, length, z = assets.harp(0.76 * (196 / pitch) ** 0.75)
    assets.strings(scene, points, length, z)
    if path:
        with np.load(path) as trace:
            if not np.allclose(trace["length"], length):
                raise ValueError("Use the eight-string harp trace from vibration.py.")
            force = trace["force"][:, :, 1]
            shape = trace["displacement"][:-1:10]
    else:
        force, shape = plucks(pitch, length, smoke)
    return scene, modes, dict(points=points, force=force, shape=shape)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--case", choices=("drum", "harp", "guitar"), default="drum", help="Instrument to simulate")
    parser.add_argument("--input", type=Path, help="Optional eight-string vibration.py recording for the harp")
    parser.add_argument(
        "-o", "--output-dir", type=Path, default=Path("renders/instruments"), help="Asset and recording directory"
    )
    parser.add_argument("-r", "--record", action="store_true", help="Save GLB, WAV and motion traces")
    parser.add_argument("--video", action="store_true", help="Record and render an MP4 with FFmpeg")
    args = parser.parse_args()
    if args.input and args.case != "harp":
        parser.error("--input requires --case harp")
    if args.video and not shutil.which("ffmpeg"):
        parser.error("Install FFmpeg for --video.")
    scene, modes, data = (
        percussion(en.is_smoke()) if args.case == "drum" else strings(args.case, args.input, en.is_smoke())
    )
    result = render_body(modes, data["points"], data["force"])
    print(args.case, modes.frequency[:5], abs(result.stereo).max())
    if args.record or args.video:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        path = args.output_dir / args.case
        write_wav(path.with_suffix(".wav"), result.stereo)
        # Maximum mass-weighted displacement within each video interval.
        norm = np.einsum("ij,ij->i", result.coordinates, result.coordinates)
        idx = np.array([i + np.argmax(norm[i : i + 960]) for i in range(0, len(norm), 960)])
        recording = dict(
            **data,
            stereo=result.stereo,
            internal=result.internal,
            frequency=modes.frequency,
            indices=idx,
            q=result.coordinates[idx],
        )
        np.savez_compressed(path.with_suffix(".npz"), **recording)
        assets.export(scene, modes, recording, path.with_suffix(".glb"))
        if args.video:
            if TYPE_CHECKING or __package__:
                from examples.recipes.physics._instrument_video import render
            else:
                from _instrument_video import render
            render(path, modes)


if __name__ == "__main__":
    main()
