"""Hear center and off-center drum strikes or drive a spruce plate from a recorded harp.

---
tier: recipe
capabilities: [solver.vibration]
hardware: cpu
optional_deps: []
run: uv run python examples/recipes/physics/resonance.py
---
"""

import argparse
import shutil
from pathlib import Path

import numpy as np

import eden as en
from eden.engine.solvers.vibration import SAMPLE_RATE
from eden.extensions.acoustics import Cavity, drumhead, render_body, solve_modes, soundboard, write_wav


def drum():
    points = np.array([[0.0, 0.0], [0.65 * 0.165, 0.0]])
    force = np.zeros((4 * SAMPLE_RATE, 2))
    pulse = -3 * np.sin(np.linspace(0, np.pi, 73))
    for i, t in enumerate((0.2, 2.2)):
        start = round(t * SAMPLE_RATE)
        force[start : start + len(pulse), i] = pulse
    return drumhead(), Cavity(0.014, 0.002, 0.04), points, force


def harp(path):
    with np.load(path) as data:
        y = data["origin"][:, 1]
        points = np.column_stack([np.zeros_like(y), y - y.mean()])
        force = data["force"][:, :, 1]
    return soundboard(), Cavity(), points, force


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--case", choices=("drum", "harp"), default="drum", help="Surface and load source")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("renders/vibration/vibration_harp.npz"),
        help="48 kHz harp trace from vibration.py",
    )
    parser.add_argument("--dry", action="store_true", help="Remove the cavity for comparison")
    parser.add_argument("-o", "--output-dir", type=Path, default=Path("renders/resonance"), help="Recording directory")
    parser.add_argument("-r", "--record", action="store_true", help="Save stereo WAV and raw pressure traces")
    parser.add_argument("--video", action="store_true", help="Record and render a synchronized MP4")
    args = parser.parse_args()
    if args.video and not shutil.which("ffmpeg"):
        parser.error("Install ffmpeg to encode video.")
    if args.case == "harp" and not args.input.exists():
        parser.error("First run vibration.py --case harp -r or supply --input.")
    surface, cavity, points, force = drum() if args.case == "drum" else harp(args.input)
    if en.is_smoke():
        force = force[: SAMPLE_RATE // 4]
    modes = solve_modes(surface, None if args.dry else cavity)
    response = render_body(modes, points, force, damping=0.006 if args.case == "drum" else 0.012)
    print(f"First five modes (Hz) {modes.frequency[:5].round(2)}, peak pressure (Pa) {abs(response.stereo).max():.4g}")
    if args.record or args.video:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        path = args.output_dir / (args.case + ("_dry" if args.dry else ""))
        np.savez_compressed(
            path.with_suffix(".npz"),
            frequency=modes.frequency,
            points=points,
            force=force,
            stereo=response.stereo,
            internal=response.internal,
        )
        write_wav(path.with_suffix(".wav"), response.stereo)
        if args.video:
            if __package__:
                from examples.recipes.physics._resonance_video import render
            else:
                from _resonance_video import render
            render(path, args.case, args.dry, modes, response, points, force)


if __name__ == "__main__":
    main()
