"""Hear a released string, a free rigid pick and an articulated eight-string harp.

---
tier: recipe
capabilities: [solver.vibration, solver.rigid]
hardware: gpu
optional_deps: []
run: uv run python examples/recipes/physics/vibration.py
---

Use --record on a compute node, then --replay with the same case and output directory.
"""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import eden as en
from eden.engine.solvers.vibration import SAMPLE_RATE, LinkTip, String, VibrationSolver
from eden.extensions.acoustics import render_bridge, write_wav

BLOCK = 96
DT = BLOCK / SAMPLE_RATE
DURATIONS = {"release": 2.5, "pick": 3.0, "harp": 7.0}
RADIUS = 0.009
X = 0.14
Z = 0.0055
ARM = 0.058
HARP = {"G3": 196.0, "A3": 220.0, "C4": 261.63, "D4": 293.66, "E4": 329.63, "G4": 392.0, "A4": 440.0, "C5": 523.25}
SPACING = 0.042
BEAT = 0.5


def instrument(case):
    if case != "harp":
        return [String(220)]
    return [String(f, (0, i * SPACING, 0), length=0.76 * (196 / f) ** 0.75) for i, f in enumerate(HARP.values())]


def mechanism(case):
    """A free sphere or a sliding carriage with a rotating finger. Both are native rigid entities."""
    if case == "pick":
        body = (
            f'<body name="pick" pos="{X} -0.04 {Z}"><freejoint/><geom type="sphere" size="{RADIUS}" mass=".02"/></body>'
        )
    else:
        body = f"""<body name="carriage" pos="{X} 0 {Z + ARM}">
          <joint type="slide" axis="0 1 0"/>
          <geom type="box" size=".016 .016 .01" mass=".1"/>
          <body name="pick">
            <joint type="hinge" axis="1 0 0"/>
            <geom type="capsule" fromto="0 0 0 0 0 {-ARM}" size=".004" mass=".01"/>
            <geom type="sphere" pos="0 0 {-ARM}" size="{RADIUS}" mass=".01"/>
          </body>
        </body>"""
    return f"<mujoco><worldbody>{body}</worldbody></mujoco>"


def motion(case, t, notes=None):
    if case == "pick":
        return [[X, float(np.interp(t, [0, 0.25, 0.5, 1.35, 1.56], [-0.04, -0.04, 0.04, 0.04, -0.04])), Z, 1, 0, 0, 0]]
    if notes:
        # Route the raised fingertip to one string, lower, pluck and lift.
        # The notes control joint targets only. Excitation comes entirely from contact.
        beat = min(int(t / BEAT), len(notes) - 1)
        phase = t - BEAT * beat
        target = tuple(HARP).index(notes[beat]) * SPACING
        previous = tuple(HARP).index(notes[beat - 1]) * SPACING + 0.016 if beat else -0.04
        y = np.interp(phase, [0, 0.18, 0.26, 0.41], [previous, target - 0.016, target - 0.016, target + 0.016])
        angle = np.interp(phase, [0, 0.18, 0.26, 0.41, 0.5], [0.8, 0.8, 0, 0, 0.8])
        return [[y - ARM * np.sin(angle), angle]]
    # Sweep the scale, lift over the middle strings, then play two shorter runs.
    y = np.interp(
        t,
        [0, 0.15, 2.25, 2.55, 3.0, 3.3, 4.25, 4.6, 5.3, 5.55, 6.15],
        [-0.04, -0.04, 0.334, 0.334, 0.15, 0.15, -0.04, -0.04, 0.15, 0.15, 0.334],
    )
    angle = np.interp(t, [0, 2.25, 2.55, 3.0, 3.3, 4.25, 4.6, 5.3, 5.55], [0, 0, 0.8, 0.8, 0, 0, 0.8, 0.8, 0])
    return [[y - ARM * np.sin(angle), angle]]


def simulate(case, steps, device, notes=None):
    import genesis as gs
    import torch

    strings = instrument(case)
    solver = VibrationSolver(strings, device=device)
    scene = None
    if case == "release":
        solver.pluck(0, displacement=(0.001, 0.004))
    else:
        scene = gs.Scene(sim_options=gs.options.SimOptions(dt=DT, gravity=(0.0, 0.0, 0.0)), show_viewer=False)
        scene.options.profiling.show_FPS = False
    try:
        if scene is not None:
            with TemporaryDirectory() as folder:
                path = Path(folder) / "pick.xml"
                path.write_text(mechanism(case))
                driver = scene.add_entity(gs.morphs.MJCF(file=str(path), default_armature=0.0, align=False))
                scene.build(n_envs=1)
            tip = LinkTip(driver.get_link("pick"), RADIUS, (0.0, 0.0, -ARM if case == "harp" else 0.0))
        forces = []
        shapes = []
        centers = []
        pivots = []
        for i in range(steps + 1):
            if scene is not None:
                q = torch.tensor(motion(case, i * DT, notes), device=gs.device, dtype=gs.tc_float)
                driver.set_qpos(q, zero_velocity=True)
                if i:
                    scene.step()
                current = tip.center()
                centers.append(current[0])
                pivots.append(tip.link.get_pos(relative=False)[0])
            if i:
                block = (
                    solver.advance(BLOCK)
                    if scene is None
                    else solver.advance(BLOCK, start=centers[-2][None], end=current, radius=tip.radius)
                )
                forces.append(block[0])
            shapes.append(solver.state[0, :, :2].clone())

        def stack(xs):
            return torch.stack(xs).cpu().numpy() if xs else np.empty((0, 3))

        return dict(
            force=stack(forces).reshape(-1, len(strings), 2),
            displacement=stack(shapes),
            tip=stack(centers),
            pivot=stack(pivots),
            pitch=np.array([s.pitch for s in strings]),
            origin=np.array([s.origin for s in strings]),
            length=np.array([s.length for s in strings]),
        )
    finally:
        if scene is not None:
            scene.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=(*DURATIONS, "all"), default="release", help="Instrument to simulate")
    parser.add_argument(
        "--notes",
        choices=tuple(HARP),
        nargs="+",
        help="Pluck a sequence with the harp finger, one note every half-second",
    )
    parser.add_argument("-s", "--steps", type=int, help="Limit the number of 2 ms physics steps")
    parser.add_argument("-c", "--cpu", action="store_true", help="Use the slow CPU reference")
    parser.add_argument("-o", "--output-dir", type=Path, default=Path("renders/vibration"), help="Recording directory")
    parser.add_argument("-r", "--record", action="store_true", help="Save NPZ and stereo WAV")
    parser.add_argument("--video", action="store_true", help="Record and render an MP4 with sound")
    parser.add_argument("--replay", action="store_true", help="Render existing recordings")
    args = parser.parse_args()
    if args.notes and (args.case != "harp" or args.replay):
        parser.error("--notes requires --case harp and a new simulation.")
    if (args.steps is not None and args.steps < 1) or (args.replay and (args.record or args.video or args.steps)):
        parser.error("Use positive steps and replay separately from simulation.")
    if (args.video or args.replay) and not shutil.which("ffmpeg"):
        parser.error("Install FFmpeg with libx264 and AAC, or use --record.")
    if not args.replay:
        import genesis as gs

        en.init(backend=gs.cpu if args.cpu else gs.gpu)
    for case in DURATIONS if args.case == "all" else [args.case]:
        path = args.output_dir / f"vibration_{case}.npz"
        if args.replay:
            with np.load(path) as f:
                data = dict(f)
        else:
            duration = len(args.notes) * BEAT + 1 if args.notes else DURATIONS[case]
            steps = round(duration / DT)
            data = simulate(case, 3 if en.is_smoke() else min(args.steps or steps, steps), gs.device, args.notes)
        sound = render_bridge(data["force"])
        print(
            json.dumps(
                dict(
                    case=case,
                    seconds=len(sound) / SAMPLE_RATE,
                    peak_N=np.max(np.abs(data["force"]), axis=(0, 2)).tolist(),
                )
            )
        )
        if args.record or args.video or args.replay:
            path.parent.mkdir(parents=True, exist_ok=True)
            if not args.replay:
                np.savez_compressed(path, **data)
            write_wav(path.with_suffix(".wav"), sound)
        if args.video or args.replay:
            if __package__:
                from examples.recipes.physics._vibration_video import render
            else:
                from _vibration_video import render
            render(path, case, data, sound)


if __name__ == "__main__":
    main()
