"""Excite a GLB surface with native Genesis collisions or a two-way sphere contact.

---
tier: recipe
capabilities: [solver.vibration, solver.rigid]
hardware: gpu
optional_deps: []
run: uv run python examples/recipes/physics/vibrating_asset.py
---
"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import numpy as np
import trimesh as tm

import eden as en
from eden.extensions.acoustics import Asset, Region, RigidVibration, drumhead, write_wav

if TYPE_CHECKING or __package__:
    from examples.recipes.physics import _instrument_assets as assets
else:
    import _instrument_assets as assets

DT = 1 / 2000
RADIUS = 0.017
CASES = ("plate", "drum", "guitar", "gong")


def make_asset(case, path):
    if case == "plate":
        scene = tm.Scene()
        grid = np.mgrid[-0.21:0.21:35j, -0.135:0.135:23j].reshape(2, -1).T
        from scipy.spatial import Delaunay

        assets.add(scene, "panel", "#bec6d2", assets.sheet(grid, Delaunay(grid).simplices))
        assets.add(
            scene,
            "frame",
            "#37516b",
            *(assets.box([x, 0, -0.011], [0.014, 0.284, 0.023]) for x in (-0.217, 0.217)),
            *(assets.box([0, y, -0.011], [0.42, 0.014, 0.023]) for y in (-0.142, 0.142)),
        )
    elif case == "gong":
        scene = tm.Scene()
        grid = drumhead(radius=0.205, rings=16)
        radius = np.linalg.norm(grid.vertices, axis=1)
        z = 0.034 * (1 - (radius / 0.205) ** 2) + 0.038 * np.exp(-((radius / 0.054) ** 2))
        bowl = tm.Trimesh(np.column_stack((grid.vertices, z)), grid.faces, process=False)
        assets.add(scene, "dome", "#d99342", bowl)
        assets.add(scene, "rim", "#693722", assets.ring(0.205, 0.0, 0.007), assets.ring(0.205, -0.013, 0.006))
    elif case == "drum":
        scene = assets.drum()[0]
        scene.delete_geometry("stick")
    else:
        scene, _, points, length, z = assets.guitar()
        assets.strings(scene, points, length, z)
    scene.export(str(path))


def load(case, path):
    asset = Asset(path)
    specs = dict(
        plate=Region("panel", rigidity=64.0, density=5.0),
        gong=Region("dome", rigidity=115.0, density=9.0),
        drum=Region("batter", tension=2400.0, density=0.35),
        guitar=Region("board", rigidity=22.0, density=1.5),
    )
    (patch,) = asset.select(specs[case])
    return asset, patch


def simulate(case, patch, steps, *, batch=1):
    import genesis as gs
    import torch

    native = case == "plate"
    scene = gs.Scene(sim_options=gs.options.SimOptions(dt=DT, substeps=1, gravity=(0.0, 0.0, 0.0)), show_viewer=False)
    scene.options.profiling.show_FPS = False
    x, y = (0.057, -0.028) if case != "guitar" else (0.086, -0.135)
    try:
        # A simple inertial proxy carries the authored mesh in its link frame.
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "panel.xml"
            path.write_text("""<mujoco><worldbody><body name="panel"><freejoint/>
            <geom type="box" pos="0 0 -.015" size=".21 .135 .015" mass=".7"/>
            </body></worldbody></mujoco>""")
            body = scene.add_entity(gs.morphs.MJCF(file=str(path), align=False, default_armature=0.0))
            ball = scene.add_entity(
                gs.morphs.Sphere(radius=RADIUS, pos=(x, y, 0.145), contype=int(native), conaffinity=int(native)),
                material=gs.materials.Rigid(rho=850.0),
            )
            scene.build(n_envs=batch)
        velocity = torch.zeros((batch, 6), device=gs.device, dtype=gs.tc_float)
        velocity[0, 2] = -0.62
        ball.set_dofs_velocity(velocity)
        link = body.links[0]
        binding = RigidVibration(patch, link, damping=0.003)
        idle = RigidVibration(patch, link, env=1) if batch > 1 else None
        accel = []
        forces = []
        coords = []
        poses = []
        centers = []
        velocities = []
        for _ in range(steps):
            if native:
                scene.step()
                block = binding.contacts(other=ball)
                if idle:
                    idle.contacts(other=ball)
            else:
                block = binding.sphere(ball.links[0], RADIUS)
                if idle:
                    idle.sphere(ball.links[0], RADIUS)
                scene.step()
            origin, rotation = binding.pose()
            poses.append(np.column_stack([rotation, origin]))
            centers.append(ball.get_pos()[0].cpu().numpy().copy())
            velocities.append([body.get_vel(relative=False)[0, 2].item(), ball.get_vel()[0, 2].item()])
            accel.append(block.acceleration)
            forces.append(block.force)
            coords.append(block.coordinates)
        if idle and (idle.q.any() or ball.get_vel()[1].abs().max().item() > 1.0e-6):
            raise RuntimeError("The stationary environment received an impulse.")
        return dict(
            vectors=patch.vectors,
            force=np.concatenate(forces),
            poses=np.array(poses),
            centers=np.array(centers),
            velocity=np.array(velocities),
            q=np.vstack(coords),
            stereo=patch.listen(np.vstack(accel)),
            frequency=patch.frequency,
        )
    finally:
        scene.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--case", choices=(*CASES, "all"), default="plate", help="Impact scene")
    parser.add_argument("--input", type=Path, help="Use a matching GLB exported by instruments.py")
    parser.add_argument("-s", "--steps", type=int, default=4400, help="Number of 0.5 ms steps")
    parser.add_argument("-c", "--cpu", action="store_true", help="Run Genesis on CPU")
    parser.add_argument(
        "-o", "--output-dir", type=Path, default=Path("renders/regions"), help="Directory for recordings"
    )
    parser.add_argument("-r", "--record", action="store_true", help="Record the GLB, motion and WAV")
    parser.add_argument("--video", action="store_true", help="Record and render stereo MP4")
    parser.add_argument("--replay", action="store_true", help="Render a saved recording without Genesis")
    args = parser.parse_args()
    if args.steps < 1 or (args.input and (args.case == "all" or args.replay)):
        parser.error("Use positive steps and provide --input only for one new recording.")
    if not args.replay:
        import genesis as gs

        en.init(backend=gs.cpu if args.cpu else gs.gpu)
    with TemporaryDirectory() as tmp:
        root = args.output_dir if args.record or args.video or args.replay else Path(tmp)
        root.mkdir(parents=True, exist_ok=True)
        for case in CASES if args.case == "all" else [args.case]:
            path = root / case
            glb = path.with_suffix(".glb")
            if not args.replay:
                if args.input:
                    glb.write_bytes(args.input.read_bytes())
                else:
                    make_asset(case, glb)
            asset, patch = load(case, glb)
            if args.replay:
                with np.load(path.with_suffix(".npz")) as f:
                    data = dict(f)
            else:
                data = simulate(case, patch, 530 if en.is_smoke() else args.steps)
                print(case, patch.frequency[:3], abs(data["force"]).max(), data["velocity"][-1], flush=True)
                if args.record or args.video:
                    np.savez_compressed(path.with_suffix(".npz"), **data)
                    write_wav(path.with_suffix(".wav"), data["stereo"])
            if args.video or args.replay:
                if TYPE_CHECKING or __package__:
                    from examples.recipes.physics._asset_video import render
                else:
                    from _asset_video import render
                render(path, asset, patch, data, RADIUS)


if __name__ == "__main__":
    main()
