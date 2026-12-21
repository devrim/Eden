"""Read vision-based tactile deformation maps from an out-of-tree Sharpa Tacmap sensor.

---
tier: recipe
capabilities: [sensor.tacmap]
hardware: cpu
optional_deps: []
run: uv run python examples/recipes/sensors/engine_addon_tacmap.py
---

``Tacmap`` is a GPU-batched vision-based tactile sensor (VBTS) that stock Genesis does not ship,
ported from Sharpa Robotics' ``sharpa-tacmap`` / ``ExcitedButter/String`` implementation and
hosted as an :mod:`eden.engine` addon. Each valid pixel casts an inward ray from the elastomer
surface into scene collision geometry (with a two-pass inside test so objects in front of the
pad without penetration read zero), applies Sharpa's piecewise-linear quantization to ``uint8``
(``0..255``), and smooths the image with a separable 9x9 Gaussian blur.

By default this script builds a self-contained 64x64 planar tactile pad offline (no external
asset downloads) and sweeps a 15 mm sphere down into the pad and back out. Pass ``--map-dir``
pointing to a directory containing Sharpa's 240x240 ``tactileSensor_map_*.npy`` files to attach
all five fingertip sensors to :class:`~eden.options.robots.sharpa_wave.SharpaWave_R` instead.

Usage::

    uv run python examples/recipes/sensors/engine_addon_tacmap.py
    uv run python examples/recipes/sensors/engine_addon_tacmap.py -s 60 -o /tmp/tacmap.png
    uv run python examples/recipes/sensors/engine_addon_tacmap.py --map-dir /path/to/sharpa_maps
"""

from __future__ import annotations

from argparse import ArgumentParser

import genesis as gs
import numpy as np
import torch

import eden as en
from eden.engine.sensors import Tacmap, sharpa_tacmap_sensors
from eden.envs.base import EnvBase
from eden.options import EnvOptions, SceneOptions
from eden.options.entities import BoxOptions, PlaneOptions, SphereOptions
from eden.options.robots.sharpa_wave import SharpaWave_R
from eden.options.sensors import SensorOptions, SensorsOptions
from eden.utils.configs import EdenConfig
from eden.utils.geom import quat_to_R

INDENTER_RADIUS = 0.015


def make_flat_pad(height: int = 64, width: int = 64, half_extent: float = 0.012) -> tuple[np.ndarray, np.ndarray]:
    """Create a planar ``(H, W, 3)`` tactile pad on ``z = 0`` with outward ``+z`` normals."""
    xs = np.linspace(-half_extent, half_extent, width, dtype=np.float32)
    ys = np.linspace(-half_extent, half_extent, height, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys, indexing="xy")
    points = np.stack([gx, gy, np.zeros_like(gx)], axis=-1)
    normals = np.broadcast_to(np.array([0.0, 0.0, 1.0], dtype=np.float32), points.shape).copy()
    return points, normals


def build_flat_pad_env(show_viewer: bool) -> EnvBase:
    """Build an offline scene with a 64x64 planar tactile pad and a spherical indenter."""
    points, normals = make_flat_pad()
    config = EdenConfig(
        env_options=EnvOptions(num_envs=1, sim_dt=0.01, decimation=1, show_FPS=False),
        scene_options=SceneOptions(
            floor=PlaneOptions(),
            pad_base=BoxOptions(size=(0.04, 0.04, 0.02), default_root_pos=(0.0, 0.0, 0.49), fixed=True),
            indenter=SphereOptions(
                radius=INDENTER_RADIUS,
                default_root_pos=(0.0, 0.0, 0.50 + INDENTER_RADIUS + 0.004),
                fixed=True,
                batch_fixed_verts=True,
            ),
        ),
        sensors_options=SensorsOptions(
            pad=SensorOptions(
                sensor=Tacmap(points=points, normals=normals, pos_offset=(0.0, 0.0, 0.01)),
                attach_entity_name="pad_base",
            ),
        ),
    )
    env = EnvBase.from_config(config, show_viewer=show_viewer)
    env.build()
    env.reset()
    return env


def build_sharpa_env(map_dir: str, show_viewer: bool) -> EnvBase:
    """Build a Sharpa Wave right hand with all five 240x240 fingertip Tacmap sensors."""
    config = EdenConfig(
        env_options=EnvOptions(num_envs=1, sim_dt=0.01, decimation=1, show_FPS=False),
        scene_options=SceneOptions(
            floor=PlaneOptions(),
            hand=SharpaWave_R.with_elastomer_links(default_root_pos=(0.0, 0.0, 0.4), is_fixed_base=True),
            indenter=SphereOptions(
                radius=INDENTER_RADIUS,
                default_root_pos=(0.0, 0.0, 1.0),
                fixed=True,
                batch_fixed_verts=True,
            ),
        ),
        sensors_options=SensorsOptions(
            **sharpa_tacmap_sensors("hand", side="right", attach_to="elastomer", map_dir=map_dir),
        ),
    )
    env = EnvBase.from_config(config, show_viewer=show_viewer)
    env.build()
    env.reset()
    return env


def save_png(path: str, img_u8: np.ndarray) -> None:
    """Write a ``(H, W)`` uint8 deformation map to a grayscale PNG."""
    from PIL import Image

    Image.fromarray(img_u8, mode="L").save(path)


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--gpu", action="store_true", help="Run on the GPU instead of the CPU")
    parser.add_argument("-v", "--vis", action="store_true", help="Open the interactive viewer")
    parser.add_argument("-s", "--steps", type=int, default=60, help="Number of indentation steps to run")
    parser.add_argument("-o", "--output", type=str, default=None, help="Save peak deformation map as grayscale PNG")
    parser.add_argument(
        "--map-dir",
        type=str,
        default=None,
        help="Optional directory with Sharpa 240x240 tactileSensor_map_*.npy files to run on SharpaWave_R",
    )
    args = parser.parse_args()

    en.init(backend=gs.gpu if args.gpu else gs.cpu)
    steps = 5 if en.is_smoke() else args.steps

    hand = None
    q0 = None
    if args.map_dir is not None:
        env = build_sharpa_env(args.map_dir, show_viewer=args.vis)
        sensor_name = "tacmap_index"
        hand = env.entities["hand"]
        q0 = hand.get_dofs_pos().clone()
        s_pos = env.sensors[sensor_name].get_pos()[0].cpu().numpy()
        s_rot = quat_to_R(env.sensors[sensor_name].get_quat()[0]).cpu().numpy()
        pts_m, nrm_u, valid = env.sensors[sensor_name].sensor.options.load_map()
        valid_pts = pts_m[valid]
        valid_nrm = nrm_u[valid]
        normal_local = valid_nrm.mean(axis=0)
        normal_local /= np.linalg.norm(normal_local)
        # Anchor the sweep at the dome apex in the sensor's solver frame so step 0 starts clear.
        apex_idx = int(np.argmax(valid_pts @ normal_local))
        surface_origin = s_pos + s_rot @ valid_pts[apex_idx]
        surface_normal = s_rot @ normal_local
    else:
        env = build_flat_pad_env(show_viewer=args.vis)
        sensor_name = "pad"
        surface_origin = np.array([0.0, 0.0, 0.50], dtype=np.float32)
        surface_normal = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    sensor = env.sensors[sensor_name]
    peak_map = None
    peak_level = -1

    # Sweep indenter from +1 mm clearance down to 3 mm penetration and back out.
    for step in range(steps):
        if hand is not None and q0 is not None:
            hand.set_dofs_pos(q0)
        phase = step / max(steps - 1, 1)
        penetration = 0.003 * np.sin(np.pi * phase) - 0.001 * (1.0 - np.sin(np.pi * phase))
        center = surface_origin + (INDENTER_RADIUS - penetration) * surface_normal
        env.entities["indenter"].set_pos(torch.tensor(center[None, :], dtype=torch.float32, device=env.device))
        env.step()

        deform = sensor.read()[0].cpu().numpy()
        depth = sensor.sensor.read_depth()[0].cpu().numpy()
        max_q = int(deform.max())
        if max_q > peak_level:
            peak_level = max_q
            peak_map = deform.copy()
        if step in (0, steps // 2, steps - 1):
            en.logger.info(
                f"step {step:3d}/{steps}: active_px={int((deform > 0).sum()):5d}, "
                f"max_depth={float(depth.max()) * 1e3:5.2f} mm, max_uint8={max_q:3d}"
            )

    if args.output and peak_map is not None:
        save_png(args.output, peak_map)
        en.logger.info(f"saved peak deformation map ({peak_map.shape}, max={peak_level}) to {args.output}")

    env.destroy()


if __name__ == "__main__":
    main()
