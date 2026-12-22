"""Mochi nested soft pads + blended outer glove: Wuji Hand 2.2 wraps a cylinder with compliant pads and skins.

---
tier: recipe
capabilities: [solver.mochi]
hardware: gpu-fp64
optional_deps: []
run: uv run python examples/recipes/mochi/wuji_hand_soft_glove.py -v
---

Demonstrates Project SuperDex v1.2.0's coupled articulated-soft skinning stack on Eden's built-in
``WujiHand2_2Skeleton_R`` dexterous hand:

1. **Nested soft pads** (`MochiRigidEntity.attach_nested_soft_actor`): six tetrahedral silicone pads (palm + five
   distal fingertips) solved directly in the articulated links' coordinate frames with Dirichlet attachment nodes
   (no penalty-spring attachment tuning) and exact coupled residuals/Hessians.
2. **Blended outer glove skins** (`MochiRigidEntity.attach_skinned_mesh` with `blend_soft_entities`): continuous
   surface skins interpolated over each nested pad via ``x = T(q)(x_0 + alpha u)`` so outer glove contact forces
   and stiffness Hessians propagate into both soft-pad DOFs and hand joint DOFs.
3. **Elasto-plastic friction + BDF2**: stateful stick-slip friction anchors on the blended skins hold a rigid
   cylinder in a compliant power grasp without drift.

    uv run python examples/recipes/mochi/wuji_hand_soft_glove.py -v
"""

import argparse
import math

import genesis as gs
import numpy as np
import torch
from _mochi_common import MOCHI_GRAVITY, VideoRecorder, init, newton_iterations, recording_cameras

import eden as en
from eden.engine.solvers.mochi.options import MochiOptions
from eden.envs.base import EnvBase
from eden.options import EnvOptions, SceneOptions
from eden.options.entities import BoxOptions, CylinderOptions, PlaneOptions
from eden.options.materials import MochiElasticMaterialOptions, MochiRigidMaterialOptions

CAM_POS, CAM_LOOKAT = (0.28, 0.24, 0.24), (-0.02, 0.0, 0.08)

# Palm-up orientation: -90 deg about Y maps Wuji Hand's palmar +X axis to world +Z (up) and fingers to -X.
_S = math.sqrt(0.5)
HAND_POS = (0.06, 0.0, 0.05)
HAND_QUAT = (_S, 0.0, -_S, 0.0)

# Horizontal cylinder along world Y resting directly above the compliant palm pad.
CYL_RADIUS = 0.024
CYL_HEIGHT = 0.14
CYL_POS = (0.005, 0.0, 0.115)
CYL_QUAT = (_S, _S, 0.0, 0.0)

# (pad_name, link_name, center_world, size_xyz, mount_axis, mount_sign)
# mount_sign = -1 constrains the min face along mount_axis (bone side) and blends alpha from 0 -> 1 toward +mount_axis.
PAD_SPECS = (
    ("palm_pad", "r_wrist", (0.015, 0.0, 0.068), (0.060, 0.068, 0.014), 2, -1),
    ("thumb_pad", "r_thumb_distal", (-0.005, 0.095, 0.072), (0.022, 0.016, 0.016), 2, -1),
    ("index_pad", "r_index_finger_distal", (-0.102, 0.041, 0.054), (0.024, 0.016, 0.012), 2, -1),
    ("middle_pad", "r_middle_finger_distal", (-0.108, 0.005, 0.048), (0.024, 0.016, 0.012), 2, -1),
    ("ring_pad", "r_ring_finger_distal", (-0.099, -0.028, 0.053), (0.024, 0.016, 0.012), 2, -1),
    ("pinky_pad", "r_pinky_distal", (-0.082, -0.055, 0.059), (0.022, 0.014, 0.012), 2, -1),
)


def _grasp_target(dofs_name: tuple[str, ...], phase: float, device: torch.device) -> torch.Tensor:
    """Smooth power-grasp joint target for Wuji Hand 2.2 (phase in [0, 1])."""
    target = torch.zeros((1, len(dofs_name)), dtype=gs.tc_float, device=device)
    for k, name in enumerate(dofs_name):
        if "thumb_cmc_flex" in name:
            target[0, k] = 0.70 * phase
        elif "thumb_cmc_abd" in name:
            target[0, k] = -0.35 * phase
        elif "thumb_mcp" in name:
            target[0, k] = 0.65 * phase
        elif "thumb_ip" in name:
            target[0, k] = 0.55 * phase
        elif "mcp_flex" in name:
            target[0, k] = 0.85 * phase
        elif "pip" in name:
            target[0, k] = 0.95 * phase
        elif "dip" in name:
            target[0, k] = 0.65 * phase
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-v", "--vis", action="store_true", help="Open the interactive viewer")
    parser.add_argument("-c", "--cpu", action="store_true", help="Run on the CPU backend instead of the GPU")
    parser.add_argument("-s", "--steps", type=int, default=180, help="Number of simulation steps")
    parser.add_argument("-r", "--record", action="store_true", help="Record a video of the run")
    parser.add_argument(
        "-o", "--output-dir", type=str, default="renders/mochi", help="Directory the recorded video is written to"
    )
    args = parser.parse_args()
    init(args)
    steps = 5 if en.is_smoke() else args.steps

    silicone = MochiElasticMaterialOptions(
        E=8e4,
        nu=0.38,
        rho=1050.0,
        penalty_coefficient=1e6,
        friction=1.4,
        prefer_elasto_plastic_friction=True,
        collider_type="none",
    )
    pad_options = {
        pad_name: BoxOptions(
            size=size,
            default_root_pos=pos,
            material=silicone,
            surface=gs.surfaces.Default(color=(0.92, 0.55, 0.38)),
        )
        for pad_name, _, pos, size, _, _ in PAD_SPECS
    }

    env = EnvBase(
        env_options=EnvOptions(
            num_envs=1,
            sim_dt=1.0 / 60.0,
            mochi_options=MochiOptions(
                gravity=MOCHI_GRAVITY,
                n_newton_iterations=8,
                integrator="bdf2",
            ),
        ),
        scene_options=SceneOptions(
            plane=PlaneOptions(
                material=MochiRigidMaterialOptions(penalty_coefficient=1e6, friction=1.0),
            ),
            hand=en.robots.WujiHand2_2Skeleton_R(
                with_mount=False,
                is_fixed_base=True,
                default_root_pos=HAND_POS,
                default_root_quat=HAND_QUAT,
                default_dofs_force_limits={},
                material=MochiRigidMaterialOptions(
                    penalty_coefficient=1e6,
                    friction=1.4,
                    prefer_elasto_plastic_friction=True,
                ),
            ),
            cylinder=CylinderOptions(
                radius=CYL_RADIUS,
                height=CYL_HEIGHT,
                default_root_pos=CYL_POS,
                default_root_quat=CYL_QUAT,
                material=MochiRigidMaterialOptions(
                    rho=250.0,
                    penalty_coefficient=1e6,
                    friction=1.4,
                    prefer_elasto_plastic_friction=True,
                ),
                surface=gs.surfaces.Default(color=(0.25, 0.65, 0.90)),
            ),
            **pad_options,
        ),
        cameras_options=recording_cameras(args, pos=CAM_POS, lookat=CAM_LOOKAT),
        show_viewer=args.vis,
    )

    def bind_soft_glove():
        hand = env.entities["hand"]
        for pad_name, link_name, _, _, axis, mount_sign in PAD_SPECS:
            pad = env.entities[pad_name]
            verts = pad._entity.init_positions
            lo, hi = float(verts[:, axis].min()), float(verts[:, axis].max())
            span = max(hi - lo, 1e-6)
            if mount_sign < 0:
                constrained = np.where(verts[:, axis] < lo + 1e-3)[0]
                alpha = np.clip((verts[:, axis] - lo) / span, 0.0, 1.0)
            else:
                constrained = np.where(verts[:, axis] > hi - 1e-3)[0]
                alpha = np.clip((hi - verts[:, axis]) / span, 0.0, 1.0)
            hand.attach_nested_soft_actor(pad, constrained, link=link_name, stress_mode="auto", inertia_mode="posed")
            hand.attach_skinned_mesh(
                verts,
                pad._entity.surface_triangles,
                link=link_name,
                blend_soft_entities=pad,
                blend_soft_verts=np.arange(len(verts), dtype=np.int32),
                blend_weights=alpha,
                penalty_coefficient=1e6,
                friction=1.4,
                prefer_elasto_plastic_friction=True,
                surface=gs.surfaces.Default(color=(0.95, 0.72, 0.58)),
            )

    env.register_pre_build_hook(bind_soft_glove)
    env.build()
    env.reset()

    hand = env.entities["hand"]
    cylinder = env.entities["cylinder"]
    plane = env.entities["plane"]
    # Route cylinder contact strictly through the blended outer glove skins (pads deform via blending).
    for pad_name, _, _, _, _, _ in PAD_SPECS:
        pad = env.entities[pad_name]
        pad.set_contact_enabled(cylinder, False)
        pad.set_contact_enabled(plane, False)

    dofs_name = tuple(hand.dofs_name)
    rec = VideoRecorder(env, args, "wuji_hand_soft_glove")
    for step in range(steps):
        phase = min(1.0, (step + 1) / 90.0)
        hand.control_dofs_pos(_grasp_target(dofs_name, phase, env.device))
        env.step()
        rec.frame()
        if step in (0, 45, 90, steps - 1):
            cyl_pos = cylinder.get_pos()[0].cpu().numpy()
            print(
                f"step {step:3d}: cyl=({cyl_pos[0]:+.4f}, {cyl_pos[1]:+.4f}, {cyl_pos[2]:+.4f}) "
                f"newton={newton_iterations(env)}"
            )
    rec.close()


if __name__ == "__main__":
    main()
