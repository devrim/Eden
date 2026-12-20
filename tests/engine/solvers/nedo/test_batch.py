"""Mixed NeDO layouts share an environment index and no physics state."""

from functools import partial

import genesis as gs
import pytest
import torch

from eden.engine.solvers.nedo import NedoBatch, NedoCloth, NedoClothGrid, NedoOptions, NedoRigid, create_nedo_scene


def _cloth(n, count, *, dt=1 / 300):
    scene = create_nedo_scene(
        nedo_options=NedoOptions(soft_contact_ke=1000, soft_contact_gap=0.01),
        sim_options=gs.options.SimOptions(dt=dt, gravity=(0, 0, -9.81)),
        show_viewer=False,
    )
    scene.add_entity(
        NedoClothGrid(dim_x=n, dim_y=n, cell_x=0.02, cell_y=0.02, pos=(-0.04, -0.04, 0.052)),
        material=NedoCloth(density=0.2, particle_radius=0.003),
        name="cloth",
    )
    for i in range(n - 3):
        scene.add_entity(
            gs.morphs.Box(size=(0.06, 0.06, 0.1), pos=(0.2 * i, 0.0, 0.0)),
            material=NedoRigid(friction=0.6, contact_ke=1000),
            name=f"box{i}",
        )
    scene.build(n_envs=count)
    return scene


FACTORIES = {"small": partial(_cloth, 4), "large": partial(_cloth, 5)}


def test_mixed_contact_and_restore():
    with NedoBatch(["small", "large", "small"], FACTORIES) as batch:
        assert batch.body_offsets == (0, 1, 3, 4)
        assert batch.particle_offsets == (0, 25, 61, 86)
        scene, lane = batch.locate(2)
        assert [ids for _, _, ids in batch.groups()] == [(0, 2), (1,)]
        assert lane == 1 and scene is batch.locate(0)[0]
        solver = scene.nedo_solver
        # The last box is clear of its cloth. Both cloth and body should respond
        # to contact in the first environment relative to this free-fall control.
        pos, _ = solver.get_bodies_pose(envs_idx=[lane])
        pos[..., 2] -= 0.2
        solver.set_bodies_pose(pos=pos, envs_idx=[lane])
        start = batch.get_bodies_pose()[0]
        batch.step()
        dx = batch.get_bodies_pose()[0] - start
        particles = batch.get_particles_pos()
        assert dx[0, 2] < dx[-1, 2]
        assert particles[:25, 2].max() > particles[-25:, 2].max()
        assert batch.get_particles_vel()[0:25, 2].max() > batch.get_particles_vel()[-25:, 2].max()
        linear, angular = batch.get_bodies_vel()
        assert linear[0, 2] < linear[-1, 2]
        assert torch.isfinite(angular).all()
        saved = batch.get_state()
        body, quat = batch.get_bodies_pose()
        batch.step()
        after = batch.get_particles_pos()
        batch.reset(torch.tensor([0, 1], device=batch.device), state=saved)
        torch.testing.assert_close(batch.get_particles_pos()[:61], particles[:61], rtol=0, atol=0)
        torch.testing.assert_close(batch.get_particles_pos()[61:], after[61:], rtol=0, atol=0)
        for actual, expected in zip(batch.get_bodies_pose(), (body, quat), strict=True):
            torch.testing.assert_close(actual[:3], expected[:3], rtol=0, atol=0)
        batch.reset(state=saved)
        batch.step()
        torch.testing.assert_close(batch.get_particles_pos(), after, atol=1e-6, rtol=0)
        forces = torch.arange(86 * 3, device=batch.device, dtype=torch.float32).reshape(-1, 3)
        batch.set_particles_external_force(forces)
        torch.testing.assert_close(solver.get_particles_external_force()[1], forces[61:])
        with pytest.raises(IndexError):
            batch.reset([1, 3])
        batch.reset()
        assert torch.count_nonzero(solver.get_particles_external_force()) == 0
        # Lane 2 now starts in contact instead of free fall. The other lanes
        # must reproduce their first step, including the lane sharing its scene.
        torch.testing.assert_close(batch.get_bodies_pose()[0][-1], start[0])
        batch.step()
        torch.testing.assert_close(batch.get_particles_pos()[:61], particles[:61], rtol=0, atol=0)
        assert not torch.equal(batch.get_particles_pos()[61:], particles[61:])
        for actual, expected in zip(batch.get_bodies_pose(), (body, quat), strict=True):
            torch.testing.assert_close(actual[:3], expected[:3], rtol=0, atol=0)


def test_layout_validation():
    with pytest.raises(ValueError, match="at least one"):
        NedoBatch([], FACTORIES)
    with pytest.raises(ValueError, match="unknown"):
        NedoBatch(["small", "unknown"], FACTORIES)


def test_interleaved_lanes_match_independent_scenes():
    layouts = ("large", "small", "large")
    with NedoBatch(layouts, FACTORIES) as batch:
        force = torch.zeros(batch.particle_offsets[-1], 3, device=batch.device)
        for i in range(batch.n_envs):
            force[batch.particle_offsets[i], 0] = 0.001 * (i + 1)
        batch.set_particles_external_force(force)
        for _ in range(3):
            batch.step()
        for i, key in enumerate(layouts):
            particles = slice(*batch.particle_offsets[i : i + 2])
            bodies = slice(*batch.body_offsets[i : i + 2])
            scene = FACTORIES[key](0)
            try:
                solver = scene.nedo_solver
                solver.set_particles_external_force(force[particles])
                for _ in range(3):
                    scene.step(update_visualizer=False)
                torch.testing.assert_close(
                    batch.get_particles_pos()[particles], solver.get_particles_pos(), atol=1e-6, rtol=0
                )
                for actual, expected in zip(batch.get_bodies_pose(), solver.get_bodies_pose(), strict=True):
                    torch.testing.assert_close(actual[bodies], expected, atol=1e-6, rtol=0)
            finally:
                scene.destroy()
