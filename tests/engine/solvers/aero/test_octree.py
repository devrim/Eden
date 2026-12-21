"""Adaptive balanced octree topology, coarse/fine flux, and Mochi coupling tests."""

import pytest
import torch

from eden.engine.solvers.aero.air import MACGrid
from eden.engine.solvers.aero.options import AeroOptions


def grid(batch=1, **kwargs):
    opts = dict(resolution=(16, 16, 16), spacing=1.0, transport="particles", viscosity=0.0)
    opts.update(kwargs)
    return MACGrid(AeroOptions(**opts), batch, device="cpu", dtype=torch.float64)


def test_octree_rebuild_balance_and_flux():
    g = grid(2, octree_depth=3, boundaries=("open",) * 6)
    u = g.velocity
    u[0, 0, 4, 4, 4] = 1
    w = g.tree.partition(u)
    assert set(w[0].unique().tolist()) >= {1, 2, 4}
    assert w[1].min() == 8
    for axis in range(3):
        assert w[0].double().log2().diff(dim=axis).abs().max() <= 1
    out = g.tree.project(u)
    assert g.tree.counts[1] == 8 and 8 < g.tree.counts[0] < 16**3
    div = g.divergence(out)[0]
    for size in (1, 2, 4, 8):
        mask = w[0] == size
        totals = torch.nn.functional.avg_pool3d((div * mask)[None], size, size)
        assert totals.abs().max() < 2e-6
    assert g.divergence(g.advance(0.1)).abs().max() < 1e-10
    assert g.tree.partition(torch.zeros_like(u)).min() == 8


def test_fully_refined_pressure_matches_mac_on_odd_box():
    g = grid(resolution=(9, 10, 11), octree_depth=3, boundaries=("wall",) + ("open",) * 5)
    u = g.velocity.normal_(generator=torch.Generator().manual_seed(5))
    projected = g.tree.project(u)
    assert g.tree.counts == [990]
    torch.testing.assert_close(projected, g.project(u), atol=1e-5, rtol=1e-5)


def test_tree_validation():
    from eden.engine.solvers.aero import AirSource

    with pytest.raises(ValueError, match="finite"):
        AeroOptions(octree_depth=1)
    with pytest.raises(ValueError, match="inlet"):
        AeroOptions(
            octree_depth=1,
            boundaries=("inlet", "open", "wall", "wall", "wall", "wall"),
            inlet_velocity=(1.0, 0.0, 0.0),
        )
    src = AirSource(kind="fan", center=(0.0, 0.0, 0.0), radius=0.05, speed=1.0)
    with pytest.raises(ValueError, match="sources"):
        AeroOptions(
            resolution=(8, 8, 8),
            spacing=0.05,
            origin=(-0.2, -0.2, -0.2),
            octree_depth=1,
            boundaries=("open",) * 6,
            sources=(src,),
        )
    g = grid(octree_depth=1, boundaries=("open",) * 6, origin=(-8.0, -8.0, -8.0))
    with pytest.raises(ValueError, match="sources"):
        g.set_sources((AirSource(kind="fan", center=(0.0, 0.0, 0.0), radius=1.0, speed=1.0),))


def test_uniform_flow_and_hanging_face_conservation():
    g = grid(octree_depth=3, boundaries=("open",) * 6, wind=(0.2, -0.3, 0.5))
    u = torch.where(g.box.free, g.velocity, 0)
    torch.testing.assert_close(g.tree.project(u), u)
    assert g.tree.counts == [8]
    u[0, 1, 6, 7, 8] += 0.3
    projected = g.tree.project(u)
    for axis in range(3):
        component = g.box.component(projected, axis)
        net = component.select(axis + 1, -1).sum() - component.select(axis + 1, 0).sum()
        assert net.isfinite()
    assert abs(g.divergence(projected).sum()) < 1e-5


def test_quiet_interface_stays_refined_and_tracks_body():
    g = grid(2, octree_depth=3, boundaries=("open",) * 6, origin=(0, 0, 0))
    positions = g.velocity.new_tensor([[[2.0, 2, 2]], [[14.0, 14, 14]]])
    g.advance(0.01, (positions,))
    w = g.tree.partition(g.velocity)
    assert (w[0, :6, :6, :6] == 1).all()
    assert w[1, 0, 0, 0] > 1
    assert w[0, -1, -1, -1] > 1
    assert w[1, -1, -1, -1] == 1
    g.advance(0.01)
    assert g.tree.counts == [8, 8]


def test_octree_float32_nonfinite_and_empty_surface():
    opts = AeroOptions(
        resolution=(12, 12, 12),
        spacing=0.05,
        origin=(0.0, 0.0, 0.0),
        transport="particles",
        octree_depth=2,
        boundaries=("open",) * 6,
    )
    g = MACGrid(opts, 2, device="cpu", dtype=torch.float32)
    g.velocity[0, 0, 4:7, 4:7, 4:7] = 0.5
    g.velocity.copy_(g.project(g.velocity))
    empty = g.velocity.new_zeros((2, 0, 3))
    g.velocity.copy_(g.advance(0.01, (empty,)))
    assert torch.isfinite(g.velocity).all()
    assert g.divergence(g.velocity).abs().max() * g.dx < 1e-5
    g.velocity[0, 0, 2, 2, 2] = float("nan")
    with pytest.raises(FloatingPointError, match="Nonfinite"):
        g.advance(0.01)


def test_octree_per_body_protection_preserves_coarse_interior():
    g = grid(1, resolution=(24, 16, 16), spacing=1.0, origin=(0.0, 0.0, 0.0), octree_depth=3, boundaries=("open",) * 6)
    left_body = g.velocity.new_tensor([[[1.0, 8.0, 8.0]]])
    right_body = g.velocity.new_tensor([[[22.0, 8.0, 8.0]]])
    g.advance(0.01, (left_body, right_body))
    w_separate = g.tree.partition(g.velocity)
    g.advance(0.01, (torch.cat((left_body, right_body), dim=1),))
    w_merged = g.tree.partition(g.velocity)
    # Per-body AABBs leave the gap between the two bodies coarsened while merged AABB refines the middle.
    assert w_separate[0, 12, 8, 8].item() > 1
    assert w_merged[0, 12, 8, 8].item() == 1


def test_live_mochi_scene_with_octree_and_two_shells():
    import genesis as gs

    from eden.engine.solvers.mochi import MochiOptions, create_mochi_scene
    from eden.engine.solvers.mochi.materials import Shell
    from eden.utils.procedural_meshes import grid_sheet_file

    opts = AeroOptions(
        coupling="strong",
        coupling_tolerance=5e-4,
        transport="particles",
        shell_sampling="centroid",
        octree_depth=2,
        resolution=(24, 16, 16),
        spacing=0.025,
        origin=(-0.3, -0.2, -0.2),
        boundaries=("open",) * 6,
        iterations=64,
        tolerance=1e-5,
    )
    scene = create_mochi_scene(
        sim_options=gs.options.SimOptions(dt=0.002, substeps=1, gravity=(0, 0, 0)),
        mochi_options=MochiOptions(
            aero=opts,
            linesearch_type="armijo",
            n_newton_iterations=32,
            newton_abs_tol=0.06,
            linear_tolerance_strategy="constant",
        ),
        show_viewer=False,
    )
    sheet_a = scene.add_entity(
        gs.morphs.Mesh(file=grid_sheet_file((0.08, 0.08), (3, 3)), pos=(-0.20, 0.0, 0.0)),
        material=Shell(E=5e4, rho=80, thickness=0.001, penalty_coefficient=1e6, collider_type="none"),
    )
    sheet_b = scene.add_entity(
        gs.morphs.Mesh(file=grid_sheet_file((0.08, 0.08), (3, 3)), pos=(0.20, 0.0, 0.0)),
        material=Shell(E=5e4, rho=80, thickness=0.001, penalty_coefficient=1e6, collider_type="none"),
    )
    try:
        scene.build(n_envs=1)
        aero = scene.mochi_solver.aero
        sheet_a.set_velocity([[0.0, 0.0, 0.2]])
        sheet_b.set_velocity([[0.0, 0.0, -0.2]])
        scene.step()
        assert aero.grid.tree.counts[0] < 24 * 16 * 16
        assert aero.grid.divergence(aero.grid.velocity).abs().max() * aero.grid.dx < 1e-5
        assert aero.residual.item() <= opts.coupling_tolerance
    finally:
        scene.destroy()
