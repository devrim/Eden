"""Boundary flux, linear impulse projection and volume sources."""

import math

import numpy as np
import pytest
import torch

from eden.engine.solvers.aero import AeroOptions, AirSource
from eden.engine.solvers.aero.air import MACGrid
from eden.engine.solvers.aero.coupling import Interface, _exchange, exchange

OPEN = ("open", "open", "wall", "wall", "wall", "wall")


def grid(boundaries=OPEN, batch=2, dtype=torch.float64, **kw):
    options = AeroOptions(resolution=(10, 8, 7), spacing=0.02, origin=(-0.1, -0.08, -0.07), boundaries=boundaries, **kw)
    return MACGrid(options, batch, device="cpu", dtype=dtype)


@pytest.mark.parametrize("face", range(6))
def test_uniform_inlet(face):
    faces = ["wall"] * 6
    faces[face] = "inlet"
    faces[face ^ 1] = "open"
    wind = [0.0] * 3
    wind[face // 2] = (-1) ** (face % 2) * 1.2
    g = grid(tuple(faces), inlet_velocity=tuple(wind))
    u = g.advance(0.022)
    for i in range(3):
        assert (g.box.component(u, i) - wind[i]).abs().max() < 1e-11
    assert g.divergence(u).abs().max() < 1e-11


def test_oblique_inlet_with_viscosity():
    g = grid(
        ("inlet", "open", "open", "open", "wall", "wall"),
        inlet_velocity=(1.0, 0.5, 0.0),
        wind=(1.0, 0.5, 0.0),
        viscosity=1e-3,
    )
    u = g.advance(0.01)
    for i, expected in enumerate((1.0, 0.5, 0.0)):
        assert (g.box.component(u, i) - expected).abs().max() < 1e-12
    assert g.divergence(u).abs().max() < 1e-12


def test_no_wrap_and_impulse_projection():
    g = grid(("inlet", *OPEN[1:]), inlet_velocity=(1, 0, 0))
    u = g.velocity
    v = torch.randn(u.shape, dtype=u.dtype, generator=torch.Generator().manual_seed(1))
    w = g.project(v)
    assert g.divergence(w).abs().max() < 1e-10
    assert abs(((v - w) * w).sum()) < 1e-10
    assert not w[:, 0, 0].any()
    torch.testing.assert_close(w, g.project(w))
    p = u.new_tensor([[[-0.099, 0, 0]]]).expand(2, 1, 3)
    n = u.new_tensor([0, 1, 0]).expand_as(p)
    field = torch.zeros_like(u)
    field[:, 1, -2] = 1
    assert not Interface(g, p, n).sample(field).any()
    assert not g.box.transport(field, 0.01)[:, 1, 0].any()
    # Adjoint identity holds even when multiple trilinear corners clamp to boundary faces.
    margin_points = u.new_tensor([[[-0.099, -0.079, -0.069], [0.099, 0.079, 0.069]]]).expand(2, -1, -1)
    margin_normals = u.new_tensor([[[0.6, 0.8, 0.0], [0.0, 0.6, 0.8]]]).expand_as(margin_points)
    mapping = Interface(g, margin_points, margin_normals)
    impulse = u.new_tensor([[1.0, -2.0], [3.0, 0.5]])
    rand_u = torch.randn(u.shape, dtype=u.dtype, generator=torch.Generator().manual_seed(2))
    torch.testing.assert_close((mapping.sample(rand_u) * impulse).sum(), (mapping.spread(impulse) * rand_u).sum())
    with pytest.raises(ValueError, match="inside"):
        Interface(g, p - 1, n)
    p_nan = p.clone()
    p_nan[0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="nonfinite"):
        Interface(g, p_nan, n)
    # Sync-free deferred check flags out-of-bounds and NaN without overflowing or crashing.
    _, _, _, _, ok_oob = _exchange(g, u, p + 1e20, torch.zeros_like(p), n, u.new_zeros(2, 1), check_bounds=False)
    assert ok_oob is not None and not ok_oob
    _, _, _, _, ok_nan = _exchange(g, u, p_nan, torch.zeros_like(p), n, u.new_zeros(2, 1), check_bounds=False)
    assert ok_nan is not None and not ok_nan
    n = u.new_tensor([1, 0, 0]).expand_as(p)
    air, _, _, slip = exchange(g, u, p + 0.04, torch.zeros_like(p), n, u.new_zeros(2, 1))
    assert slip.abs().max() < 1e-10
    assert g.divergence(air).abs().max() < 1e-10
    torch.testing.assert_close(air[:, 0, 0], u[:, 0, 0])


@pytest.mark.parametrize("kind,sign", [("fan", 0), ("jet", 1), ("suction", -1)])
def test_actuator_flux_and_partial_reset(kind, sign):
    s = AirSource(kind=kind, center=(0, 0, 0), radius=0.04, speed=1.6)
    g = grid(sources=(s,))
    initial = g.velocity.clone()
    g.velocity[1, 0, 4] += 5
    g.velocity.copy_(g.advance(0.01))
    ref = grid(batch=1, sources=(s,))
    torch.testing.assert_close(g.velocity[:1], ref.advance(0.01), atol=1e-12, rtol=0)
    vx = g.box.component(g.velocity, 0)
    flux = (vx[:, -1] - vx[:, 0]).sum((1, 2)) * g.dx**2
    assert (flux - sign * math.pi * s.radius**2 * s.speed).abs().max() < 1e-12
    assert (g.divergence(g.velocity) - g.target_divergence).abs().max() < 1e-10
    if kind == "fan":
        assert vx[0, 5, 4, 3] > 0
    saved = g.velocity[0].clone()
    for idx in ([1], 1, np.int64(1), torch.tensor(1)):
        g.velocity[1] = saved + 1
        g.reset(idx)
        torch.testing.assert_close(g.velocity[1], initial[1])
        torch.testing.assert_close(g.velocity[0], saved)
    g.set_sources([])
    assert g.divergence(g.advance(0.002)).abs().max() < 1e-10


def test_fan_boundary_symmetry_and_periodic_fan():
    # Symmetric fan placement half a cell from x- vs x+ must populate both boundary faces equally.
    lo = grid(batch=1, sources=(AirSource(kind="fan", center=(-0.09, 0, 0), radius=0.04, speed=2.0),))
    hi = grid(batch=1, sources=(AirSource(kind="fan", center=(0.09, 0, 0), radius=0.04, speed=2.0),))
    assert lo.rate is not None and hi.rate is not None
    assert lo.drive is not None and hi.drive is not None
    assert hi.rate[0, 0, -1, 4, 3] > 0
    torch.testing.assert_close(lo.rate[0, 0, 0], hi.rate[0, 0, -1])
    torch.testing.assert_close(lo.rate.sum(), hi.rate.sum())
    torch.testing.assert_close(lo.drive.sum(), hi.drive.sum())
    # Fans also work in periodic boxes with wraparound distance.
    periodic = grid(
        boundaries=None, batch=1, sources=(AirSource(kind="fan", center=(-0.09, 0, 0), radius=0.04, speed=2.0),)
    )
    u = periodic.advance(0.01)
    assert u[0, 0].max() > 0.1
    assert periodic.divergence(u).abs().max() < 1e-12


def test_float32_open_box_and_padding_isolation():
    g = grid(("inlet", *OPEN[1:]), batch=1, dtype=torch.float32, inlet_velocity=(1.0, 0, 0))
    # Corrupting an unused padding slice must not affect CFL or cause nonfinite errors.
    g.velocity[0, 0, :, -1, :] = float("nan")
    u = g.advance(0.005)
    assert torch.isfinite(u).all()
    assert g.divergence(u).abs().max() < 1e-5
    p = u.new_tensor([[[0.0, 0.0, 0.0]]])
    n = u.new_tensor([[[1.0, 0.0, 0.0]]])
    air, _, _, slip = exchange(g, u, p, torch.zeros_like(p), n, u.new_zeros(1, 1))
    assert slip.abs().max() < 1e-5
    assert g.divergence(air).abs().max() < 1e-5


def test_moving_and_paired_sources_and_validation():
    jet = AirSource(kind="jet", center=(-0.05, 0, 0), radius=0.03, speed=1)
    sink = AirSource(kind="suction", center=(0.05, 0, 0), radius=0.03, speed=1)
    g = grid()
    g.set_sources((jet, sink))
    d = g.divergence(g.advance(0.001))
    assert d[:, 2].mean() > 0 and d[:, 7].mean() < 0
    assert d.mean().abs() < 1e-12
    g.set_sources([jet.model_copy(update={"center": sink.center})])
    assert g.divergence(g.advance(0.001))[:, 7].mean() > 1
    with pytest.raises(TypeError, match="AirSource"):
        g.set_sources(["invalid"])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="nonzero"):
        AirSource(kind="fan", center=(0, 0, 0), direction=(0, 0, 0), radius=0.03, speed=1)
    with pytest.raises(ValueError, match="open"):
        grid(None, sources=(jet,))
    with pytest.raises(ValueError, match="open"):
        grid(("wall",) * 6)
    with pytest.raises(ValueError, match="inlet"):
        grid(OPEN, inlet_velocity=(1, 0, 0))
    with pytest.raises(ValueError, match="into"):
        grid(("inlet", *OPEN[1:]), inlet_velocity=(-1, 0, 0))
    # Config-time source validation rejects bad radius and out-of-bounds center in AeroOptions.
    with pytest.raises(ValueError, match="radius"):
        AeroOptions(
            resolution=(10, 8, 7),
            spacing=0.02,
            origin=(-0.1, -0.08, -0.07),
            boundaries=OPEN,
            sources=(AirSource(kind="fan", center=(0, 0, 0), radius=0.01, speed=1),),
        )
    with pytest.raises(ValueError, match="outside"):
        AeroOptions(
            resolution=(10, 8, 7),
            spacing=0.02,
            origin=(-0.1, -0.08, -0.07),
            boundaries=OPEN,
            sources=(AirSource(kind="fan", center=(1.0, 0, 0), radius=0.04, speed=1),),
        )


@pytest.mark.parametrize("case", ["tunnel", "fan", "jet", "suction"])
def test_open_flow_recording(case):
    from examples.recipes.physics._open_flow_video import frames
    from examples.recipes.physics.aero_open_flow import simulate

    data = simulate(case, 2, "cpu")
    assert data["air"].shape == (2, 2, 64, 32)
    assert next(frames(data, case)).size == (1920, 1080)
