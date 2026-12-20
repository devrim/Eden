"""Analytical references and signal checks for linear surface radiation."""

import numpy as np
import pytest

from eden.extensions.acoustics import Cavity, drumhead, render_body, solve_modes, soundboard


def test_clamped_plate():
    # Classical clamped isotropic square plate, omega a² sqrt(rho h / D).
    young, nu, h, rho = 3e9, 0.3, 0.006, 600
    s = soundboard(
        width=1.0,
        height=1.0,
        nx=6,
        ny=6,
        young_x=young,
        young_y=young,
        poisson=nu,
        shear=young / (2 * (1 + nu)),
        thickness=h,
        density=rho,
    )
    modes = solve_modes(s, count=6)
    rigidity = young * h**3 / (12 * (1 - nu**2))
    assert 2 * np.pi * modes.frequency[0] * np.sqrt(rho * h / rigidity) == pytest.approx(35.99, rel=0.001)
    np.testing.assert_allclose(modes.vectors.T @ s.mass @ modes.vectors, np.eye(6), atol=1e-10)
    assert not s.at([[0.5, 0.1], [0, -0.5]]).any()


def test_membrane_bessel_modes_and_strike_position():
    s = drumhead()
    modes = solve_modes(s, count=3)
    reference = np.array([2.404826, 3.831706, 3.831706]) * np.sqrt(2400 / 0.35) / (2 * np.pi * 0.165)
    np.testing.assert_allclose(modes.frequency, reference, rtol=0.005)
    center, side = modes.at([[0, 0], [0.1, 0]])
    assert np.linalg.norm(center[1:]) < 1e-8
    assert np.linalg.norm(side[1:]) > 1
    np.testing.assert_allclose(solve_modes(drumhead(tension=9600), count=3).frequency, 2 * modes.frequency)


def test_air_compliance_and_port_inertia():
    s = drumhead(rings=6)
    dry = solve_modes(s)
    sealed = solve_modes(s, Cavity(port_area=0))
    c = Cavity()
    vented = solve_modes(s, c)
    helmholtz = 343 / (2 * np.pi) * np.sqrt(c.port_area / (c.volume * c.neck_length))
    assert vented.frequency[0] < helmholtz < dry.frequency[0] < sealed.frequency[0] < vented.frequency[1]
    assert sealed.frequency[1] == pytest.approx(dry.frequency[1])
    assert not sealed.port_volume.any()
    # Port air mass times acceleration equals integrated gauge pressure.
    np.testing.assert_allclose(
        vented.pressure,
        -1.2 * c.neck_length * (2 * np.pi * vented.frequency) ** 2 * vented.port_volume / c.port_area,
        atol=1e-6,
    )
    assert solve_modes(s, Cavity(volume=0.048)).frequency[0] < vented.frequency[0]


def test_held_load_matches_step_response():
    modes = solve_modes(soundboard(nx=4, ny=4), count=1)
    points = [[0.0, 0.0]]
    response = render_body(modes, points, np.ones((1024, 1)), damping=0.1)
    t = np.arange(1, 1025) / 48000
    w = 2 * np.pi * modes.frequency[0]
    wd = w * np.sqrt(0.99)
    expected = 1 - np.exp(-0.1 * w * t) * (np.cos(wd * t) + 0.1 * w / wd * np.sin(wd * t))
    np.testing.assert_allclose(response.coordinates[:, 0], modes.at(points)[0, 0] * expected / w**2, rtol=1e-8)
    assert not response.internal.any()


def test_causality_symmetry_and_superposition():
    modes = solve_modes(drumhead(rings=6), Cavity(), count=16)
    f = np.zeros((3000, 1))
    f[:72, 0] = np.sin(np.arange(72) * np.pi / 72)
    result = render_body(modes, [[0, 0]], f)
    assert not result.stereo[:97].any()
    assert abs(result.stereo).max() > 0 and abs(result.internal).max() > 0
    np.testing.assert_allclose(result.stereo[:, 0], result.stereo[:, 1], atol=1e-8)
    zero = render_body(modes, [[0, 0], [0, 0]], np.hstack([f, -f]))
    assert not zero.stereo.any() and not zero.internal.any()


def test_invalid_inputs():
    with pytest.raises(ValueError, match="volume"):
        Cavity(volume=0)
    with pytest.raises(ValueError, match="tension"):
        drumhead(tension=-1)
    with pytest.raises(ValueError, match="outside"):
        drumhead().at([[0.2, 0]])
    modes = solve_modes(soundboard(nx=3, ny=3))
    with pytest.raises(ValueError, match="outside"):
        modes.at([[1.0, 0.0]])
    with pytest.raises(ValueError, match="force"):
        render_body(modes, [[0, 0]], [[np.nan]])
