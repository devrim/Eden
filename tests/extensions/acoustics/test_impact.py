"""Mechanical checks on the two-sided resonator and the nonlinear stick load."""

import numpy as np
import pytest

from eden.extensions.acoustics import Cavity, drumhead, mesh_plate, render_body, solve_modes, strike


def test_shared_air_splits_identical_heads():
    head = drumhead(rings=6)
    dry = solve_modes(head)
    modes = solve_modes(head, Cavity(0.015, 0), rear=head, depth=0.18)
    # Equal and opposite outward motions conserve volume. The other
    # breathing mode doubles the stiffness contribution from the air.
    assert modes.frequency[0] == pytest.approx(dry.frequency[0])
    assert abs(modes.pressure[0]) < 1e-6
    np.testing.assert_allclose(modes.vectors[:, 0], -modes.rear.vectors[:, 0], atol=1e-8)
    expected = solve_modes(head, Cavity(0.0075, 0))
    assert np.min(abs(modes.frequency - expected.frequency[0])) < 1e-6
    m = head.mass
    gram = modes.vectors.T @ m @ modes.vectors + modes.rear.vectors.T @ m @ modes.rear.vectors
    np.testing.assert_allclose(gram, np.eye(len(gram)), atol=1e-9)


def test_strike_rebound_and_work():
    modes = solve_modes(drumhead(rings=7), Cavity(0.013, 0), rear=drumhead(rings=7, tension=1700), depth=0.15)
    p = [0.05, 0.0]
    hit = strike(modes, p, 3200, height=0.01)
    assert not hit.force[:479].any()
    assert hit.force.min() < -1 and hit.force.max() == 0
    assert 0 < hit.velocity[-1] < 1
    assert hit.force[-1] == 0
    np.testing.assert_allclose(hit.velocity, -1 - np.cumsum(hit.force) / (0.004 * 48000), atol=1e-11)
    # Work in excess of tip kinetic energy and stored Hertz energy must
    # have been dissipated by the rate-dependent contact term.
    work = np.cumsum(hit.force * np.diff(hit.head, prepend=0))
    energy = 0.002 * hit.velocity**2 + work + 0.4 * 4e6 * np.maximum(hit.head - hit.height, 0) ** 2.5
    assert np.diff(energy).max() < 1.0e-12 and energy[-1] < 0.002
    replay = render_body(modes, [p], hit.force[:, None])
    np.testing.assert_allclose(replay.coordinates @ modes.at([p])[0], hit.head, atol=1e-11)
    assert abs(replay.coordinates @ modes.rear.at([[0, 0]])[0]).max() > 1e-5
    assert np.isfinite(replay.stereo).all() and abs(replay.stereo).max() > 0
    fast = strike(modes, p, 3200, height=0.01, speed=2.0)
    assert not np.isclose(fast.force.min(), 2 * hit.force.min(), rtol=0.01)


def test_invalid_strike_and_cavity():
    head = drumhead(rings=4)
    with pytest.raises(ValueError, match="sealed"):
        solve_modes(head, Cavity(), rear=head, depth=0.12)
    with pytest.raises(ValueError, match="separation"):
        solve_modes(head, Cavity(port_area=0), rear=head)
    with pytest.raises(ValueError, match="mass"):
        strike(solve_modes(head), [0, 0], 100, mass=0)


def test_plate_soundhole_and_clamped_rim():
    rim = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    hole = 0.25 * rim
    plate = mesh_plate(np.empty((0, 2)), rim, rigidity=2.0, areal_density=1.0, hole=hole)
    assert plate.weights.sum() == pytest.approx(3.75)
    np.testing.assert_allclose(plate.at(rim), 0, atol=1e-10)
    np.testing.assert_allclose(plate.at(hole), np.eye(4), atol=1e-10)
    assert solve_modes(plate).frequency.min() > 0
    with pytest.raises(ValueError, match="outside"):
        plate.at([[0, 0]])


def test_animated_drum_asset(tmp_path):
    import json
    import struct

    from examples.recipes.physics.instruments import assets, percussion

    scene, modes, data = percussion(True)
    response = render_body(modes, data["points"], data["force"])
    indices = np.arange(0, len(data["force"]), 960)
    path = tmp_path / "instrument.glb"
    assets.export(scene, modes, dict(**data, indices=indices, q=response.coordinates[indices]), path)
    contents = path.read_bytes()
    assert contents[:4] == b"glTF"
    size = struct.unpack_from("<I", contents, 12)[0]
    gltf = json.loads(contents[20 : 20 + size])
    animation = gltf["animations"][0]
    targets = {gltf["nodes"][c["target"]["node"]]["name"]: c["target"]["path"] for c in animation["channels"]}
    assert targets == {"stick": "translation", "batter": "weights", "resonant": "weights"}
    for sampler in animation["samplers"]:
        assert gltf["accessors"][sampler["input"]]["count"] == len(indices)
        values = gltf["accessors"][sampler["output"]]
        assert np.any(np.array(values["max"]) > np.array(values["min"]))
