"""Mesh-region selection, physical normalization and native Genesis impulse checks."""

import numpy as np
import pytest
import torch
import trimesh as tm
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals

from eden.extensions.acoustics import Asset, Region
from examples.recipes.physics.vibrating_asset import load, make_asset, simulate


def test_transformed_instances_and_filters(tmp_path):
    base = tm.creation.icosphere(subdivisions=2)
    base.visual = TextureVisuals(material=PBRMaterial(name="Brass"))
    scene = tm.Scene()
    scene.add_geometry(base, geom_name="metal", node_name="bell_A")
    scene.graph.update(frame_to="bell_B", geometry="metal", matrix=tm.transformations.translation_matrix([3, 0, 0]))
    path = tmp_path / "pair.glb"
    scene.export(str(path))
    asset = Asset(path, scale=0.1)
    regions = asset.select(Region(node="bell_*", material="Brass", tension=100.0, count=6))
    assert len(regions) == 2
    for patch in regions:
        expected = 0.3 if patch.name == "bell_B" else 0.0
        assert patch.mesh.centroid[0] == pytest.approx(expected, abs=1e-7)
        np.testing.assert_allclose(patch.vectors.T @ (patch.mass[:, None] * patch.vectors), np.eye(6), atol=1e-8)
    with pytest.raises(ValueError, match="No triangles"):
        asset.select(Region(node="bell_*", material="Plastic", rigidity=1.0))


def test_masks_pins_and_scaling(tmp_path):
    path = tmp_path / "plate.glb"
    make_asset("plate", path)
    asset, plate = load("plate", path)
    part = asset.parts["panel"]
    right = part.vertices[:, 0] >= 0
    mask = right[part.faces].all(1)
    specs = [dict(vertices=right), dict(faces=mask), dict(bounds=((0.0, -0.2, -0.01), (0.3, 0.2, 0.01)))]
    for selector in specs:
        (patch,) = asset.select(Region("panel", rigidity=64.0, density=5.0, **selector))
        np.testing.assert_array_equal(patch.face_ids, np.flatnonzero(mask))
        moving = patch.deform(part.vertices, np.ones_like(patch.frequency))
        np.testing.assert_array_equal(moving[~right], part.vertices[~right])
        assert np.any(moving[right] != part.vertices[right])
    (pinned,) = asset.select(Region("panel", tension=100.0, pins=~right))
    assert not pinned.vectors[pinned.weld[~right[pinned.indices]]].any()
    (dense,) = asset.select(Region("panel", rigidity=64.0, density=20.0))
    np.testing.assert_allclose(plate.frequency[:5], 2 * dense.frequency[:5], rtol=1.0e-6)
    with pytest.raises(ValueError, match="mask"):
        asset.select(Region("panel", tension=1.0, faces=np.array([True])))


def test_projection_and_audio_delay(tmp_path):
    path = tmp_path / "drum.glb"
    make_asset("drum", path)
    _, p = load("drum", path)
    assert p.frequency[0] == pytest.approx(192.0, rel=0.01)
    near, n, w = p.project([0.0, 0.0, 0.1])
    np.testing.assert_allclose(near, 0.0, atol=1.0e-9)
    np.testing.assert_allclose(n, [0.0, 0.0, 1.0])
    impulse = np.zeros((500, len(w)))
    impulse[0] = w
    sound = p.listen(impulse)
    assert not sound[:80].any() and abs(sound).max() > 0
    np.testing.assert_allclose(p.listen(-impulse), -sound)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Native Genesis GPU regression")
@pytest.mark.parametrize("case", ["plate", "drum", "gong"])
def test_native_impact_and_idle_environment(case, tmp_path):
    path = tmp_path / f"{case}.glb"
    make_asset(case, path)
    _, patch = load(case, path)
    data = simulate(case, patch, 530, batch=2)
    f = data["force"]
    assert not f[:6000].any() and f.min() < -0.1
    assert np.isfinite(data["q"]).all() and abs(data["stereo"]).max() > 0
    body, ball = data["velocity"][-1]
    assert body < 0 and ball > -0.62
    assert np.linalg.norm(data["poses"][-1, :, :3] - np.eye(3)) > 1e-5
    if case == "gong":
        # A sloping surface sends the tip sideways.
        assert np.linalg.norm(data["centers"][-1, :2] - data["centers"][0, :2]) > 0.005
    if case == "drum":
        mass = 850.0 * 4 * np.pi * 0.017**3 / 3
        assert ball > 0
        assert mass * (ball + 0.62) == pytest.approx(-f.sum() / 48000, rel=0.01)
        assert 0.7 * body == pytest.approx(f.sum() / 48000, rel=0.01)
