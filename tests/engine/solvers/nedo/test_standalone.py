"""Standalone NeDO inference, asset import, constraints and rollout tests on CPU."""

import os
from pathlib import Path

import genesis as gs
import numpy as np
import pytest
import torch
import trimesh
import yaml

import eden as en
from eden.engine.solvers.nedo import ClothMesh, NedoMesh
from eden.engine.solvers.nedo.checkpoint import expected_state_shapes, load_standalone_checkpoint
from eden.engine.solvers.nedo.collision.animated import AnimatedContact
from eden.engine.solvers.nedo.constraints import GarmentConstraints
from eden.engine.solvers.nedo.model import build_model
from eden.engine.solvers.nedo.network import NedoNetwork, NetworkTopology
from eden.engine.solvers.nedo.standalone import _align, _trajectory, load_example, rollout
from tests.engine.solvers.nedo.test_network import run_quadrants, torch_forward
from tests.engine.solvers.nedo.test_optimizer import vectors


@pytest.fixture(scope="module", autouse=True)
def cpu():
    gs.destroy()
    gs.init(backend=gs.cpu, precision="32", seed=0, logging_level="warning", theme="raw")
    yield
    gs.destroy()
    en.init(debug=True)


@pytest.fixture
def weights(tmp_path):
    config = {"width": 96, "depth": 1, "initial_scale": 1.0e-4}
    shapes = expected_state_shapes(dict(config, input_size=9, vector_size=3, scale_size=3))
    rng = torch.Generator().manual_seed(123)
    state = {k: torch.randn(shape, generator=rng) * 0.1 for k, shape in shapes.items()}
    path = tmp_path / "model.pt"
    torch.save({"config": {"network": config}, "network": state}, path)
    return path


def test_axis_scales_and_lower_bound(weights):
    checkpoint = load_standalone_checkpoint(weights)
    graph = NetworkTopology(np.roll(np.arange(7), 1), np.arange(8), np.zeros(7, dtype=int))
    network = NedoNetwork(checkpoint, graph, 1)
    inputs = torch.linspace(-2, 2, 63).reshape(7, 9)
    scales = torch.tensor([[-4.0, -7.0, -25.0]])
    d, s = run_quadrants(network, inputs[:, None], scales[:, None])
    direction, expected = torch_forward(checkpoint, graph, inputs, scales)
    torch.testing.assert_close(d[:, 0], direction.float(), atol=2.0e-5, rtol=1.0e-5)
    torch.testing.assert_close(s[:, 0], expected.float().clamp_min(-20), atol=2.0e-5, rtol=1.0e-5)
    data = torch.load(weights, weights_only=True)
    data["network"]["scale_head.2.bias"] = torch.zeros(1)
    torch.save(data, weights)
    with pytest.raises(ValueError, match="scale_head"):
        load_standalone_checkpoint(weights)


def test_signed_contact_transports_friction():
    box = trimesh.creation.box()
    contact = AnimatedContact(box.vertices, box.faces, 3, "cpu")
    points = vectors(np.array([[0.501, 0, 0], [0.4, 0.02, 0], [0.51, 0, 0]])[:, None])
    out = vectors(np.zeros((3, 1, 3)))
    contact.query(points, vectors((box.vertices - [0, 0.1, 0])[:, None]), vectors(box.vertices[:, None]), 0.05)
    contact.evaluate(points, points, out, 0.002, 1000.0, 0.6, 0.0001)
    force = out.to_numpy()[:, 0]
    np.testing.assert_allclose(force[0], [0.5, 0.3, 0], atol=5.0e-5)
    assert force[1, 0] > 0
    np.testing.assert_array_equal(force[2], 0)


def test_seam_balance_and_attachment_frame():
    data = {
        "stitch_indices": np.array([[0, 1, 2]]),
        "stitch_ratio": np.array([0.25]),
        "cloth_vertex_ids": np.array([3]),
        "body_vertex_ids": np.array([[0, 1, 2]]),
        "barycentric": np.array([[0.25, 0.25, 0.5]]),
        "local_offset": np.array([[0.2, 0.1, 0.3]]),
    }
    constraints = GarmentConstraints(data, 4, 3, {"stitch_stiffness": 2.0, "attachment_stiffness": 1.0}, "cpu")
    pos = vectors(np.array([[1, 0, 0], [0, 0, 0], [0, 2, 0], [0, 0, 0]])[:, None])
    body = vectors(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]])[:, None])
    out = vectors(np.zeros((4, 1, 3)))
    constraints.apply(pos, body, out)
    np.testing.assert_allclose(
        out.to_numpy()[:, 0], [[-2, 1, 0], [1.5, -0.75, 0], [0.5, -0.25, 0], [0.45, 0.6, 0.3]], atol=1e-6
    )


def test_panel_fit_and_hold():
    rest = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]] * 2, dtype=float)
    start = rest.copy()
    start[:3] += 3
    start[3:] = start[3:, [1, 2, 0]] - 1
    np.testing.assert_allclose(_align(rest, start, np.repeat([0, 1], 3)), start, atol=1e-7)
    duration, sample = _trajectory(
        {"timestamps": np.array([5.0, 7.0]), "vertices": np.stack([rest, start])}, {"hold_seconds": 2}
    )
    assert duration == 4
    np.testing.assert_allclose(sample(1), (rest + start) / 2)
    np.testing.assert_allclose(sample(4), start)


def test_flat_bending_and_mesh_validation():
    rest = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
    faces = np.array([[0, 1, 2], [1, 0, 3]])
    mesh = ClothMesh(rest, faces, density=1, flat_bending_rest=True)
    np.testing.assert_array_equal(build_model([mesh]).edge_rest_angle, 0)
    assert np.any(build_model([ClothMesh(rest, faces, density=1)]).edge_rest_angle)
    with pytest.raises(gs.GenesisException, match="initial_positions"):
        NedoMesh(mesh=mesh, initial_positions=rest[:2])


def test_export_and_reset(tmp_path, weights):
    base = {
        "solver": {"iterations": 1, "query_radius": 0.02, "filter_rings": 2, "edge_eps": 1e-5},
        "material": {"density": 0.2, "friction": 0.6, "tri_ke": 10, "tri_ka": 20, "edge_ke": 0.001},
        "physics": {
            "dt": 0.01,
            "gravity": 9.81,
            "body_contact_radius": 0.002,
            "cloth_contact_radius": 0.002,
            "body_contact_stiffness": 1000,
            "cloth_contact_stiffness": 1000,
            "friction_eps": 0.01,
        },
    }
    (tmp_path / "base.yaml").write_text(yaml.safe_dump(base))
    plan = {
        "base_config": "base.yaml",
        "sequence": ".",
        "save_stride": 2,
        "body_motion": {"pair_contact_radius": 0.002, "pair_contact_stiffness": 1000.0},
    }
    path = tmp_path / "test.yaml"
    path.write_text(yaml.safe_dump(plan))
    box = trimesh.creation.box()
    np.savez(
        tmp_path / "body.npz",
        vertices=np.stack([box.vertices, box.vertices + [0, 0.01, 0]]),
        body_triangles=box.faces,
        timestamps=[1.0, 1.03],
    )
    rest = np.array([[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0]])
    initial = rest + [0, 0, 0.503]
    np.savez(
        tmp_path / "garment.npz",
        rest=rest,
        cloth_positions=initial,
        triangles=[[0, 1, 2]],
        component_id=[0, 0, 0],
        cloth_velocities=np.zeros_like(rest),
    )
    example = load_example(path)
    scene, entity, motion = example.build(weights)
    try:
        # The attempted sweep crosses the cloth but stays within the DAT displacement budget.
        motion.set_target(box.vertices + [0, 0, 0.007])
        scene.step(update_visualizer=False)
        scene.nedo_solver.check_errno()
        top = motion.body.pos.to_numpy()[box.vertices[:, 2] > 0, 0, 2]
        assert 0.5 < top.min() < entity.get_particles_pos()[0, 2].item() < 0.507
        scene.reset()
        np.testing.assert_allclose(entity.get_particles_pos().numpy(), initial)
        np.testing.assert_allclose(motion.body.pos.to_numpy()[:, 0], box.vertices)
    finally:
        scene.destroy()
    rollout(example, weights, tmp_path)
    with np.load(tmp_path / "rollout.npz") as data:
        np.testing.assert_array_equal(data["saved_steps"], [0, 2, 3])
        np.testing.assert_allclose(data["times"], [0, 0.02, 0.03])
        np.testing.assert_allclose(data["positions"][0], initial)
        np.testing.assert_allclose(data["body_positions"][-1], box.vertices + [0, 0.01, 0], atol=1e-6)


@pytest.mark.parametrize(
    "name",
    [
        "ballet",
        "basketball",
        "beam-mass-ratio",
        "beam-stiffness-ratio",
        "breakdancing",
        "franka",
        "jump",
        "kick",
        "rumba",
        "sphere",
        "squishy-ball",
        "teapot-flat",
        "teapot-random",
        "twist",
        "two-layers",
    ],
)
def test_real_example(name, tmp_path):
    root = os.getenv("NEDO_STANDALONE_ROOT")
    if not root:
        pytest.skip("Set NEDO_STANDALONE_ROOT to the standalone checkout with example assets alongside.")
    root = Path(root)
    example = load_example(root / "examples" / "configs" / f"{name}.yaml", os.getenv("NEDO_EXAMPLES"))
    rollout(example, root / "checkpoints" / "2026-12-08.pt", tmp_path, steps=1)
    with np.load(tmp_path / "rollout.npz") as data:
        assert data["positions"].shape == (2, len(data["component_id"]), 3)
        assert data["faces"].max() < data["positions"].shape[1]
        if len(data["body_faces"]):
            assert data["body_faces"].max() < data["body_positions"].shape[1]
