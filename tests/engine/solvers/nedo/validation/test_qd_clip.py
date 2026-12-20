"""CPU arithmetic checks for the isolated CUDA block experiments."""

import eden  # isort: skip
import genesis as gs
import pytest
import torch

from eden.engine.solvers.nedo.collision.qd_clip import clip


@pytest.fixture(scope="module", autouse=True)
def cpu():
    gs.destroy()
    gs.init(backend=gs.cpu, precision="32", seed=0, logging_level="warning", theme="raw")
    yield
    gs.destroy()
    eden.init(debug=True)


def test_clip_crossing_vertex_keeps_stationary_face():
    x = torch.tensor([[0.25, 0.25, 0.1], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    d = torch.zeros_like(x)
    d[0, 2] = -0.2
    face = torch.tensor([[1, 2, 3]], dtype=torch.int32)
    edge = torch.tensor([[1, 2]], dtype=torch.int32)
    ids = torch.zeros(1, dtype=torch.int32)
    stats = torch.zeros(12, dtype=torch.int32)
    stats[9] = 1
    fractions = torch.ones(4)
    result = fractions.view(torch.int32)
    clip(32, x, d, face, edge, ids, ids, ids, ids, stats, ids, ids, 32, 1.0, result)
    assert 0.45 < fractions[0] < 0.5
    torch.testing.assert_close(fractions[1:], torch.ones(3))


@pytest.mark.parametrize("vt_count", [0, 1])
def test_clips_crossing_edges_after_partial_vertex_warp(vt_count):
    x = torch.tensor([[-1.0, 0.0, 0.1], [1.0, 0.0, 0.1], [0.0, -1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    d = torch.zeros_like(x)
    d[:2, 2] = -0.2
    faces = torch.tensor([[0, 1, 2]], dtype=torch.int32)
    edges = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32)
    ids = torch.zeros(1, dtype=torch.int32)
    stats = torch.zeros(12, dtype=torch.int32)
    stats[9], stats[10] = vt_count, 1
    fractions = torch.ones(5)
    fractions[0] = 0.25
    clip(32, x, d, faces, edges, ids + 4, ids, ids, ids + 1, stats, ids, ids, 32, 1.0, fractions.view(torch.int32))
    assert fractions[0] == 0.25
    assert 0.45 < fractions[1] < 0.5
    torch.testing.assert_close(fractions[2:], torch.ones(3))
