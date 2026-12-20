"""The garment optimizer owns its graph and history independently of the contact backend."""

import numpy as np
import pytest
import torch

from eden.engine.solvers.nedo.network import NetworkTopology
from eden.engine.solvers.nedo.network.garment import LearnedOptimizer, MeshGraph


def test_garment_graph_matches_network_topology():
    # The last vertex has only its self-loop. Stable neighbor order matters to reductions.
    edges = torch.tensor([[2, 1], [0, 1], [2, 0]], dtype=torch.int32)
    graph = MeshGraph.build(edges, 4)
    reference = NetworkTopology.from_pairs(edges.numpy(), 4, np.zeros(4, dtype=np.int32))
    np.testing.assert_array_equal(graph.neighbors.numpy(), reference.source)
    np.testing.assert_array_equal(graph.row_ptr.numpy(), reference.row_ptr)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="The fused garment optimizer runs on CUDA.")
def test_garment_optimizer_uses_bound_graph():
    pytest.importorskip("triton")
    from eden.engine.solvers.nedo.network.garment_triton import FusedOptimizer

    model = LearnedOptimizer().cuda().eval()
    graph = MeshGraph.build(torch.tensor([[0, 1], [1, 2]], device="cuda"), 3)
    optimizer = FusedOptimizer(model, graph)
    gradient = torch.ones((1, 3, 3), device="cuda")
    initial = model.initial_history(gradient)
    pinned = torch.tensor([False, True, False], device="cuda")
    update, history = optimizer(gradient=gradient, history=initial, pinned=pinned)
    torch.testing.assert_close(history.last_gradient, gradient.masked_fill(pinned[None, :, None], 0))
    # The untrained direction head starts at zero and the scale bias preserves the initial scale.
    torch.testing.assert_close(update, torch.zeros_like(gradient))
    torch.testing.assert_close(history.last_update, update)
    torch.testing.assert_close(history.log_scale, initial.log_scale)
