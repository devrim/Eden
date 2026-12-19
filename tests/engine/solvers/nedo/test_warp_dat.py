"""Checks for the optional Eden garment CUDA backend."""

from types import SimpleNamespace

import pytest
import torch


def test_overflow_latches_across_steps():
    wp = pytest.importorskip("warp")
    from eden.engine.solvers.nedo.warp_garment import _begin, _snapshot

    status = wp.zeros(8, dtype=wp.int32, device="cpu")
    x = wp.ones(2, dtype=wp.vec3, device="cpu")
    reference = wp.zeros_like(x)
    histogram = wp.ones(40, dtype=wp.int32, device="cpu")
    cursors = wp.zeros(32, dtype=wp.int32, device="cpu")
    ends = wp.zeros_like(cursors)
    for counts, expected in (
        ([8, 8, 6, 6], [8, 6, 0]),
        ([9, 9, 6, 6], [0, 0, 1]),
        ([8, 8, 6, 10], [0, 0, 1]),
        ([1, 1, 2, 2], [1, 2, 1]),
    ):
        summary = wp.array(counts, dtype=wp.int64, device="cpu")
        wp.launch(_begin, 1, inputs=[status, 5], device="cpu")
        wp.launch(
            _snapshot, 2, inputs=[x, reference, summary, 8, 8, 9, 9, status, histogram, cursors, ends], device="cpu"
        )
        assert ends.numpy().tolist() == list(range(1, 17)) * 2
        assert cursors.numpy().tolist() == list(range(16)) * 2
        assert (reference.numpy() == x.numpy()).all()
        assert status.numpy()[4:7].tolist() == expected


@pytest.mark.skipif(not torch.cuda.is_available(), reason="DAT uses native CUDA half2 ballot kernels")
def test_warp_dat_matches_unfused():
    wp = pytest.importorskip("warp")
    from eden.engine.solvers.nedo._warp.collision.dat import DAT
    from eden.engine.solvers.nedo._warp.state import ContactPairs, ContactSnapshot
    from eden.engine.solvers.nedo._warp.warp_utils import stream_from_torch
    from eden.engine.solvers.nedo.collision.warp_dat import GarmentDAT

    def ids(values):
        return torch.tensor(values, device="cuda", dtype=torch.int32)

    x = torch.tensor(
        [[-1, -1, 0], [1, -1, 0], [0, 1, 0], [0, 0, 0.001], [0, -2, 0.001], [0, 2, 0.001]],
        device="cuda",
        dtype=torch.float32,
    )
    model = SimpleNamespace(rest=x, faces=ids([[0, 1, 2]]), edges=ids([[0, 1], [4, 5]]))
    pairs = ContactPairs(ids([3] * 257), ids([0] * 257), ids([0] * 257), ids([1] * 257), ids([257] * 32), 0.02)
    snapshot = ContactSnapshot(x.clone(), pairs)
    baseline = DAT(model)
    fused = GarmentDAT(DAT(model), pairs)
    proposed = x.clone()
    proposed[3:, 2] = -0.003
    with wp.ScopedStream(stream_from_torch(torch.cuda.current_stream())):
        for counts in ([257, 257], [1, 0], [0, 33], [0, 0]):
            sizes = ids(counts)
            expected = baseline.project(snapshot, proposed, x, pair_counts=sizes)
            actual = fused.project(snapshot, proposed, x, pair_counts=sizes)
            torch.testing.assert_close(actual.positions, expected.positions, atol=1e-7, rtol=0)
            torch.testing.assert_close(actual.needs_refresh, expected.needs_refresh)
            if any(counts):
                assert not torch.equal(actual.positions, proposed)
