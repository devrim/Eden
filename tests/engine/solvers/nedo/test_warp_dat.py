"""Checks for the optional Eden garment CUDA backend."""

from types import SimpleNamespace

import eden  # isort: skip
import genesis as gs
import pytest
import torch


@pytest.fixture
def runtime(request):
    gs.destroy()
    backend = request.param
    gs.init(backend=backend, precision="32", seed=0, logging_level="warning", theme="raw")
    yield
    gs.destroy()
    eden.init(debug=True)


@pytest.mark.parametrize("runtime", [gs.cpu], indirect=True)
def test_overflow_latches_across_steps(runtime):
    wp = pytest.importorskip("warp")
    from eden.engine.solvers.nedo._warp.solver.recorded import _begin
    from eden.engine.solvers.nedo.garment_kernels import snapshot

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
        snapshot(
            2,
            *(wp.to_torch(t) for t in (x, reference, summary)),
            8,
            8,
            9,
            9,
            *(wp.to_torch(t) for t in (status, histogram, cursors, ends)),
        )
        assert ends.numpy().tolist() == list(range(1, 17)) * 2
        assert cursors.numpy().tolist() == list(range(16)) * 2
        assert (reference.numpy() == x.numpy()).all()
        assert status.numpy()[4:7].tolist() == expected


@pytest.mark.skipif(not torch.cuda.is_available(), reason="DAT uses native CUDA half2 ballot kernels")
@pytest.mark.parametrize("runtime", [gs.cuda], indirect=True)
def test_warp_dat_matches_unfused(runtime):
    wp = pytest.importorskip("warp")
    from eden.engine.solvers.nedo._warp.collision.dat import DATWorkspace
    from eden.engine.solvers.nedo._warp.state import ContactPairs, ContactSnapshot
    from eden.engine.solvers.nedo._warp.warp_utils import stream_from_torch
    from eden.engine.solvers.nedo.collision.warp_dat import GarmentDAT
    from tests.engine.solvers.nedo.validation.unfused_contacts import UnfusedDAT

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
    baseline = UnfusedDAT(DATWorkspace(model), pairs)
    fused = GarmentDAT(DATWorkspace(model), pairs)
    proposed = x.clone()
    proposed[3:, 2] = -0.003
    with wp.ScopedStream(stream_from_torch(torch.cuda.current_stream())):
        for counts in ([257, 257], [1, 0], [0, 33], [0, 0]):
            sizes = ids(counts)
            expected = baseline.project(snapshot, proposed, x, pair_counts=sizes)
            actual = fused.project(snapshot, proposed, x, pair_counts=sizes)
            torch.testing.assert_close(actual.positions, expected.positions, atol=1e-7, rtol=0)
            torch.testing.assert_close(actual.needs_refresh, expected.needs_refresh)
            # Both schedules share clipping. Check the pre-cleanup projection
            # independently for mixed, VT-only, EE-only and empty contact sets.
            reference = proposed.clone()
            if counts[0]:
                reference[3, 2] = 0.00019335
            if counts[1]:
                reference[4:, 2] = 0.00019335
            torch.testing.assert_close(actual.positions, reference, atol=1e-7, rtol=0)
            assert actual.needs_refresh.item() == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Scatter requires CUDA block synchronization")
@pytest.mark.parametrize("runtime", [gs.cuda], indirect=True)
@pytest.mark.parametrize("use_status,remap", [(0, 0), (1, 0), (1, 1)])
def test_bucket_scatter_preserves_pairs(runtime, use_status, remap):
    pytest.importorskip("warp")
    from eden.engine.solvers.nedo.garment_compat import launch_qd
    from eden.engine.solvers.nedo.garment_kernels import scatter

    # Two full blocks and a tail, with interleaved distance buckets.
    n = 531
    src = torch.arange(n, dtype=torch.int32, device="cuda")
    bucket = src % 16
    dst = ((bucket << 28) | (src + 1)).int()
    starts = torch.bincount(bucket, minlength=16).cumsum(0).int()
    cursor = starts.roll(1).repeat(2)
    cursor[0] = cursor[16] = 0
    status = torch.zeros(8, dtype=torch.int32, device="cuda")
    if use_status:
        status[4:6] = n
    explicit = 0 if use_status else n
    outputs = [torch.full_like(src, -1) for _ in range(4)]
    surface = src + 1000
    launch_qd(
        scatter, 512, [use_status, status, explicit, explicit, cursor, src, dst, src, dst, *outputs, surface, remap]
    )
    torch.testing.assert_close(cursor, starts.repeat(2))
    for i in (0, 2):
        ids = outputs[i] - (1000 if remap and i == 0 else 0)
        torch.testing.assert_close(ids.sort().values, src)
        torch.testing.assert_close(ids % 16, bucket.sort().values)
        torch.testing.assert_close(outputs[i + 1], ids + 1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="External capture requires CUDA")
@pytest.mark.parametrize("runtime", [gs.cuda], indirect=True)
def test_graph_replay_preserves_bound_arguments(runtime):
    pytest.importorskip("warp")
    from eden.engine.solvers.nedo.garment_compat import capture_bindings, launch_qd
    from eden.engine.solvers.nedo.garment_kernels import spring

    x = torch.ones(4, 3, device="cuda")
    target = torch.zeros_like(x)
    first, second = torch.empty_like(x), torch.empty_like(x)

    def compute():
        for out, k in ((first, 2.0), (second, 3.0)):
            launch_qd(spring, len(x), [x, target, out, 0, k])

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        compute()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with capture_bindings() as bindings, torch.cuda.graph(graph, stream=stream):
        compute()
    # Each launch must retain its own scalar and output after capture ends.
    # Only tensor contents should change when the graph is replayed.
    for value in (5.0, -1.0):
        x.fill_(value)
        graph.replay()
        torch.testing.assert_close(first, 2.0 * x)
        torch.testing.assert_close(second, 3.0 * x)
    del graph, bindings


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Shared garment gradients require CUDA.")
@pytest.mark.parametrize("runtime", [gs.cuda], indirect=True)
def test_shared_garment_gradients(runtime):
    """Many rows target each vertex. Every contribution is exactly representable in FP32."""
    from eden.engine.solvers.nedo.garment_kernels import elastic, stitch

    n = 4096
    x = torch.tensor([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 1.0, 0.0]], device="cuda")
    faces = torch.tensor([[0, 1, 2]], dtype=torch.int32, device="cuda").repeat(n, 1)
    dm = torch.eye(2, device="cuda").repeat(n, 1, 1)
    area = torch.ones(n, device="cuda")
    hinges = faces.new_empty((0, 4))
    grad = torch.zeros_like(x)
    # F = diag(2, 1), mu = bulk = 1, so the determinant term vanishes.
    elastic(n, x, faces, dm, area, hinges, area[:0], 1.0, 1.0, 0.0, grad)
    torch.testing.assert_close(grad, n * x.new_tensor([[-2, -1, 0], [2, 0, 0], [0, 1, 0]]), rtol=0, atol=0)

    grad.zero_()
    stitch(n, x, faces.long(), area * 0.5, 2.0, faces.new_empty(0, dtype=torch.long), x[:0], 0.0, area[:0], grad)
    torch.testing.assert_close(grad, n * x.new_tensor([[-2, -1, 0], [1, 0.5, 0], [1, 0.5, 0]]), rtol=0, atol=0)
