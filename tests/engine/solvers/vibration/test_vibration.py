"""Physical and signal checks for the independently stepped vibration solver."""

import wave

import numpy as np
import pytest
import torch

from eden.engine.solvers.vibration import SAMPLE_RATE, String, VibrationSolver
from eden.extensions.acoustics import render_bridge, write_wav
from examples.recipes.physics.vibration import ARM, BLOCK, simulate

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton CUDA backend")


@pytest.mark.parametrize("kwargs", [{"pitch": 0}, {"linear_density": -1}, {"rigidity": float("nan")}, {"loss": -1}])
def test_invalid_string(kwargs):
    with pytest.raises(ValueError):
        String(**{"pitch": 220, **kwargs})


def test_validation():
    with pytest.raises(ValueError, match="oversample"):
        VibrationSolver([String(2000)], device="cpu", oversample=1)
    solver = VibrationSolver([String(220)], device="cpu")
    with pytest.raises(ValueError, match="radius"):
        solver.advance(1, start=[[0, 0, 0]])
    with pytest.raises(ValueError, match="fraction"):
        solver.pluck(0, fraction=1.0)


def test_pinned_endpoints_and_force():
    s = String(220)
    solver = VibrationSolver([s, s], device="cpu", batch=2, oversample=1)
    solver.pluck(1, fraction=0.25, displacement=(0.002, 0.001), envs=[0])
    force = solver.advance(20)
    expected = s.tension * np.array([0.002, 0.001]) / (s.length * 0.25)
    np.testing.assert_allclose(force[0, 0, 1].numpy(), expected, rtol=1e-5)
    assert not solver.state[..., [0, -1]].any()
    assert not force[1].any() and not force[:, :, 0].any()
    old = solver.state[0].clone()
    solver.reset([1])
    torch.testing.assert_close(solver.state[0], old)
    solver.reset()
    assert not solver.advance(4).any()


def test_contact_transfer_and_miss():
    solver = VibrationSolver([String(220)], device="cpu", batch=2)
    start = [[0.14, -0.007, 0.004], [0.14, -0.007, 0.03]]
    end = [[0.14, -0.003, 0.004], [0.14, -0.003, 0.03]]
    force = solver.advance(96, start=start, end=end, radius=0.009)
    assert force[0].abs().max() > 0.01 and not force[1].any()
    assert not force[0, 0].any()  # the wave must travel from the contact to the anchor


@cuda
def test_cuda_matches_cpu():
    def run(device):
        solver = VibrationSolver([String(220), String(330, (0, 0.04, 0))], device=device, batch=2, intervals=50)
        solver.pluck(1, envs=[1])
        force = solver.advance(96, start=[[0.14, -0.009, 0.004]] * 2, end=[[0.14, -0.005, 0.004]] * 2, radius=0.009)
        return force.cpu(), solver.state.cpu()

    expected, reference = run("cpu")
    actual, state = run("cuda")
    torch.testing.assert_close(actual, expected, atol=2e-4, rtol=1e-3)
    torch.testing.assert_close(state, reference, atol=5e-4, rtol=1e-3)


@cuda
def test_pitch_loss_and_block_continuity():
    solver = VibrationSolver([String(220), String(330)], device="cuda", batch=2)
    solver.pluck(0)
    solver.pluck(1)
    first = solver.advance(BLOCK)
    solver.reset([1])
    second = solver.advance(BLOCK)
    assert not second[1].any()
    solver.reset()
    solver.pluck(0)
    solver.pluck(1)
    force = solver.advance(SAMPLE_RATE)[0]
    torch.testing.assert_close(force[: BLOCK * 2], torch.cat((first[0], second[0])), atol=1e-4, rtol=1e-4)
    f = force[:, :, 1].cpu().numpy()
    np.testing.assert_allclose(np.abs(np.fft.rfft(f, axis=0)).argmax(0), [220, 330], atol=1)
    assert np.linalg.norm(f[-4800:]) < 0.4 * np.linalg.norm(f[:4800])


def test_stereo_and_pcm(tmp_path):
    force = np.zeros((4800, 2, 2))
    assert not render_bridge(force).any()
    force[50, 0, 1] = 1
    sound = render_bridge(force)
    assert not sound[:50].any()
    assert np.linalg.norm(sound[:, 0]) > np.linalg.norm(sound[:, 1])
    np.testing.assert_allclose(render_bridge(force * 2), 2 * sound)
    path = tmp_path / "pluck.wav"
    write_wav(path, sound)
    with wave.open(str(path), "rb") as f:
        assert (f.getframerate(), f.getnchannels(), f.getnframes()) == (48000, 2, len(force))
        samples = np.frombuffer(f.readframes(len(force)), dtype="<i2")
        assert 26000 < np.max(abs(samples)) < 30000
    with pytest.raises(ValueError, match="finite"):
        render_bridge(force * np.nan)


@cuda
@pytest.mark.parametrize("case", ["pick", "harp"])
def test_genesis_pick(case):
    data = simulate(case, 300, "cuda")
    assert data["tip"][:, 1].min() < -0.03 and data["tip"][:, 1].max() > 0.01
    assert not data["force"][: BLOCK * 50].any()
    assert abs(data["force"][:, 0]).max() > 0.01
    if case == "harp":
        np.testing.assert_allclose(np.linalg.norm(data["tip"] - data["pivot"], axis=1), ARM, atol=1e-6)
        assert not data["force"][:, 2:].any()


@cuda
def test_selected_notes_only():
    data = simulate("harp", 500, "cuda", ["E4", "A3"])
    peaks = np.abs(data["force"]).max(axis=2)
    np.testing.assert_array_equal(np.flatnonzero(peaks.max(0) > 0.001), [1, 4])
    assert np.argmax(peaks[:, 4] > 0.001) < SAMPLE_RATE // 2 < np.argmax(peaks[:, 1] > 0.001)
    assert not peaks[:, [0, 2, 3, 5, 6, 7]].any()
