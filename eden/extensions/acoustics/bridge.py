"""A linear pickup and simple radiation filter, with no note triggers or oscillators."""

import wave

import numpy as np
from scipy.signal import butter, sosfilt

from eden.engine.solvers.vibration import SAMPLE_RATE


def render_bridge(force):
    """Return stereo samples from [time, string, Y/Z] bridge forces in N.

    The pickup favours Z. Constant-power pan follows string order. A high pass
    rejects DC and a low pass softens contact transients. Preserve the linear
    relative levels until export so silence and cancellation remain testable.
    """
    force = np.asarray(force, dtype=np.float64)
    if force.ndim != 3 or not force.size or force.shape[-1] != 2 or not np.isfinite(force).all():
        raise ValueError(f"Expected finite bridge forces [sample,string,2], got {force.shape}.")
    n = force.shape[1]
    angle = np.pi / 4 + np.linspace(-0.55, 0.55, n) if n > 1 else np.array([np.pi / 4])
    mix = (force @ np.array([0.35, 1.0])) @ np.stack([np.cos(angle), np.sin(angle)], axis=1)
    sos = butter(2, [35, 8500], btype="bandpass", fs=SAMPLE_RATE, output="sos")
    return sosfilt(sos, mix, axis=0)


def write_wav(path, samples):
    """Peak-normalize one stereo recording, fade its last 15 ms, and save 48 kHz PCM."""
    x = np.array(samples, dtype=np.float64, copy=True)
    if x.ndim != 2 or not x.size or x.shape[1] != 2 or not np.isfinite(x).all():
        raise ValueError(f"Expected finite stereo samples [time,2], got {x.shape}.")
    n = min(len(x), int(0.015 * SAMPLE_RATE))
    x[-n:] *= np.linspace(1, 0, n)[:, None]
    gain = 0.85 / max(float(np.abs(x).max()), 1e-8)
    with wave.open(str(path), "wb") as out:
        out.setparams((2, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        out.writeframes(np.rint(x * gain * 32767).astype("<i2").tobytes())
