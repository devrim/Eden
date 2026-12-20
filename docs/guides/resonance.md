# Soundboards, drums and cavities

Compare two identical strikes on a 33 cm drumhead, first at its center and then at 65% of its radius.
The off-center strike excites asymmetric modes. Listen for the difference in the attack and watch the
307 Hz bar. Repeat with the air cavity removed to isolate its effect.

```bash
uv run python examples/recipes/physics/resonance.py --video
uv run python examples/recipes/physics/resonance.py --video --dry
```

For the harp, record the [string forces](vibration.md) once on a GPU. The second command runs on CPU
and applies the eight Z reactions as normal point loads along the plate centerline. Use
`--input path/to/vibration_harp.npz` to reuse a recording.

```bash
uv run python examples/recipes/physics/vibration.py --case harp -r
uv run python examples/recipes/physics/resonance.py --case harp --video
```

Use `-r` instead of `--video` to skip FFmpeg. Each recording in `renders/resonance` has a peak-normalized
stereo WAV and an NPZ with the original forces (N), positions (m), frequencies (Hz), stereo pressure
and cavity gauge pressure (Pa). Compare levels using the raw traces. Videos show one simultaneous
snapshot per 20 ms window at peak mass-weighted displacement. Gold and teal show opposite directions.
The bars show compressed RMS modal coordinates weighted by frequency, grouped by frequency to 0.1 Hz.
The waveform follows the larger absolute microphone sample.

## Drive a surface from Python

```python
import numpy as np

from eden.extensions.acoustics import Cavity, drumhead, render_body, solve_modes, write_wav

modes = solve_modes(drumhead(tension=2400), Cavity(volume=0.014, port_area=0.002, neck_length=0.04))
force = np.zeros((48000, 1))
force[:73, 0] = -3 * np.sin(np.linspace(0, np.pi, 73))
response = render_body(modes, [[0.10, 0]], force, damping=0.006)
write_wav("strike.wav", response.stereo)
```

Coordinates are in metres from the center. Use `soundboard()` for a clamped orthotropic plate with
bicubic Hermite elements or `drumhead()` for a tensioned membrane with linear triangles and a fixed rim.
Omit the cavity for a free rear surface or set `port_area=0` for a sealed box. The cavity stores energy
in proportion to the square of total volume change, including the port's air slug. The coupled
eigenproblem includes pressure feedback on the surface and inertia of the slug.

The default reduction retains up to 72 modes. Each damped mode advances exactly under a constant
force per 48 kHz sample. Append silence to capture ringdown and propagation delay. A baffled
Rayleigh integral and a rear port monopole 12 cm behind the center feed two virtual microphones.
The pressure model is approximate. There is no exterior scattering, room response or radiation loading.

This is a small-motion model with prescribed strikes and one-way string input. The cavity assumes
spatially uniform pressure, most accurate below the first internal standing wave. It omits higher
air modes, a second drumhead and nonlinear tension changes. Refine the mesh and raise the mode count
to check convergence for high notes. Dense assembly and full audio-rate modal storage target short clips.
