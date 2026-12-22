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
spatially uniform pressure, most accurate below the first internal standing wave. This single-head example omits higher
air modes, a second drumhead and nonlinear tension changes. Refine the mesh and raise the mode count
to check convergence for high notes. Dense assembly and full audio-rate modal storage target short clips.

## Play three 3D instruments

```bash
uv run python examples/recipes/physics/instruments.py --case drum --video
uv run python examples/recipes/physics/instruments.py --case guitar --video
uv run python examples/recipes/physics/instruments.py --case harp --video
```

These examples generate original instrument geometry locally. They run on CPU, including the
string solver. For the articulated harp performance, append
`--input renders/vibration/vibration_harp.npz` to the harp command. With no input the string
instruments play a sequence of individual releases. The six guitar strings use standard open
tuning. Each independent response is shifted in time before driving the shared board.

Open the animated GLB under `renders/instruments` in a viewer supporting morph targets.
The MP4 includes the synchronized stereo mix. Use `-r` instead of `--video` to produce the
GLB, WAV and NPZ without FFmpeg. Each GLB uses up to eight singular vectors per deforming
mesh to compress the motion. The video uses the full sampled displacement. For visibility
strings move at four times scale and the surface gain is printed in the video. Colors show
opposite directions of motion. The NPZ contains unscaled forces, microphone and cavity pressures,
and sampled modal coordinates. The 50 Hz animation samples peak motion in each interval and
cannot resolve audio-rate oscillations.

### How the geometry participates

- The drum uses two triangulated membranes separated by 15 cm, tensioned at 2400 and
  1700 N/m. Both use outward displacement, so equal and opposite displacements conserve
  volume. A sealed uniform air spring couples the heads. Both radiate as sheets of
  monopoles with distinct propagation delays. The inset looks up at the lower head.
- The guitar soundboard uses its own triangular mesh, including the waist and soundhole.
  A squared discrete Laplacian approximates bending. The rim is clamped and the hole edge
  can move vertically with a slope penalty. The port radiates from the hole center.
- The harp uses the rectangular orthotropic plate and eight bridge loads. The string
  axes are mapped into the 3D frame. The frame, shell, neck and fittings remain rigid.
  The models describe transverse dynamics on surfaces embedded in 3D. They omit solid
  elasticity of the frame and feedback from the bridge to the strings.

### Nonlinear stick contact

```python
from eden.extensions.acoustics import Cavity, drumhead, render_body, solve_modes, strike

modes = solve_modes(drumhead(), Cavity(0.013, 0), rear=drumhead(tension=1700), depth=0.15, count=120)
point = [0.095, 0.0]
hit = strike(modes, point, 48000, speed=1.0, mass=0.004)
response = render_body(modes, [point], hit.force[:, None])
lower_center = response.coordinates @ modes.rear.at([[0, 0]])[0]
```

The tip is a free effective mass moving along the surface normal. Its repulsive Hertz force
depends on the evolving overlap to the power 3/2 and a rate loss. Each 48 kHz step solves
one scalar equation for the endpoint overlap using the exact modal response to a held force.
The stick receives the opposite impulse. Use the same damping for contact and audio replay.
The two example strikes start separately from rest with the same incident speed. Gravity,
rotation, tangential friction and hand forces are omitted.
