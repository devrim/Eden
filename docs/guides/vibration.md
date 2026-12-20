# Vibrating strings and bridge audio

Pluck a string with a Genesis link and hear the force at its fixed end.
The audio comes from two transverse components of the string tension.
Joint targets determine where the finger moves. There is no note trigger,
synthesizer or sample library.

## Play the examples

Run on Linux with CUDA and Triton (included with the Linux CUDA build of
PyTorch). MP4 export needs FFmpeg with libx264 and AAC. The CPU reference
is much slower, so start with a few milliseconds if using `--cpu`.

```bash
uv run python examples/recipes/physics/vibration.py --case all --video
uv run python examples/recipes/physics/vibration.py --case harp --notes C4 G4 E4 A4 G4 E4 D4 C4 --video -o renders/melody
uv run python examples/recipes/physics/vibration.py --case release --cpu --steps 5
```

| Case | What to look and listen for |
| --- | --- |
| `release` | A triangular initial displacement rings down at A3 (220 Hz). |
| `pick` | A sphere on a prescribed free joint crosses the string in both directions. Sound starts when a wave reaches the anchor. |
| `harp` | A carriage slides along the bank. Its hinged finger sweeps, lifts clear of the strings and returns for shorter runs. |

The harp accepts G3, A3, C4, D4, E4, G4, A4 and C5. With `--notes` each
half-second beat moves the raised finger to a new position, lowers it,
sweeps the target string and raises it again. Repeated notes encounter the
string in its current moving state.

Use `--record` on a compute node and copy the NPZ to a machine with FFmpeg.
Replace `--record` with `--replay` and give the same case and directory
(default `renders/vibration`). Replay needs only the recording, including
for a custom melody. Use a new directory to keep multiple harp takes.

Each recording has the following arrays in SI units.

| Key | Layout |
| --- | --- |
| `force` | 48 kHz × string × (Y, Z), in newtons |
| `displacement` | 500 Hz, including the initial state, × string × (Y, Z) × node |
| `tip`, `pivot` | 500 Hz world XYZ, empty for the release case |
| `origin`, `length`, `pitch` | Left anchor, speaking length and nominal frequency per string |

The videos replay real time at 50 fps. They show sampled shapes with
exaggerated vertical motion and short trails. The 30 ms bridge-force meter
uses both components. Use the audio-rate force for pitch analysis because
both the saved geometry and the video can alias fast motion.

## Drive a string bank from a scene

Construct the bank after building the scene. The following example assumes
one environment and a 2 ms step. The tip offset is in the internal link frame.
For a different step size, choose an integer number of samples per step so
the audio clock stays aligned.

```python
from eden.engine.solvers.vibration import LinkTip, String, VibrationSolver

bank = VibrationSolver([String(220), String(330, origin=(0, 0.042, 0))], device=gs.device)
tip = LinkTip(robot.get_link("pick"), radius=0.009, offset=(0, 0, -0.058))
before = tip.center()
scene.step()
force = bank.advance(96, start=before, end=tip.center(), radius=tip.radius)
```

`advance` returns a float32 tensor with shape
`(batch, samples, strings, 2)`. Concatenate blocks along the sample axis
and pass one environment's NumPy array to
`eden.extensions.acoustics.render_bridge`, then call `write_wav`.
Filtering the full recording preserves filter history. The stereo pickup
mixes Z with 0.35 times Y, pans by string order, filters between 35 and
8500 Hz and normalizes once at WAV export. Use the raw forces for
comparisons across takes. The mix does not predict sound pressure.

Use one solver per bank, with `batch` matching the scene. Set the same
local anchors in all environments. After resetting environments, call
`bank.reset(envs)` for the same indices and sample fresh start poses.
Keep the audio and motion clocks in the caller. No global Genesis hooks
or scene modifications are installed.

## Numerical model and limits

Each string lies along X. Its tension is linear density times the square
of twice the speaking length times the nominal frequency. The solver uses
a small-deflection stiff-string equation in each transverse direction.
Second differences give the tension force, repeated second differences
give bending, and velocity and velocity curvature model frequency-dependent
loss. Pinned endpoints have zero displacement and bending moment.
Symplectic Euler runs at 144 kHz by default. The stability check includes
the highest discrete bending and tension frequencies and contact spring.
Increase `oversample` if the step is too large. Higher bending stiffness
can move partials away from integer multiples of the nominal pitch.

A CUDA program advances one string in one environment. The spherical tip's
centre moves linearly between successive poses. Contact uses a unilateral
spring, normal damping and regularized Coulomb friction at nodes. Keep the
node spacing smaller than the pick diameter and resolve the tip trajectory.
A coarse grid can miss contact. The pick has prescribed motion, with no
reaction on the robot. Strings have fixed tension and do not interact with
one another. Longitudinal motion, a resonant soundboard, the air cavity and
microphone radiation are outside this model.

The design follows the separation between vibration and acoustic rendering
in [STRING's harp example](https://github.com/ExcitedButter/String/blob/ed8d6f8c0fc610da7dc59f6700e1335e4e1eefd9/String_World/FEM/README.md#playing-the-harp).
The demonstration uses a procedural eight-string layout and spherical
contact, with no imported instrument assets.
