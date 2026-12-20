# Paper flight and landing benchmarks

Run the four Mochi shells in initially still air. Each movie shows the
deforming mesh, a side view of its centre of mass and a trace of the measured
motion. The camera follows the falling cards and the airplane. The landing
camera stays fixed on the floor.

```bash
uv run python examples/recipes/physics/aero_benchmarks.py --case all --video
```

Choose `plane`, `card`, `flutter` or `landing` for a single run. The default
is `card`. Use `--record` on a compute node and `--replay` with the same case
and output directory on a machine with FFmpeg and libx264. The default
directory is `renders/aero`. The NPZ contains times, vertex positions and
velocities in SI units, triangle indices, triangle areal densities (kg/m²) and a floor contact flag. The `sweeps` and `residuals`
arrays store iteration counts and maximum interface errors (m/s) for
each physics step, starting with the first step after release. JSON
includes the reference values and signed differences. Use `--steps 10` for
a short release test. One sample spans 5 ms. The cards take four 1.25 ms steps per sample.
The airplane and landing take two 2.5 ms steps. All cases save positions
and velocities every 2.5 ms, including the initial state. For each card
we also save horizontal centre velocity after every solver step (`drift`)
and run a separate ten-step release probe. The `release_*` arrays store
probe times, centre velocities, sweeps and residuals.

## Reading the comparison

The following measurements come from one double-precision run per case on
Babel and published STRING results at commit `6f8f6c6`. The STRING checkout
lacked the folded OBJ and build files for a new run. These are reference
observations. The tests check measurement logic independently of the
observed trajectories.

| Experiment | Eden | STRING |
| --- | --- | --- |
| [Unclipped E1 airplane](https://github.com/ExcitedButter/String/blob/6f8f6c674a7481a1e394d13dbdf69f09424c352a/String_World/AERO/handoff/s5/ledger.md#L7-L18) | Glide ratio 1.544 | 0.809 |
| [V5 square card](https://github.com/ExcitedButter/String/blob/6f8f6c674a7481a1e394d13dbdf69f09424c352a/String_World/AERO/handoff/s7/p2-task-12-report.md#L158-L160) | Release 0.8681, net pitch −22.9°, transient | 0.8827, +276°, tumble |
| [V5 wide card](https://github.com/ExcitedButter/String/blob/6f8f6c674a7481a1e394d13dbdf69f09424c352a/String_World/AERO/handoff/s7/p2-task-12-report.md#L189-L201) | Release 0.8702, net pitch −9.1°, transient | 0.8388, +17.4°, flutter |
| [V6(a) landing](https://github.com/ExcitedButter/String/blob/6f8f6c674a7481a1e394d13dbdf69f09424c352a/String_World/AERO/handoff/s7/p2-task-12-report.md#L158-L160) | First force at 0.5675 s, minimum clearance +0.106 mm | First pair at 0.56372 s, no reported penetration |

### Launch

The [E1 release](https://github.com/ExcitedButter/String/blob/6f8f6c674a7481a1e394d13dbdf69f09424c352a/String_World/AERO/app/config/aero/launch_e1.json) starts 0.9375 m above
the floor with the nose up 5° at 2.8 m/s. The [crease pattern](https://github.com/ExcitedButter/String/blob/6f8f6c674a7481a1e394d13dbdf69f09424c352a/String_World/AERO/tool/plane/crease_pattern.py)
keeps the full wing width for the aft 192 mm. The 45° corner folds put
two layers of stock forward of this line. The [reference design](https://github.com/ExcitedButter/String/blob/6f8f6c674a7481a1e394d13dbdf69f09424c352a/String_World/AERO/asset/aero/plane_a4.json)
has a 20 mm keel, 297 mm length, 174.54 mm span and 4.9896 g mass.

Eden uses a single connected shell. Before building the scene,
`sheet.set_shell_density(...)` assigns 80 or 160 g/m² to each triangle.
This affects inertia, gravity, the AERO coupling solve and measured centre of
mass. Elastic coefficients stay uniform. The centre is 142.31 mm from the
tail, within 0.11 mm of the reference. The earlier taper put it about 20 mm
farther aft. Separate flap motion, self-contact and the relaxed folds are
absent. Eden exposes both sides of the keel to air. STRING masks one side.

With the previous elastic properties and the corrected outline, a uniform
4.9896 g shell gave a glide ratio of 0.711 on Babel. Moving the same mass
into the folded distribution raised the ratio to 2.338. The new plane uses
0.1 mm stock with a 2 GPa modulus and ten times its flat plate rigidity.
Linear air interpolation gave a glide ratio of 2.425 and a peak pitch of 20.4°.
With the same three-point kernel as the cards, the plane pitched up to 39.1°
(STRING reported 53°), stalled and moved back after reaching 1.395 m. It travelled
1.217 m net over a 0.788 m drop before crossing at 1.430 s. The longer
flight distance increases the discrepancy with E1's failed glide.

The [flight metric](https://github.com/ExcitedButter/String/blob/6f8f6c674a7481a1e394d13dbdf69f09424c352a/String_World/AERO/tool/plane/check_glide.py) divides horizontal
centre displacement by height lost. Eden stops at the first vertex crossing
of the floor or 3 s. STRING uses a contact margin. Both miss its target
of 3. The pitch trace follows the launch axis using a least-squares rigid fit.

### Card motion

Both cards start at rest at 1.5 m, pitched −10°, with a 50 mm chord,
a 50 or 125 mm span and 200 g/m² areal mass. They use 0.25 mm stock,
density 800 kg/m³, Young’s modulus 3.5 GPa and Poisson ratio 0.3.
The shell vertices start 6.25 mm apart along the sheet axes.

The [V5 release code](https://github.com/ExcitedButter/String/blob/6f8f6c674a7481a1e394d13dbdf69f09424c352a/String_World/AERO/tool/aero_v6.py#L503-L511) reads the tenth
solver step. The [S7 run](https://github.com/ExcitedButter/String/blob/6f8f6c674a7481a1e394d13dbdf69f09424c352a/String_World/AERO/handoff/s7/p2-task-12-report.md#L107)
used 10,300 steps in 100 frames. The release probe therefore restarts
from the same initial state and divides downward centre speed at
10 × 5/103 ms by free-fall speed at that instant. It uses a 0.00001 m/s
coupling tolerance. The old 50 ms measurement is still available as
`speed_ratio_50ms`. Old recordings without probe data give a null
`release_ratio`.

At 5 ms intervals we unwrap the pitch between the two edge centroids.
An absolute net turn of at least 180° counts as tumbling. Otherwise flutter
requires two pitch reversals exceeding 2° and at least one horizontal
drift reversal after excluding speeds at or below 0.01 m/s. The comparison
ends at 0.5 s. Both cards continue to 0.8 s, reported under `extended`.

The three-point immersed-boundary kernel (`peskin3`) keeps the sum of
squared interpolation weights constant as a vertex crosses a cell. It uses
the same weights to transfer momentum back to the air. Both release
errors still exceed STRING’s ±0.005 band.

The square’s pitch spans 55.0° in the first 0.5 s. It reaches +22.1°
and then reverses to −32.9°. The wide card also reverses once. Both
satisfy the flutter rule by 0.8 s. Neither tumbles. The previous linear
kernel produced wide-card flutter sooner, with +23.7° net pitch at 0.5 s,
but its ten-step release ratio was 0.9426. Run both kernels with the same
air grid to check the tradeoff.

```bash
uv run python examples/recipes/physics/aero_benchmarks.py --case flutter --card-kernel linear --video -o renders/linear
uv run python examples/recipes/physics/aero_benchmarks.py --case card --card-steps 103 --steps 100 --record -o renders/fine
```

The second command matches the S7 step count, uses a 0.00001 m/s
coupling tolerance, saves one sample per 5 ms and stops at 0.5 s.
The square’s pitch span increased to 62.7° but its net turn was −29.5°.
The timestep alone does not explain the missing tumble.

The [published repeats](https://github.com/ExcitedButter/String/blob/6f8f6c674a7481a1e394d13dbdf69f09424c352a/String_World/AERO/handoff/s7/p2-task-12-report.md#L189-L201)
also differ in regime. STRING transports particles on an adaptive air grid.
Eden uses donor-cell transport and enforces normal velocity at discrete
vertices. The resulting wake and stability of the falling sheet depend on
both grid spacing and shell resolution. Grid convergence remains unverified.

### Landing and numerical limits

A level 297 × 210 mm sheet falls 200 mm onto a Mochi plane. Its 1 mm
effective shell preserves the 80 g/m² areal mass and nominal bending
stiffness of 0.1 mm paper, with lower in-plane stiffness. The lower air
wall is half a cell (15 mm) below the plane. Five faces are open.

Mochi's default interior triangle samples can miss a corner crossing the
floor. This case uses `boundary_element_type="vertex"`, which divides
each triangle's area equally among its corners. The contact ramp begins
at 0.15 mm with a 0.05 mm smoothing half-width. The first nonzero force
appears 3.78 ms after STRING's first reported floor pair. The events use
different criteria. The clearance is the minimum signed vertex height
across the full run. No post-step clamping is applied. This test does
not measure air leakage or the pressure plateau.

### Air window and coupling

All cases use [strong coupling](aero-strong.md). The airplane and landing
use Anderson mixing with eight previous loads. The cards use Aitken
relaxation. Each step must converge within 180 sweeps. The summary
reports the worst residual and maximum sweep count over the run.

The airplane (10 mm cells) and cards (3 mm cells) fly in initially still air with
open boundaries. A moving window follows the shell in whole-cell
increments. It preserves overlapping face velocities in world space,
fills new cells with still air and projects the result to restore
incompressibility. The finite window discards the distant wake. The
landing grid stays fixed. These differences from STRING's adaptive
air discretization limit quantitative agreement.
