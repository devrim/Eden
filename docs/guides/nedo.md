# Standalone NeDO inference in Eden

The runner reads the 15 example plans from [zhojyu/nedo at 8124a20](https://github.com/zhojyu/nedo/tree/8124a20d8c7964363c15894e8ec17691702f2ab3) and the released three-axis checkpoints. It runs the learned optimizer, mechanics and contact kernels in Quadrants. Standalone training, Warp and Triton are outside this inference path. Existing Newton checkpoints keep the default one-scale deformable path.

## Run one scene

Use the Eden environment. Keep the standalone checkout for its config files, weights and optional renderer. Unpack the [example assets](https://github.com/zhojyu/nedo/tree/8124a20#readme) next to that checkout or pass the extracted directory via `--assets`. The procedural beams and sphere need no asset download.

From the Eden repository root, with both checkouts side by side, run

```bash
uv run python -m eden.engine.solvers.nedo.standalone \
    --config ../nedo/examples/configs/beam-stiffness-ratio.yaml \
    --weights ../nedo/checkpoints/2026-12-05.pt \
    --output outputs/beam --backend cpu
```

Add `--steps 1` to export the initial and first frames for a quick check. Omit the flag for the duration from the plan. `--backend cuda` selects the Quadrants GPU backend. Dense garment scenes and the 76,309-vertex ball require considerable memory. The runner checks contact overflow and non-finite results. If a folded garment fills its contact lists, increase `vertex_contact_buffer_size` and `edge_contact_buffer_size` through the Python API.

Each output directory receives `plan.yaml`, `rollout.npz` and `result.json`. The archive contains saved step numbers and times, deformable and body positions, display faces, and component labels. The last interval may be shorter than the recording stride. Use the original rendering environment with `python render.py /absolute/path/to/outputs/beam` from the standalone checkout. This export handles the teapot surface skin and the full display mesh for bodies whose hands are excluded from contact. Recorded colliders and skin are exported separately from the Genesis viewer.

## Python API

After initializing Eden, use

```python
from eden.engine.solvers.nedo.standalone import load_example, rollout

example = load_example("../nedo/examples/configs/kick.yaml", assets="../nedo-examples")
rollout(example, "../nedo/checkpoints/2026-12-05.pt", "outputs/kick", steps=1)
```

For interactive control, `scene, entity, motion = example.build(weights)` builds an unbatched scene. Call `example.advance(scene, motion, step)` with steps starting at 1. For custom trajectories call `motion.set_target(vertices)` before each `scene.step()`. The target must preserve the original vertex order and connectivity. Recorded motion uses one substep, one subcycle and no additional rigid colliders. Destroy the scene when finished.

For custom meshes use `NedoMesh(mesh=mesh, initial_positions=start)` with `ClothMesh` and `NedoCloth()` or `SolidMesh` and `NedoElastic()`. Positions are world coordinates. The mesh carries rest geometry, masses, stiffnesses, initial velocity and pin flags. The optional start array changes the reset positions while preserving rest geometry.

## Scope and tests

- Ballet, Jump, Two Layers, Basketball, Breakdancing, Rumba and Kick use interpolated vertex trajectories. The solver refits a hierarchy per body component. It derives tangential motion from the closest point's barycentric coordinates. Rumba and Kick have finite-stiffness seams. Kick also limits cloth and body movement together. Franka replays recorded geometry including the hold.
- Sphere uses five rotated grids, an animated sphere and a static ground mesh. Twist prescribes its end rows before each step.
- The beams carry alternating tet properties. Both teapots use distinct starting and rest positions. Squishy Ball uses a fixed Genesis box and surface contact edges without requiring a bending hinge at every edge.
- These loaders target the released plans. They do not replicate upstream CUDA graph capture, memory reservation settings, Morton ordering or training metrics. The independent contact implementation, signed-distance queries near open boundaries and floating-point reduction order can change trajectories. Check long runs against a reference before relying on quantitative equivalence.

Run `uv run pytest tests/engine/solvers/nedo/test_standalone.py` for synthetic tests. Set `NEDO_STANDALONE_ROOT` to the absolute standalone checkout path and optionally `NEDO_EXAMPLES` to the asset root to enable one-step integration tests for all 15 plans. These use the released December 8 checkpoint. They check simulation and the exported mesh arrays. They do not establish full-trajectory parity.
