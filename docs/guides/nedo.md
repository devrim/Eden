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

Add `--steps 1` to export the initial and first frames for a quick check. Omit the flag for the duration from the plan. `--backend cuda` selects the Quadrants GPU backend. Dense garment scenes and the 76,309-vertex ball require considerable memory. For the supplied plans, the runner reserves 128 vertex candidates by default, 384 for Squishy Ball, 640 for dense prescribed garments and 1,536 for the coupled Kick scene. Each edge gets twice the vertex capacity. The runner checks contact overflow and non-finite results. If a folded garment fills its contact lists, increase `vertex_contact_buffer_size` and `edge_contact_buffer_size` through the Python API.

Each output directory receives `plan.yaml`, `rollout.npz` and `result.json`. The archive contains saved step numbers and times, deformable and body positions, display faces, and component labels. The last interval may be shorter than the recording stride. Use the original rendering environment with `python render.py /absolute/path/to/outputs/beam` from the standalone checkout. This export handles the teapot surface skin and the full display mesh for bodies whose hands are excluded from contact. Genesis cameras also display the embedded teapot skin and animated bodies. The body uses a separate display mesh with the same entity segmentation ID as the deformable.

## Python API

After initializing Eden, use

```python
from eden.engine.solvers.nedo.standalone import load_example, rollout

example = load_example("../nedo/examples/configs/kick.yaml", assets="../nedo-examples")
rollout(example, "../nedo/checkpoints/2026-12-05.pt", "outputs/kick", steps=1)
```

For interactive control, `scene, entity, motion = example.build(weights)` builds an unbatched scene. Call `example.advance(scene, motion, step)` with steps starting at 1. For custom trajectories call `motion.set_target(vertices)` before each `scene.step()`. The target must preserve the original vertex order and connectivity. Recorded motion uses one substep, one subcycle and no additional rigid colliders. Destroy the scene when finished.

To capture RGB directly with a Genesis camera, add it before scene construction. For the Y-up teapot scene, use

```python
example = load_example("../nedo/examples/configs/teapot-flat.yaml", assets="../nedo-examples")
camera = {"pos": (0.05, 0.07, 0.45), "lookat": (0, 0, 0), "up": (0, 1, 0), "res": (512, 512), "fov": 40, "GUI": False}
scene, entity, motion = example.build("../nedo/checkpoints/2026-12-05.pt", camera=camera)
try:
    for step in range(1, example.steps + 1):
        example.advance(scene, motion, step)
    rgb = scene.visualizer.cameras[0].render()[0]
finally:
    scene.destroy()
```

For custom meshes use `NedoMesh(mesh=mesh, initial_positions=start)` with `ClothMesh` and `NedoCloth()` or `SolidMesh` and `NedoElastic()`. Positions are world coordinates. The mesh carries rest geometry, masses, stiffnesses, initial velocity and pin flags. The optional start array changes the reset positions while preserving rest geometry.

## Comparing rollouts

Use the same plan, assets and checkpoint for both runs. With the standalone reference environment active in the upstream checkout, run

```bash
python infer.py --config examples/configs/beam-stiffness-ratio.yaml \
    --weights checkpoints/2026-12-05.pt --output outputs/reference
```

From Eden, compare the exports in the original vertex order

```bash
uv run python tests/engine/solvers/nedo/validation/compare_standalone.py \
    outputs/beam/rollout.npz ../nedo/outputs/reference/rollout.npz
```

The command checks the saved steps, times, shapes and finite coordinates. It reports RMS position differences in millimetres separately for deformable and body vertices. The first saved sample after initialization can span several steps. The final aligned metric removes a best-fit translation and rotation to isolate shape differences. It does not measure pose accuracy. Use the world-space metrics for trajectory comparisons.

Pass `--morton` or `rollout(..., morton=True)` to spatially reorder unpinned meshes for simulation. Exports keep their original vertex and face order. Pinned meshes keep their simulation order as well. The `morton` field in `result.json` indicates whether reordering ran. Changing element order can change floating-point reductions and the resulting motion.

## Scope and tests

- Ballet, Jump, Two Layers, Basketball, Breakdancing, Rumba and Kick use interpolated vertex trajectories. The solver refits a hierarchy per body component. It derives tangential motion from the closest point's barycentric coordinates. Rumba and Kick have finite-stiffness seams. Kick also limits cloth and body movement together. Franka replays recorded geometry including the hold.
- Sphere uses five rotated grids, an animated sphere and a static ground mesh. Twist prescribes its end rows before each step.
- The beams carry alternating tet properties. Both teapots use distinct starting and rest positions. Squishy Ball uses a fixed Genesis box. Standalone solid self-contact tests boundary vertices and edges, excluding internal particles. During an impact the solver refreshes contacts when a learned update reaches the displacement limit. It checks the refresh flag on the host between iterations.
- The Quadrants network uses kernel-level graph replay on CUDA. Upstream uses a fused mixed-precision inference network and can capture multiple steps together. The port uses float32 and does not implement upstream multi-step capture, memory reservation settings or training metrics. The independent contact implementation, signed-distance queries near open boundaries and floating-point reduction order can change trajectories. Check long runs against a reference before relying on quantitative equivalence.

Run `uv run pytest tests/engine/solvers/nedo/test_standalone.py` for synthetic tests. Set `NEDO_STANDALONE_ROOT` to the absolute standalone checkout path and optionally `NEDO_EXAMPLES` to the asset root to enable one-step integration tests for all 15 plans. These use the released December 8 checkpoint. They check simulation and the exported mesh arrays. They do not establish full-trajectory parity.
