# Opt-in Quadrants clipping for the recorded garment graph

The regular runner still launches the Warp kernel. The validation runner replaces only GarmentDAT clipping, including the predictor and iteration calls in the captured graph. It keeps Warp bounds, pair compaction, ordering and truncation application. The kernel uses the Quadrants separating planes in collision/truncation.py. Truncation fractions start at one and are confined to [0,1]. Their nonnegative float32 bit patterns preserve order, so an int32 atomic minimum can update the same storage after canonicalizing zero.

## Reproduce

Use the normal NeDO recorded example configs, sequence archives and December 5 checkpoint. Set CONFIG, WEIGHTS and OUT for each trial. Run from the repository root on one visible GPU. The benchmark used Python 3.12, Torch 2.16.0+cu132, Warp 1.20.1, Genesis 1.5.1 and Quadrants 1.5.0.

```bash
V=tests/engine/solvers/nedo/validation
uv run --extra nedo-warp pytest -q "$V/test_qd_clip.py"
export QD_BOUND_LIB="$(mktemp -d)/bound.so"
g++ -std=c++17 -O2 -shared -fPIC -I"$CUDA_HOME/include" "$V/qd_bound.cpp" -lcuda -o "$QD_BOUND_LIB"
args=(--config "$CONFIG" --weights "$WEIGHTS" --backend cuda --warp-contacts)
uv run --extra nedo-warp python -m eden.engine.solvers.nedo.standalone "${args[@]}" --output "$OUT/warp"
uv run --extra nedo-warp python -m tests.engine.solvers.nedo.validation.qd_clip_only "${args[@]}" --output "$OUT/clip"
```

For the exact baseline run the first command on e30d010. Compare full trajectories, including repeated baseline runs, and measure steps per second after step 120.

## Limits

Use the runner only in an isolated forward simulation. It scopes two class overrides to one invocation and leaves global Warp dispatch alone. It relies on a private Quadrants 1.5.0 CUDA argument layout and CUDA 13 driver APIs. The adapter captures a precompiled call on a separate stream and binds immutable scalar arguments and tensor addresses to graph-lifetime storage. Array values may change between replays. Do not reuse a graph if buffers move or arguments change. The experiment bypasses state tracking for these calls and does not support training, concurrent graph construction or arbitrary device layouts. Keep the adapter outside the regular solver until the runtime supports allocation-free conditional capture.
