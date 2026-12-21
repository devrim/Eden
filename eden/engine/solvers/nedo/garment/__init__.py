"""CUDA-graph garment fast path for single-environment NeDO rollouts.

These modules back ``warp_contacts=True`` (adapted from standalone ``zhojyu/nedo``):

- :mod:`~eden.engine.solvers.nedo.garment.body` — Quadrants BVH refit and sign-cached closest-plane body queries;
- :mod:`~eden.engine.solvers.nedo.garment.contact` — Quadrants contact gradients, primitive boxes, and DAT bounds/compaction;
- :mod:`~eden.engine.solvers.nedo.garment.kernels` — Quadrants garment elastic, stitch, inertia, and clipping kernels;
- :mod:`~eden.engine.solvers.nedo.garment.compat` — allocation-free CUDA-graph capture shim (Quadrants ``#1271``/``#1272``);
- :mod:`~eden.engine.solvers.nedo.garment.warp` — state bridge between Eden's ``MotionStepper``/CLI and the fast path.
"""
