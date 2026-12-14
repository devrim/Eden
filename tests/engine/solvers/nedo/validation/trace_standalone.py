"""Compare individual learned iterations of short prescribed-body or solid rollouts.

Run reference and candidate in separate processes. Only the reference process
imports the upstream checkout. All vectors use source vertex ordering, before skinning.
"""

import argparse
import json
import sys
import tempfile
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np


def reference(args):
    sys.path.insert(0, str(args.upstream.resolve()))
    import infer

    load = infer.load_plan_and_scene
    reorder = infer.reorder_scene
    evaluate = infer.Solver.evaluate_update
    inverse = None
    index = 0

    def plan(*values):
        raw, config, scene = load(*values)
        if raw.get("deformable_body") not in (None, False) or "body_motion" in raw:
            raise ValueError("Use a non-joint plan for the iteration trace.")
        raw["steps"] = args.steps
        return raw, replace(config, solver=replace(config.solver, cuda_graph=False)), scene

    def order(scene):
        nonlocal inverse
        if not args.morton:
            return None, None
        perm, inverse = reorder(scene)
        return perm, inverse

    def source(x):
        return (x if inverse is None else x[inverse]).detach().cpu().numpy()

    def trace(solver, state, control, update, history, **kwargs):
        nonlocal index
        result = evaluate(solver, state, control, update, history, **kwargs)
        np.savez(
            args.output / f"{index}.npz",
            origin=source(state.candidate),
            gradient=source(history.last_gradient[0]),
            proposal=source(update[0]),
            applied=source(result.history.last_update[0]),
            position=source(result.positions),
            log_scale=result.history.log_scale.detach().cpu().numpy().ravel(),
        )
        index += 1
        return result

    args.output.mkdir(parents=True, exist_ok=False)
    with (
        tempfile.TemporaryDirectory() as tmp,
        patch.object(infer, "load_plan_and_scene", plan),
        patch.object(infer, "reorder_scene", order),
        patch.object(infer.Solver, "evaluate_update", trace),
    ):
        infer.run_rollout(args.config, args.weights, Path(tmp) / "run")
    if not index:
        raise RuntimeError("Upstream did not execute the eager iteration loop.")


def differences(actual, expected):
    if (
        actual.shape != expected.shape
        or not actual.size
        or actual.size % 3
        or not (np.isfinite(actual).all() and np.isfinite(expected).all())
    ):
        raise ValueError("Mismatched or non-finite trace tensors")
    delta = actual.astype(np.float64) - expected
    return float(np.sqrt(np.mean(np.sum(delta.reshape(-1, 3) ** 2, axis=1))))


def compare(args):
    import eden  # isort: skip
    import genesis as gs  # isort: skip

    from eden.engine.solvers.nedo.standalone import _morton_order, load_example

    example = load_example(args.config)
    if example.plan.get("deformable_body") not in (None, False) or "body_motion" in example.plan:
        raise ValueError("Use a non-joint plan for the iteration trace.")
    example.plan["solver"].update(cuda_graph=False, contact_graph=False)
    if args.morton:
        example, inverse = _morton_order(example)
    else:
        inverse = None
    eden.init(backend=gs.cuda)
    try:
        scene, _, motion = example.build(args.weights, network_backend=args.network_backend, precision=args.precision)
        engine = scene.nedo_solver.stepper
        opt = engine.optimizer
        iterations = engine._iterations
        index = 0

        def source(tensor):
            x = tensor.to_numpy()[:, 0]
            return x if inverse is None else x[inverse]

        def wrap(commit):
            def record():
                nonlocal index
                commit()
                values = {
                    "origin": source(engine.scratch.pos_before),
                    "gradient": source(opt.history.last_gradient),
                    "proposal": source(opt.scratch.update),
                    "applied": source(opt.history.last_update),
                    "position": source(engine._pos),
                    "log_scale": opt.history.log_scale.to_numpy().ravel(),
                }
                with np.load(args.output / f"{index}.npz") as expected:
                    row = {"step": index // iterations + 1, "iteration": index % iterations + 1}
                    for key, x in values.items():
                        error = differences(x, expected[key])
                        if key in ("gradient", "log_scale"):
                            row[key + "_rms"] = error
                        else:
                            row[key + "_rms_mm"] = 1000 * error
                    print(json.dumps(row, allow_nan=False), file=log, flush=True)
                index += 1

            return record

        engine._launch_commit = {key: wrap(fn) for key, fn in engine._launch_commit.items()}
        with args.report.open("w") as log:
            for step in range(1, args.steps + 1):
                example.advance(scene, motion, step)
                scene.nedo_solver.check_errno()
        if index != args.steps * iterations or len(list(args.output.glob("*.npz"))) != index:
            raise ValueError("Trace lengths differ. Use the same plan and step count.")
    finally:
        gs.destroy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "weights", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--upstream", type=Path, help="Write reference tensors from this checkout.")
    mode.add_argument("--report", type=Path, help="Compare Eden with the existing reference tensors.")
    parser.add_argument("--morton", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--network-backend", choices=("quadrants", "triton"), default="quadrants")
    parser.add_argument("--precision", choices=("auto", "fp32", "tf32", "fp16"), default="auto")
    parser.add_argument("--steps", type=int, default=1)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    if args.upstream:
        reference(args)
    else:
        compare(args)
