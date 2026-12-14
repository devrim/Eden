"""Run the upstream inference suite on CUDA. Use --steps for smoke tests."""

import argparse
import json
import logging
from pathlib import Path

import eden  # isort: skip
import genesis as gs  # isort: skip
import numpy as np

from eden.engine.solvers.nedo.standalone import load_example, rollout
from tests.engine.solvers.nedo.validation.compare_standalone import compare


def validate(dst, plan, count):
    result = json.loads((dst / "result.json").read_text())
    if result["status"] != "complete" or result["steps"] != count:
        raise ValueError("Incomplete rollout")
    with np.load(dst / "rollout.npz") as data:
        expected = np.append(np.arange(0, count, plan["save_stride"]), count)
        np.testing.assert_array_equal(data["saved_steps"], expected)
        np.testing.assert_allclose(data["times"], expected * plan["physics"]["dt"])
        for key, faces in (("positions", "faces"), ("body_positions", "body_faces")):
            x = data[key]
            if len(x) != len(expected) or x.ndim != 3 or x.shape[2] != 3 or not np.isfinite(x).all():
                raise ValueError(f"Invalid {key}")
            if data[faces].size and (data[faces].min() < 0 or data[faces].max() >= x.shape[1]):
                raise ValueError(f"Invalid {faces}")
            del x
    rows = [json.loads(line) for line in (dst / "metrics.jsonl").read_text().splitlines()]
    stride = plan.get("check_stride", plan["save_stride"])
    expected_checks = [*range(stride, count, stride), count] if count else []
    if [row["step"] for row in rows] != expected_checks:
        raise ValueError("Missing step diagnostics")
    if any(v for row in rows for k, v in row.items() if k.endswith("_dropped_last_query")):
        raise ValueError("Contact overflow")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--compact", action="store_true")
    parser.add_argument("--multi-step", action="store_true")
    parser.add_argument("--only", nargs="+")
    parser.add_argument("--reference", type=Path, help="Directory containing per-plan upstream exports.")
    parser.add_argument("--max-rms-mm", type=float, help="Fail if peak deformable RMS exceeds this tolerance.")
    args = parser.parse_args()
    if args.max_rms_mm is not None and (
        args.reference is None or not np.isfinite(args.max_rms_mm) or args.max_rms_mm < 0
    ):
        parser.error("--max-rms-mm requires --reference and a finite nonnegative tolerance")
    if args.reference is not None and args.reference.resolve() == args.output.resolve():
        parser.error("Choose an output directory separate from the reference")
    configs = args.root / "examples" / "configs"
    names = args.only or sorted(p.stem for p in configs.glob("*.yaml"))
    if any(name not in {p.stem for p in configs.glob("*.yaml")} for name in names):
        parser.error("Unknown plan")
    if not names:
        parser.error("No plans found")
    args.output.mkdir(parents=True, exist_ok=True)
    failed = []
    eden.init(backend=gs.cuda, logging_level=30)
    try:
        with (args.output / "summary.jsonl").open("w") as log:
            for name in names:
                dst = args.output / name
                try:
                    example = load_example(configs / f"{name}.yaml", args.assets)
                    count = example.steps if args.steps is None else args.steps
                    graph = args.multi_step and name.startswith(("beam-", "teapot-"))
                    rollout(example, args.weights, dst, steps=count, multi_step=graph, compact=args.compact)
                    result = validate(dst, example.plan, count)
                    if args.reference:
                        report = compare(dst / "rollout.npz", args.reference / name / "rollout.npz")
                        result["comparison"] = report
                        peak = report["positions"]["peak_rms_mm"]
                        if args.max_rms_mm is not None and peak > args.max_rms_mm:
                            raise ValueError(f"Peak RMS {peak:.4f} mm exceeds {args.max_rms_mm} mm")
                except Exception as exc:
                    logging.getLogger(__name__).exception("Failed %s", name)
                    failed.append(name)
                    result = {"status": "failed", "error": str(exc)}
                print(json.dumps({"name": name, **result}), file=log, flush=True)
                print(name, result["status"], result.get("error", ""), flush=True)
    finally:
        gs.destroy()
    if failed:
        raise SystemExit(f"Failed examples: {failed}")


if __name__ == "__main__":
    main()
