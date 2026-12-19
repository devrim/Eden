"""Run upstream and Eden sequentially on one GPU and time identical diagnostic intervals."""

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from statistics import median

from tests.engine.solvers.nedo.validation.compare_standalone import compare


def throughput(directory: Path, start: int, stop: int | None):
    """Measure simulation steps per second, including intermediate diagnostics."""
    result = json.loads((directory / "result.json").read_text())
    if result["status"] != "complete" or result["steps"] != result["total_steps"]:
        raise ValueError(f"Incomplete rollout in {directory}")
    if stop is None:
        stop = result["steps"]
    stamps = {}
    previous = 0
    with (directory / "metrics.jsonl").open() as log:
        for line in log:
            row = json.loads(line)
            step, seconds = row["step"], row["seconds"]
            if step <= previous or not math.isfinite(seconds) or seconds <= stamps.get(previous, 0):
                raise ValueError(f"Invalid diagnostic at step {step} in {directory}")
            if any(v for k, v in row.items() if k.endswith("_dropped_last_query")):
                raise ValueError(f"Dropped contacts at step {step} in {directory}")
            stamps[step] = seconds
            previous = step
    if previous != result["steps"] or start not in stamps or stop not in stamps or start >= stop:
        raise ValueError(f"Expected diagnostics at steps {start}, {stop} and {result['steps']} in {directory}")
    return (stop - start) / (stamps[stop] - stamps[start])


def summarize(runs):
    """Report median rates and worst trajectory error without treating repeated frames as timing trials."""
    if not runs:
        raise ValueError("Expected at least one benchmark run")
    first = runs[0]
    names = set(first["steps_per_second"])
    for run in runs:
        if any(run[key] != first[key] for key in ("scene", "warmup", "stop")) or set(run["steps_per_second"]) != names:
            raise ValueError("Benchmark repeats must have the same scene, timing boundaries and backends")
    rates = {name: median(run["steps_per_second"][name] for run in runs) for name in sorted(names)}
    comparison = {}
    for name in sorted(names - {"upstream"}):
        if len({(run[name]["steps"], run[name]["frames"]) for run in runs}) != 1:
            raise ValueError("Benchmark repeats must cover identical rollouts")
        comparison[name] = {
            "speedup_over_upstream": rates[name] / rates["upstream"],
            "worst_peak_rms_mm": max(run[name]["positions"]["peak_rms_mm"] for run in runs),
            "worst_final_rms_mm": max(run[name]["positions"]["final_rms_mm"] for run in runs),
        }
    return {"median_steps_per_second": rates, "comparison": comparison, "runs": runs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Upstream NeDO checkout")
    parser.add_argument("scene")
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference-python", default=sys.executable)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--warmup", type=int, default=120, help="First timing sample, on a diagnostic boundary")
    parser.add_argument("--stop", type=int, help="Last timing sample, defaults to the final step")
    parser.add_argument(
        "--warp-body", action="store_true", help="Include an otherwise identical trial using Warp body queries."
    )
    parser.add_argument("--fp16", action="store_true", help="Also benchmark the Triton FP16 network")
    parser.add_argument("--repeats", type=int, default=1, help="Number of independent runs of every backend")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    cfg = args.root / "examples" / "configs" / f"{args.scene}.yaml"
    weights = args.weights or args.root / "checkpoints" / "2026-12-05.pt"
    if not cfg.is_file() or not weights.is_file() or not (args.root / "infer.py").is_file():
        parser.error("Check the upstream checkout, scene name and checkpoint path")
    if args.warmup <= 0 or (args.stop is not None and args.stop <= args.warmup):
        parser.error("Choose a positive warmup and a later stop step")
    args.output.mkdir(parents=True, exist_ok=False)
    eden = [sys.executable, "-m", "eden.engine.solvers.nedo.standalone", "--backend", "cuda"]
    multi_step = args.scene.startswith(("beam-", "teapot-"))
    commands = {
        "upstream": [args.reference_python, args.root / "infer.py"],
        "quadrants": [*eden, "--multi-step"] if multi_step else eden,
    }
    if args.fp16:
        commands["triton"] = [*eden, "--network-backend", "triton", "--precision", "fp16"]
    if args.warp_body:
        commands["warp_body"] = [*commands["triton" if args.fp16 else "quadrants"], "--warp-body"]
    if args.repeats == 1:
        run_once(args, commands, cfg, weights, args.output)
    else:
        runs = []
        for trial in range(1, args.repeats + 1):
            directory = args.output / f"run{trial}"
            directory.mkdir()
            runs.append(run_once(args, commands, cfg, weights, directory))
        write_report(args.output, summarize(runs))


def run_once(args, commands, cfg, weights, directory):
    rates = {}
    report = {"scene": args.scene, "warmup": args.warmup, "stop": args.stop, "steps_per_second": rates}
    for name, command in commands.items():
        dst = directory / name
        subprocess.run([*command, "--config", cfg, "--weights", weights, "--output", dst], check=True)
        rates[name] = throughput(dst, args.warmup, args.stop)
        if name != "upstream":
            comparison = compare(dst / "rollout.npz", directory / "upstream" / "rollout.npz")
            report[name] = {"upstream_over_port": rates["upstream"] / rates[name], **comparison}
    write_report(directory, report)
    return report


def write_report(directory, report):
    summary = json.dumps(report, allow_nan=False, indent=2)
    (directory / "benchmark.json").write_text(summary + "\n")
    print(summary)


if __name__ == "__main__":
    main()
