"""Compare corresponding vertices of two NeDO rollout.npz exports in millimetres."""

import argparse
import json
from pathlib import Path

import numpy as np


def _rms(delta):
    return float(1000 * np.sqrt(np.mean(np.sum(delta**2, axis=1))))


def _aligned_rms(x, y):
    """Remove translation and rotation only, disallowing reflection or scaling."""
    a = x.astype(np.float64)
    b = y.astype(np.float64)
    a -= a.mean(axis=0)
    b -= b.mean(axis=0)
    u, _, vt = np.linalg.svd(a.T @ b)
    if np.linalg.det(u @ vt) < 0:
        u[:, -1] *= -1
    return _rms(a @ u @ vt - b)


def compare(candidate: Path, reference: Path):
    """Use original vertex IDs. Only the last shape metric removes rigid motion."""
    with np.load(candidate) as a, np.load(reference) as b:
        steps = a["saved_steps"]
        if steps.ndim != 1 or not len(steps) or not np.array_equal(steps, b["saved_steps"]):
            raise ValueError("Missing or different saved steps")
        times, reference_times = a["times"], b["times"]
        if (
            times.shape != steps.shape
            or reference_times.shape != steps.shape
            or not np.isfinite(times).all()
            or not np.allclose(times, reference_times, rtol=1e-7, atol=1e-10)
        ):
            raise ValueError("Different saved times")
        result = {"frames": len(steps), "steps": int(steps[-1])}
        for key in ("positions", "body_positions"):
            x, y = a[key], b[key]
            if x.shape != y.shape or x.ndim != 3 or len(x) != len(steps) or x.shape[-1] != 3:
                raise ValueError(f"Incompatible {key} arrays")
            if key == "body_positions" and not x.shape[1]:
                continue
            if not x.shape[1]:
                raise ValueError("Empty deformable mesh")
            errors = np.array([_rms(p.astype(np.float64) - q) for p, q in zip(x, y, strict=True)])
            if not np.isfinite(errors).all():
                raise ValueError(f"Non-finite {key}")
            result[key] = {
                "initial_rms_mm": float(errors[0]),
                "first_saved_rms_mm": float(errors[1]) if len(errors) > 1 else None,
                "peak_rms_mm": float(errors.max()),
                "peak_step": int(steps[errors.argmax()]),
                "final_rms_mm": float(errors[-1]),
                "final_aligned_rms_mm": _aligned_rms(x[-1], y[-1]),
            }
            if key == "positions" and "component_id" in a and "component_id" in b:
                labels = a["component_id"]
                if (
                    labels.shape != (x.shape[1],)
                    or labels.dtype.kind not in "iu"
                    or not np.array_equal(labels, b["component_id"])
                ):
                    raise ValueError(
                        "Different or invalid component_id arrays. Compare the same outfit and vertex order."
                    )
                result["components"] = {}
                for label in np.unique(labels):
                    keep = labels == label
                    rms = np.array([_rms(p[keep].astype(np.float64) - q[keep]) for p, q in zip(x, y, strict=True)])
                    result["components"][str(label)] = {
                        "vertices": int(keep.sum()),
                        "trajectory_rms_mm": float(np.sqrt(np.mean(rms**2))),
                        "peak_rms_mm": float(rms.max()),
                        "peak_step": int(steps[rms.argmax()]),
                        "final_rms_mm": float(rms[-1]),
                    }
            del x, y
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.candidate, args.reference), indent=2))
