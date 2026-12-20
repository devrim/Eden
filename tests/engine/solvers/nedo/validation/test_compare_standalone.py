import numpy as np
import pytest

from tests.engine.solvers.nedo.validation.compare_standalone import compare


def test_standalone_comparison(tmp_path):
    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    points = np.vstack((np.eye(3), np.zeros(3)))
    shared = {"saved_steps": [0, 2], "times": [0, 0.01], "body_positions": np.empty((2, 0, 3))}
    np.savez(a, **shared, positions=[points, points])
    np.savez(b, **shared, positions=[points, points + [0.003, 0.004, 0]])
    result = compare(a, b)
    assert "body_positions" not in result
    assert result["positions"]["final_rms_mm"] == pytest.approx(5)
    assert result["positions"]["final_aligned_rms_mm"] < 1e-9
    assert result["positions"]["peak_step"] == 2
    np.savez(b, **shared, positions=[points, -points])
    assert compare(a, b)["positions"]["final_aligned_rms_mm"] > 1
    np.savez(b, **shared, positions=[points, points * np.nan])
    with pytest.raises(ValueError, match="Non-finite"):
        compare(a, b)
    np.savez(b, **(shared | {"times": [0, 0.02]}), positions=[points, points])
    with pytest.raises(ValueError, match="times"):
        compare(a, b)
    shared["saved_steps"] = [0, 3]
    np.savez(b, **shared, positions=[points, points])
    with pytest.raises(ValueError, match="steps"):
        compare(a, b)


def test_validate_checks_all_diagnostic_intervals(tmp_path):
    from tests.engine.solvers.nedo.validation.run_standalone import validate

    plan = {"physics": {"dt": 0.1}, "save_stride": 2, "check_stride": 3}
    (tmp_path / "result.json").write_text('{"steps": 5, "status": "complete"}')
    np.savez(
        tmp_path / "rollout.npz",
        saved_steps=[0, 2, 4, 5],
        times=[0, 0.2, 0.4, 0.5],
        positions=np.zeros((4, 3, 3)),
        faces=[[0, 1, 2]],
        body_positions=np.empty((4, 0, 3)),
        body_faces=np.empty((0, 3), dtype=int),
    )
    path = tmp_path / "metrics.jsonl"
    path.write_text('{"step": 3}\n{"step": 5}\n')
    assert validate(tmp_path, plan, 5)["steps"] == 5
    path.write_text('{"step": 5}\n')
    with pytest.raises(ValueError, match="diagnostics"):
        validate(tmp_path, plan, 5)
    path.write_text('{"step": 3, "ee_dropped_last_query": 1}\n{"step": 5}\n')
    with pytest.raises(ValueError, match="overflow"):
        validate(tmp_path, plan, 5)


def test_iteration_trace_checks_shapes_and_vector_rms():
    from tests.engine.solvers.nedo.validation.trace_standalone import differences

    x = np.zeros((2, 3), dtype=np.float32)
    assert differences(x, x + [0.003, 0.004, 0.0]) == pytest.approx(0.005)
    for invalid in (x.ravel(), x + np.nan, x + np.inf):
        with pytest.raises(ValueError, match="trace tensors"):
            differences(x, invalid)


def test_benchmark_uses_matching_diagnostic_boundaries(tmp_path):
    from tests.engine.solvers.nedo.validation.benchmark_standalone import throughput

    (tmp_path / "result.json").write_text('{"steps": 180, "total_steps": 180, "status": "complete"}')
    path = tmp_path / "metrics.jsonl"
    path.write_text('{"step":60,"seconds":11}\n{"step":120,"seconds":13}\n{"step":180,"seconds":14}\n')
    assert throughput(tmp_path, 60, 120) == 30
    assert throughput(tmp_path, 120, None) == 60
    with pytest.raises(ValueError, match="diagnostics"):
        throughput(tmp_path, 90, 180)
    path.write_text('{"step":60,"seconds":11}\n{"step":180,"seconds":14,"ee_dropped_last_query":1}\n')
    with pytest.raises(ValueError, match="Dropped contacts"):
        throughput(tmp_path, 60, None)


def test_benchmark_repeats_use_medians_and_worst_error():
    from tests.engine.solvers.nedo.validation.benchmark_standalone import summarize

    def result(speed, error):
        return {
            "scene": "beam-mass-ratio",
            "warmup": 120,
            "stop": None,
            "steps_per_second": {"upstream": 800, "triton": speed},
            "triton": {"frames": 61, "steps": 240, "positions": {"peak_rms_mm": error, "final_rms_mm": 0.01}},
        }

    runs = [result(900, 0.02), result(100, 0.05), result(1000, 0.03)]
    report = summarize(runs)
    assert report["median_steps_per_second"]["triton"] == 900
    assert report["comparison"]["triton"]["speedup_over_upstream"] == 1.125
    assert report["comparison"]["triton"]["worst_peak_rms_mm"] == 0.05
    runs[0]["warmup"] = 30
    with pytest.raises(ValueError, match="timing boundaries"):
        summarize(runs)


def test_small_garment_error_is_reported_separately(tmp_path):
    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    points = np.zeros((2, 6, 3))
    common = {
        "saved_steps": [0, 10],
        "times": [0.0, 0.1],
        "body_positions": np.empty((2, 0, 3)),
        "component_id": [3, 3, 3, 7, 7, 7],
    }
    np.savez(a, positions=points, **common)
    points[1, 3:, 0] = 0.002
    np.savez(b, positions=points, **common)
    result = compare(a, b)["components"]
    assert result["3"]["peak_rms_mm"] == 0
    assert result["7"]["peak_rms_mm"] == pytest.approx(2)
    assert result["7"]["trajectory_rms_mm"] == pytest.approx(np.sqrt(2))
    np.savez(b, positions=points, **(common | {"component_id": [0] * 6}))
    with pytest.raises(ValueError, match="component_id"):
        compare(a, b)


def test_stretch_uses_rest_mesh_and_all_saved_frames(tmp_path):
    a, b, mesh = (tmp_path / name for name in ("a.npz", "b.npz", "garment.npz"))
    rest = np.eye(3)
    faces = [[2, 0, 1]]
    np.savez(mesh, rest=rest, triangles=faces)
    shared = {"saved_steps": [0, 10, 20], "times": [0, 0.1, 0.2], "body_positions": np.empty((3, 0, 3)), "faces": faces}
    initial = rest * 2
    spike = initial.copy()
    spike[2] = initial[0] + 5 * (rest[2] - rest[0])
    np.savez(a, positions=[initial, spike, initial], **shared)
    np.savez(b, positions=[initial, rest * 4, initial], **shared)
    stretch = compare(a, b, garment=mesh)["stretch"]
    assert stretch["candidate"] == {"peak_ratio": 5, "peak_step": 10, "peak_edge": [0, 2], "frames_over_4x": 1}
    assert stretch["reference"]["frames_over_4x"] == 0
    np.savez(mesh, rest=rest, triangles=[[0, 1, 2]])
    with pytest.raises(ValueError, match="triangles differ"):
        compare(a, b, garment=mesh)
