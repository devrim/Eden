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
