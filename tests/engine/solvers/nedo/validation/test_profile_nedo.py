"""Nsight kernel coverage for overlapping streams."""

import sqlite3

import pytest

from tests.engine.solvers.nedo.validation.profile_nedo import timeline


def test_timeline_merges_nested_and_overlapping_kernels(tmp_path):
    path = tmp_path / "capture.sqlite"
    with sqlite3.connect(path) as db:
        db.executescript("""
            CREATE TABLE StringIds(id INTEGER, value TEXT);
            INSERT INTO StringIds VALUES(1, 'contact'), (2, 'network');
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start INTEGER, end INTEGER, shortName INTEGER, deviceId INTEGER);
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES
                (0, 4000000, 1, 0), (1000000, 2000000, 2, 0), (3000000, 6000000, 1, 0), (8000000, 10000000, 2, 0);
        """)
    result = timeline(path, 2)
    assert result["kernels_per_step"] == 2
    assert result["span_ms_per_step"] == 5
    assert result["kernel_busy_ms_per_step"] == 4
    assert result["gap_ms_per_step"] == 1
    assert result["kernel_ms_per_step_including_overlap"] == {"contact": 3.5, "network": 1.5}
    with pytest.raises(ValueError, match="at least one"):
        timeline(path, 0)
