"""Tests for ``PhysicsAuditRecorder`` and the Lean 4 JSONL exporter."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

# Pure-Python exporter helpers do not require a built Genesis scene, so unit tests
# for JSONL serialization run even in lightweight environments.
import importlib.util

_EXPORT_SPEC = importlib.util.spec_from_file_location(
    "physics_audit_export",
    Path(__file__).resolve().parents[4] / "eden" / "managers" / "terms" / "recorders" / "physics_audit_export.py",
)
assert _EXPORT_SPEC is not None and _EXPORT_SPEC.loader is not None
_EXPORT_MOD = importlib.util.module_from_spec(_EXPORT_SPEC)
_EXPORT_SPEC.loader.exec_module(_EXPORT_MOD)
episode_to_audit_record = _EXPORT_MOD.episode_to_audit_record
export_audit_jsonl = _EXPORT_MOD.export_audit_jsonl


def _sample_episode_dict(
    *,
    swap_ab: bool = False,
    quat_wxyz: list[float] | None = None,
) -> dict:
    """Build a synthetic 2-step episode matching ``PhysicsAuditRecorder``'s tensor layout."""
    q = quat_wxyz or [1.0, 0.0, 0.0, 0.0]
    # Target entity occupies global link 10; left_pad = 2, right_pad = 3, table = 0.
    la = [10, 10, 10] if not swap_ab else [2, 3, 0]
    lb = [2, 3, 0] if not swap_ab else [10, 10, 10]
    forces_on_target = [
        [0.0, 10.0, 2.452],
        [0.0, -10.0, 2.451],
        [0.0, 0.0, 0.0],
    ]
    forces_opposite = [[-f[0], -f[1], -f[2]] for f in forces_on_target]
    fa = forces_on_target if not swap_ab else forces_opposite
    fb = forces_opposite if not swap_ab else forces_on_target
    normals = [
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
    ]
    raw_normals = normals if not swap_ab else [[-n[0], -n[1], -n[2]] for n in normals]
    return {
        "physics_audit": {
            "dt": [[0.02], [0.02]],
            "pos": [[0.15, 0.0, 0.15], [0.154, 0.0, 0.15]],
            "next_pos": [[0.154, 0.0, 0.15], [0.158, 0.0, 0.15]],
            "vel": [[0.2, 0.0, 0.0], [0.2, 0.0, 0.0]],
            "next_vel": [[0.2, 0.0, 0.0], [0.2, 0.0, 0.0]],
            "ang": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            "next_ang": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            "quat": [q, q],
            "max_joint_torque": [[24.0], [24.0]],
            "actuator_work": [[0.05], [0.05]],
            "contacts": {
                "position": [
                    [[0.15, -0.05, 0.15], [0.15, 0.05, 0.15], [0.0, 0.0, 0.0]],
                    [[0.154, -0.05, 0.15], [0.154, 0.05, 0.15], [0.0, 0.0, 0.0]],
                ],
                "force_a": [fa, fa],
                "force_b": [fb, fb],
                "link_a": [la, la],
                "link_b": [lb, lb],
                "valid_mask": [[True, True, False], [True, True, False]],
                "penetration": [[0.001, 0.001, 0.0], [0.001, 0.001, 0.0]],
                "normal": [raw_normals, raw_normals],
            },
        }
    }


def test_episode_to_audit_record_quantizes_and_filters_padded_contacts():
    link_roles = {
        2: ("manipulator", "left_pad"),
        3: ("manipulator", "right_pad"),
        0: ("support_surface", "table"),
    }
    rec = episode_to_audit_record(
        _sample_episode_dict(),
        episode_id="demo_0",
        target_link_range=(10, 11),
        link_roles=link_roles,
    )
    assert rec["episode_id"] == "demo_0"
    assert len(rec["steps"]) == 2
    s0 = rec["steps"][0]
    assert s0["dt_ms"] == 20
    assert s0["obj_pos_mm"] == [150, 0, 150]
    assert s0["obj_vel_mm_s"] == [200, 0, 0]
    assert s0["max_joint_torque_mn_m"] == 24000
    assert s0["actuator_work_mj"] == 50
    assert s0["obj_quat_milli"] == [1000, 0, 0, 0]
    assert s0["upright_milli"] == 1000
    # Invalid 3rd padded contact slot must be dropped.
    assert len(s0["contacts"]) == 2
    assert s0["contacts"][0]["link_id"] == "left_pad"
    assert s0["contacts"][0]["role"] == "manipulator"
    assert s0["contacts"][0]["force_world_mn"] == [0, 10000, 2452]
    assert s0["contacts"][0]["normal_milli"] == [0, 1000, 0]


def test_episode_to_audit_record_canonicalizes_swapped_ab_contact_orientation():
    link_roles = {2: ("manipulator", "thumb_tip"), 3: ("manipulator", "index_tip")}
    rec_normal = episode_to_audit_record(
        _sample_episode_dict(swap_ab=False),
        episode_id="a",
        target_link_range=(10, 11),
        link_roles=link_roles,
    )
    rec_swapped = episode_to_audit_record(
        _sample_episode_dict(swap_ab=True),
        episode_id="b",
        target_link_range=(10, 11),
        link_roles=link_roles,
    )
    assert rec_swapped["steps"][0]["contacts"] == rec_normal["steps"][0]["contacts"]


def test_upright_milli_tracks_humanoid_tilt():
    # 30-degree pitch tilt -> cos(30 deg) ≈ 0.866 -> upright_milli ≈ 866.
    half = math.radians(30.0) / 2.0
    quat_30deg = [math.cos(half), 0.0, math.sin(half), 0.0]
    rec = episode_to_audit_record(
        _sample_episode_dict(quat_wxyz=quat_30deg),
        episode_id="humanoid_tilt",
    )
    assert abs(rec["steps"][0]["upright_milli"] - 866) <= 1
    assert rec["steps"][0]["obj_quat_milli"] == [966, 0, 259, 0]


def test_export_audit_jsonl_writes_valid_lines(tmp_path: Path):
    out = export_audit_jsonl(
        [("ep_0", _sample_episode_dict()), ("ep_1", _sample_episode_dict(swap_ab=True))],
        tmp_path / "audit.jsonl",
        target_link_range=(10, 11),
        link_roles={2: ("manipulator", "left_pad"), 3: ("manipulator", "right_pad")},
    )
    lines = out.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    parsed = [json.loads(line) for line in lines]
    assert [p["episode_id"] for p in parsed] == ["ep_0", "ep_1"]


def test_missing_physics_audit_keys_raises_clear_error():
    with pytest.raises(KeyError, match="PhysicsAuditRecorder"):
        episode_to_audit_record({}, episode_id="bad")


# ---------------------------------------------------------------------------
# Full Eden EnvBase + RecorderManager integration tests (require Genesis/torch)
# ---------------------------------------------------------------------------

try:
    import eden  # noqa: F401
    import torch

    from eden.managers.recorder_manager import RecorderManager
    from eden.managers.terms.recorders import PhysicsAuditRecorder
    from eden.options import BoxOptions, EnvOptions, PlaneOptions, RecorderManagerOptions, SceneOptions
    from eden.utils.configs import EdenConfig
    from tests.support.envs import build_env

    _HAS_EDEN_RUNTIME = True
except Exception:
    _HAS_EDEN_RUNTIME = False


@pytest.mark.skipif(not _HAS_EDEN_RUNTIME, reason="Genesis/torch runtime not installed")
def test_physics_audit_recorder_records_solver_frame_and_contacts(tmp_path: Path):
    env = build_env(
        EdenConfig(
            env_options=EnvOptions(num_envs=2),
            scene_options=SceneOptions(
                plane=PlaneOptions(),
                box=BoxOptions(size=(0.1, 0.1, 0.1), default_root_pos=(0.0, 0.0, 0.05)),
            ),
        ),
        reset=True,
    )
    built_with = env.recorder_manager
    recorder = RecorderManager(
        env=env,
        options=RecorderManagerOptions(
            dataset_export_dir_path=str(tmp_path),
            dataset_filename="physics_audit",
            audit=PhysicsAuditRecorder.configure(
                target_entity_name="box",
                robot_entity_name="box",
                include_actuator_work=False,
            ),
        ),
    )
    env.recorder_manager = recorder
    try:
        env.reset()
        recorder.start_recording()
        for _ in range(3):
            env.step()
        recorder.end_recording()

        episode = recorder.load_episode("demo_0", device=env.device)
        assert episode.size("physics_audit/pos") == 3
        assert episode.size("physics_audit/next_vel") == 3
        rec = episode_to_audit_record(episode, episode_id="demo_0")
        assert len(rec["steps"]) == 3
        assert rec["steps"][0]["dt_ms"] == int(round(env.dt * 1000.0))
    finally:
        recorder.close()
        env.recorder_manager = built_with
