"""Pure-Python JSONL exporter converting recorded Eden episodes into Lean 4 audit records.

Kept free of ``torch`` / ``genesis`` imports so offline batch export can run on
lightweight CPU nodes without initializing a simulation runtime.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence


def _to_list(x: Any) -> Any:
    if hasattr(x, "detach"):
        return x.detach().cpu().tolist()
    if hasattr(x, "tolist"):
        return x.tolist()
    if isinstance(x, list):
        return [_to_list(item) for item in x]
    return x


def _q_milli(val: float) -> int:
    return int(round(float(val) * 1000.0))


def _q_vec3(v: Sequence[float], scale: float = 1000.0) -> list[int]:
    return [int(round(float(v[0]) * scale)), int(round(float(v[1]) * scale)), int(round(float(v[2]) * scale))]


def _upright_milli_from_wxyz(quat_wxyz: Sequence[float]) -> int:
    """Compute world-z alignment ``R_zz * 1000`` from a ``(w, x, y, z)`` quaternion."""
    w, x, y, z = (float(quat_wxyz[0]), float(quat_wxyz[1]), float(quat_wxyz[2]), float(quat_wxyz[3]))
    norm_sq = w * w + x * x + y * y + z * z
    if norm_sq <= 1e-12:
        return 1000
    r_zz = 1.0 - 2.0 * (x * x + y * y) / norm_sq
    return int(round(r_zz * 1000.0))


def _unit_quat_milli(quat_wxyz: Sequence[float]) -> list[int]:
    """Normalize a ``(w, x, y, z)`` quaternion and quantize to exact integer milli-units."""
    w, x, y, z = (float(quat_wxyz[0]), float(quat_wxyz[1]), float(quat_wxyz[2]), float(quat_wxyz[3]))
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if norm <= 1e-12:
        return [1000, 0, 0, 0]
    return [
        int(round((w / norm) * 1000.0)),
        int(round((x / norm) * 1000.0)),
        int(round((y / norm) * 1000.0)),
        int(round((z / norm) * 1000.0)),
    ]


def _unit_normal_milli(vec: Sequence[float]) -> list[int]:
    vx, vy, vz = float(vec[0]), float(vec[1]), float(vec[2])
    norm = math.sqrt(vx * vx + vy * vy + vz * vz)
    if norm <= 1e-12:
        return [0, 0, 1000]
    return [int(round((vx / norm) * 1000.0)), int(round((vy / norm) * 1000.0)), int(round((vz / norm) * 1000.0))]


def _resolve_nested(episode: Any, path: str) -> Any | None:
    """Read a full ``(T, ...)`` sequence from an ``EpisodeData`` or a plain dict.

    ``EpisodeData.get(key)`` defaults to ``index=0`` (timestep 0 only), so for
    ``EpisodeData`` instances we traverse ``episode.data`` directly.
    """
    root = (
        episode.data
        if (not isinstance(episode, Mapping) and hasattr(episode, "data") and isinstance(episode.data, Mapping))
        else episode
    )
    if isinstance(root, Mapping):
        if path in root:
            return root[path]
        cur: Any = root
        for part in path.split("/"):
            if isinstance(cur, Mapping) and part in cur:
                cur = cur[part]
            else:
                return None
        return cur
    return None


def episode_to_audit_record(
    episode: Any,
    *,
    episode_id: str,
    target_link_range: tuple[int, int] | None = None,
    link_roles: Mapping[int, tuple[str, str]] | None = None,
    default_other_role: str = "support_surface",
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Convert one recorded Eden episode into an ``eden-verify`` JSON-serializable dict.

    Parameters
    ----------
    episode:
        An Eden ``EpisodeData`` or nested dict containing ``physics_audit/*`` arrays
        with leading time dimension ``T``.
    episode_id:
        Identifier written to the ``episode_id`` field.
    target_link_range:
        Inclusive-exclusive ``(link_start, link_start + num_links)`` of the audited
        target entity in Genesis's global link indexing. Used to orient ``force_a`` vs
        ``force_b`` so ``force_world_mn`` always points *onto* the target body and to
        identify the contacting partner link.
    link_roles:
        Optional mapping ``global_link_idx -> (role, link_id)`` where ``role`` is one
        of ``"manipulator"``, ``"support_surface"``, or ``"obstacle"``. Works uniformly
        for parallel-jaw pads, 5-finger dexterous links, and humanoid feet/torso.
    default_other_role:
        Fallback role for partner links absent from ``link_roles``.
    config:
        Optional trusted ``AuditConfig`` dict embedded in the episode record.
    """
    pos_seq = _to_list(_resolve_nested(episode, "physics_audit/pos"))
    next_pos_seq = _to_list(_resolve_nested(episode, "physics_audit/next_pos"))
    vel_seq = _to_list(_resolve_nested(episode, "physics_audit/vel"))
    next_vel_seq = _to_list(_resolve_nested(episode, "physics_audit/next_vel"))
    dt_seq = _to_list(_resolve_nested(episode, "physics_audit/dt"))

    if pos_seq is None or next_pos_seq is None or vel_seq is None or next_vel_seq is None:
        raise KeyError(
            "Episode is missing required 'physics_audit/{pos,next_pos,vel,next_vel}' keys. "
            "Record the rollout with PhysicsAuditRecorder enabled."
        )

    ang_seq = _to_list(_resolve_nested(episode, "physics_audit/ang"))
    next_ang_seq = _to_list(_resolve_nested(episode, "physics_audit/next_ang"))
    quat_seq = _to_list(_resolve_nested(episode, "physics_audit/quat"))
    torque_seq = _to_list(_resolve_nested(episode, "physics_audit/max_joint_torque"))
    work_seq = _to_list(_resolve_nested(episode, "physics_audit/actuator_work"))

    c_pos_seq = _to_list(_resolve_nested(episode, "physics_audit/contacts/position"))
    c_fa_seq = _to_list(_resolve_nested(episode, "physics_audit/contacts/force_a"))
    c_fb_seq = _to_list(_resolve_nested(episode, "physics_audit/contacts/force_b"))
    c_ta_seq = _to_list(_resolve_nested(episode, "physics_audit/contacts/torque_a"))
    c_tb_seq = _to_list(_resolve_nested(episode, "physics_audit/contacts/torque_b"))
    c_la_seq = _to_list(_resolve_nested(episode, "physics_audit/contacts/link_a"))
    c_lb_seq = _to_list(_resolve_nested(episode, "physics_audit/contacts/link_b"))
    c_mask_seq = _to_list(_resolve_nested(episode, "physics_audit/contacts/valid_mask"))
    c_pen_seq = _to_list(_resolve_nested(episode, "physics_audit/contacts/penetration"))
    c_norm_seq = _to_list(_resolve_nested(episode, "physics_audit/contacts/normal"))

    link_roles = link_roles or {}
    num_steps = len(pos_seq)
    steps: list[dict[str, Any]] = []

    for t in range(num_steps):
        dt_val = (
            dt_seq[t][0]
            if (dt_seq is not None and isinstance(dt_seq[t], list))
            else (dt_seq[t] if dt_seq is not None else 0.02)
        )
        step_contacts: list[dict[str, Any]] = []

        if c_pos_seq is not None and c_fa_seq is not None and c_mask_seq is not None:
            for k, is_valid in enumerate(c_mask_seq[t]):
                if not bool(is_valid):
                    continue
                la = int(c_la_seq[t][k]) if c_la_seq is not None else -1
                lb = int(c_lb_seq[t][k]) if c_lb_seq is not None else -1

                target_is_a = True
                if target_link_range is not None:
                    lo, hi = target_link_range
                    if lo <= lb < hi and not (lo <= la < hi):
                        target_is_a = False

                partner_link = lb if target_is_a else la
                force_vec = c_fa_seq[t][k] if (target_is_a or c_fb_seq is None) else c_fb_seq[t][k]
                torque_vec = (
                    c_ta_seq[t][k]
                    if (target_is_a and c_ta_seq is not None)
                    else (c_tb_seq[t][k] if (not target_is_a and c_tb_seq is not None) else [0.0, 0.0, 0.0])
                )

                role, link_id = link_roles.get(partner_link, (default_other_role, f"link_{partner_link}"))
                if c_norm_seq is not None:
                    raw_n = c_norm_seq[t][k]
                    normal_milli = _unit_normal_milli(raw_n if target_is_a else [-raw_n[0], -raw_n[1], -raw_n[2]])
                else:
                    normal_milli = _unit_normal_milli(force_vec)

                pen_mm = _q_milli(c_pen_seq[t][k]) if c_pen_seq is not None else 0

                step_contacts.append(
                    {
                        "active": True,
                        "role": role,
                        "link_id": link_id,
                        "position_mm": _q_vec3(c_pos_seq[t][k], 1000.0),
                        "normal_milli": normal_milli,
                        "penetration_mm": pen_mm,
                        "force_world_mn": _q_vec3(force_vec, 1000.0),
                        "contact_torque_mn_mm": _q_vec3(torque_vec, 1_000_000.0),
                    }
                )

        max_trq = (
            torque_seq[t][0]
            if (torque_seq is not None and isinstance(torque_seq[t], list))
            else (torque_seq[t] if torque_seq is not None else 0.0)
        )
        work_val = (
            work_seq[t][0]
            if (work_seq is not None and isinstance(work_seq[t], list))
            else (work_seq[t] if work_seq is not None else 0.0)
        )

        steps.append(
            {
                "step_idx": t,
                "dt_ms": _q_milli(dt_val),
                "obj_pos_mm": _q_vec3(pos_seq[t], 1000.0),
                "obj_next_pos_mm": _q_vec3(next_pos_seq[t], 1000.0),
                "obj_vel_mm_s": _q_vec3(vel_seq[t], 1000.0),
                "obj_next_vel_mm_s": _q_vec3(next_vel_seq[t], 1000.0),
                "obj_quat_milli": _unit_quat_milli(quat_seq[t]) if quat_seq is not None else [1000, 0, 0, 0],
                "obj_ang_vel_mrad_s": _q_vec3(ang_seq[t], 1000.0) if ang_seq is not None else [0, 0, 0],
                "obj_next_ang_vel_mrad_s": _q_vec3(next_ang_seq[t], 1000.0) if next_ang_seq is not None else [0, 0, 0],
                "upright_milli": _upright_milli_from_wxyz(quat_seq[t]) if quat_seq is not None else 1000,
                "max_joint_torque_mn_m": _q_milli(max_trq),
                "actuator_work_mj": _q_milli(work_val),
                "contacts": step_contacts,
                "separation_witnesses": [],
            }
        )

    record: dict[str, Any] = {"episode_id": episode_id, "steps": steps}
    if config is not None:
        record["config"] = dict(config)
    return record


def export_audit_jsonl(
    episodes: Sequence[tuple[str, Any]],
    output_path: str | Path,
    *,
    target_link_range: tuple[int, int] | None = None,
    link_roles: Mapping[int, tuple[str, str]] | None = None,
    default_other_role: str = "support_surface",
    config: Mapping[str, Any] | None = None,
) -> Path:
    """Export a batch of recorded Eden episodes to a JSONL file for ``eden-verify --jsonl``."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for episode_id, ep in episodes:
            rec = episode_to_audit_record(
                ep,
                episode_id=episode_id,
                target_link_range=target_link_range,
                link_roles=link_roles,
                default_other_role=default_other_role,
                config=config,
            )
            fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
    return out
