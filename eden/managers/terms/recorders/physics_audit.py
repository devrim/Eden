"""Recorder term capturing 6D rigid-body physics audit witnesses.

All poses and velocities are recorded in Genesis's solver / principal CoM frame
(``relative=False``) so linear and angular momentum balances agree with the
rigid-body integrator without an ``ω × d`` frame-offset mismatch.
"""

from __future__ import annotations

import torch

from eden.managers.recorder_manager import RECORDER_TERM_REGISTRY, RecorderTerm
from eden.managers.terms.recorders.physics_audit_export import (
    episode_to_audit_record,
    export_audit_jsonl,
)

__all__ = [
    "PhysicsAuditRecorder",
    "episode_to_audit_record",
    "export_audit_jsonl",
]


@RECORDER_TERM_REGISTRY.register()
class PhysicsAuditRecorder(RecorderTerm):
    """Record 6D rigid-body states, torques, and contacts for physics auditing.

    Captures per-step witnesses under the ``physics_audit/`` namespace so that
    :func:`export_audit_jsonl` can serialize recorded episodes into exact SI
    milli-unit JSONL records for external verification (such as ``eden-verify``).

    Works across parallel-jaw manipulation, multi-finger dexterous hands, and
    humanoid locomotion: set ``target_entity_name`` to the manipulated object
    (or to ``"robot"`` for whole-body humanoid locomotion).

    Parameters
    ----------
    target_entity_name: str
        Entity whose 6D rigid-body momentum and contacts are audited. Must exist
        in ``env.entities``.
    robot_entity_name: str
        Actuated robot entity used to log peak joint torque and actuator mechanical
        work. Defaults to ``"robot"``.
    include_contacts: bool
        Record padded contact arrays via ``get_contacts(is_padded=True)`` (no GPU->CPU sync).
    include_angular: bool
        Record body-frame angular velocity ``get_ang(frame="body")`` and orientation
        quaternion for 6D Euler angular momentum and humanoid uprightness checks.
    include_actuator_work: bool
        Record per-step peak joint torque magnitude and mechanical work ``Σ τ · Δq``.
    """

    target_entity_name: str = "object"
    robot_entity_name: str = "robot"
    include_contacts: bool = True
    include_angular: bool = True
    include_actuator_work: bool = True

    def build(self) -> None:
        self._target = self.resolve_entity(self.target_entity_name)
        self._robot = self.resolve_entity(self.robot_entity_name)
        self._pre_step_dofs_pos: torch.Tensor | None = None

    def reset(self, envs_idx: torch.Tensor | None = None) -> None:
        self._pre_step_dofs_pos = None

    def record_post_reset(self, envs_idx: torch.Tensor | None = None) -> dict[str, torch.Tensor | dict]:
        pos = self._target.get_pos(envs_idx=envs_idx, relative=False).clone()
        n = pos.shape[0]
        dt = torch.full((n, 1), float(self._env.dt), dtype=pos.dtype, device=pos.device)
        initial: dict[str, torch.Tensor] = {
            "dt": dt,
            "pos": pos,
            "vel": self._target.get_vel(envs_idx=envs_idx, frame="world").clone(),
        }
        if self.include_angular:
            initial["quat"] = self._target.get_quat(envs_idx=envs_idx, relative=False).clone()
            initial["ang"] = self._target.get_ang(envs_idx=envs_idx, frame="body").clone()
        return {"physics_audit": {"initial_state": initial}}

    def record_pre_step(self) -> dict[str, torch.Tensor | dict]:
        pos = self._target.get_pos(relative=False).clone()
        dt = torch.full((pos.shape[0], 1), float(self._env.dt), dtype=pos.dtype, device=pos.device)
        out: dict[str, torch.Tensor] = {
            "dt": dt,
            "pos": pos,
            "vel": self._target.get_vel(frame="world").clone(),
        }
        if self.include_angular:
            out["quat"] = self._target.get_quat(relative=False).clone()
            out["ang"] = self._target.get_ang(frame="body").clone()
        if self.include_actuator_work and hasattr(self._robot, "get_dofs_pos"):
            self._pre_step_dofs_pos = self._robot.get_dofs_pos().clone()
        return {"physics_audit": out}

    def record_post_step(self) -> dict[str, torch.Tensor | dict]:
        out: dict[str, torch.Tensor | dict] = {
            "next_pos": self._target.get_pos(relative=False).clone(),
            "next_vel": self._target.get_vel(frame="world").clone(),
        }
        if self.include_angular:
            out["next_quat"] = self._target.get_quat(relative=False).clone()
            out["next_ang"] = self._target.get_ang(frame="body").clone()

        if self.include_actuator_work and hasattr(self._robot, "get_dofs_control_force"):
            tau = self._robot.get_dofs_control_force().clone()
            out["max_joint_torque"] = tau.abs().amax(dim=-1, keepdim=True)
            if self._pre_step_dofs_pos is not None and hasattr(self._robot, "get_dofs_pos"):
                dq = self._robot.get_dofs_pos() - self._pre_step_dofs_pos
                out["actuator_work"] = (tau * dq).sum(dim=-1, keepdim=True)
            else:
                out["actuator_work"] = torch.zeros((tau.shape[0], 1), dtype=tau.dtype, device=tau.device)

        if self.include_contacts and hasattr(self._target, "get_contacts"):
            raw = self._target.get_contacts(is_padded=True)
            contact_dict: dict[str, torch.Tensor] = {}
            for key in ("position", "force_a", "force_b", "torque_a", "torque_b", "link_a", "link_b", "valid_mask"):
                if key in raw and isinstance(raw[key], torch.Tensor):
                    contact_dict[key] = raw[key].clone()
            if "penetration" in raw and isinstance(raw["penetration"], torch.Tensor):
                contact_dict["penetration"] = raw["penetration"].clone()
            if "normal" in raw and isinstance(raw["normal"], torch.Tensor):
                contact_dict["normal"] = raw["normal"].clone()
            if contact_dict:
                out["contacts"] = contact_dict

        return {"physics_audit": out}
