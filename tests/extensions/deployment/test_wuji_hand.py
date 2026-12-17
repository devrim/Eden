"""``WujiHandDeployment`` on a built Wuji hand env, over a scripted transport; the SDK transports over fake SDKs.

Two properties of the hands shape this backend: both SDKs speak 20 angles in one finger-major order
whatever the side, so the backend scatters the deployment DOF order into it; and gains are
programmed once at connect, so every option that acts through per-command gains is refused.
"""

from __future__ import annotations

import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from eden.extensions.deployment import resolve_deployment_for
from eden.extensions.deployment import wuji_hand as wh
from eden.extensions.deployment.utils.state import RobotCommand
from eden.options.robots.wuji_hand1 import WujiHand1_L, WujiHand1_R
from eden.options.robots.wuji_hand2_2 import WujiHand2_2_L, WujiHand2_2_R, WujiHand2_2Skeleton_L
from eden.utils.string import resolve_matching_names_values
from tests.support.deploy import ScriptedHandTransport, assert_dofs_looked_up_by_name, deployments, robot_env

N = wh.NUM_JOINTS
# Reversed: both naming schemes are declared in SDK order, so only a permuted deployment order makes
# the scatter observable.
H1_DOFS = list(reversed(WujiHand1_R().dofs_name))
H2_DOFS = list(reversed(WujiHand2_2_L().dofs_name))


def _command(dofs_pos) -> RobotCommand:
    zeros = np.zeros(N)
    return RobotCommand(dofs_pos=np.asarray(dofs_pos, dtype=np.float64), dofs_vel=zeros, dofs_torque=zeros)


@pytest.fixture(scope="module")
def envs():
    """``envs(generation)``: a right Hand 1, a left or a right Hand 2 env, built on first use.

    ``hand2_uncalibrated`` is the left Hand 2 as a ``config.json`` saved before the Wuji Hand 2 calibration rebuilds
    it: kp 50, kd 5 and 5 N·m force limits on every joint.
    """
    robots = {
        "hand1": lambda: WujiHand1_R(dofs_name=H1_DOFS),
        "hand2": lambda: WujiHand2_2_L(dofs_name=H2_DOFS),
        "hand2_right": lambda: WujiHand2_2_R(dofs_name=list(reversed(WujiHand2_2_R().dofs_name))),
        "hand2_uncalibrated": lambda: WujiHand2_2_L(
            dofs_name=H2_DOFS,
            default_dofs_kp={"*": 50.0},
            default_dofs_kd={"*": 5.0},
            default_dofs_force_limits={"*": 5.0},
        ),
    }
    built = {}

    def get(generation):
        if generation not in built:
            built[generation] = robot_env(robots[generation]())
        return built[generation]

    return get


def _deployer(generation):
    @pytest.fixture(name=generation)
    def fixture(envs):
        """``make(transport=None, cls=WujiHandDeployment, **options)``: a deployment on this env, on ``transport``."""
        with deployments(envs(generation)) as make:
            yield lambda transport=None, cls=wh.WujiHandDeployment, **opts: _connected(make(cls, **opts), transport)

    return fixture


hand1, hand2, hand2_right = _deployer("hand1"), _deployer("hand2"), _deployer("hand2_right")
hand2_uncalibrated = _deployer("hand2_uncalibrated")


def _connected(dep, transport):
    if transport is not None:
        dep.use_transport(transport)
        dep.connect()
    return dep


# --- the joint table (no env) ----------------------------------------------------------------


@pytest.mark.parametrize("robot_cls", [WujiHand1_R, WujiHand1_L, WujiHand2_2_R, WujiHand2_2_L])
def test_every_wuji_robot_maps_onto_each_sdk_joint_once_in_declaration_order(robot_cls):
    assert [wh.WUJI_JOINT_IDX[name] for name in robot_cls().dofs_name] == list(range(N))


def test_sdk_joint_ids_map_finger_major():
    # wuji_sdk nids are 1-based with stride 5 per finger; the fifth node of a finger is not a joint.
    assert [wh._nid_index(n) for n in (1, 4, 5, 6, 24, 25)] == [0, 3, None, 4, 19, None]
    # Both naming schemes name the same joint (upstream ``WUJI_HAND2_TASK_NAMES``).
    assert wh.WUJI_JOINT_IDX["r_index_finger_mcp_abd"] == wh.WUJI_JOINT_IDX["right_finger2_joint2"] == 5


@pytest.mark.parametrize("robot_cls", [WujiHand1_R, WujiHand2_2_R, WujiHand2_2Skeleton_L])
def test_wuji_robots_resolve_to_this_backend(robot_cls):
    assert resolve_deployment_for(robot_cls()) is wh.WujiHandDeployment


# --- construction ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("robot", "side", "generation"),
    [("hand1", "right", "hand1"), ("hand2", "left", "hand2"), ("hand2_right", "right", "hand2")],
)
def test_side_and_generation_come_from_the_robot(request, robot, side, generation):
    dep = request.getfixturevalue(robot)()
    assert (dep.side, dep.hand) == (side, generation)


def test_an_unrecognised_robot_must_name_its_generation(hand1, monkeypatch):
    monkeypatch.setattr(wh, "_WujiHand1", type("NotThisRobot", (), {}))
    with pytest.raises(ValueError, match=r"configure\(hand='hand1'\)"):
        hand1()
    assert hand1(hand="hand1").hand == "hand1"


def test_mixed_sides_are_refused_naming_the_joints(hand1, monkeypatch):
    monkeypatch.setitem(wh._JOINT_SIDE, H1_DOFS[0], "left")
    with pytest.raises(ValueError, match="mixes right- and left-hand joints"):
        hand1()


def test_a_joint_mapped_twice_names_the_duplicate_and_the_gap(hand1, monkeypatch):
    monkeypatch.setitem(wh.WUJI_JOINT_IDX, "right_finger5_joint4", 0)  # thumb joint1's slot, twice
    with pytest.raises(ValueError, match=r"SDK joints \[19\] have no joint") as exc:
        hand1()
    assert "right_finger1_joint1" in str(exc.value) and "right_finger5_joint4" in str(exc.value)


@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({"stream_mode": "Thread"}, r"stream_mode='Thread' is not one of \('sync', 'thread'\)"),
        ({"hand": "Hand2"}, r"hand='Hand2' is not one of"),
        ({"servo_hz": 0.0}, "servo_hz must be a positive number"),
        ({"effort_limit_a": -1.0}, "effort_limit_a must be a positive number"),
        ({"vel_lowpass_hz": 0.0}, "vel_lowpass_hz must be a positive number"),
        ({"init_dofs_kp_scale": 0.5}, "init_dofs_kp_scale=0.5"),
        ({"disable_joints": ("l_thumb_*",)}, "Remove disable_joints"),
        ({"kp": 2.0, "deploy_kp_kd_scale": 0.5}, "leave deploy_kp_kd_scale at 1.0"),
        ({"kp": {"l_thumb_.*": 1.0, "l_(index|middle|ring)_finger_.*": 1.0, "l_pinky_mcp.*": 1.0}}, "l_pinky_dip"),
    ],
    ids=[
        "stream_mode",
        "hand",
        "servo_hz",
        "effort_limit",
        "vel_lowpass",
        "init_gain_scale",
        "disable_joints",
        "gains_and_scale",
        "gains_leave_a_joint_out",
    ],
)
def test_option_values_are_checked_at_construction(hand2, options, match):
    with pytest.raises(ValueError, match=match):
        hand2(**options)


@pytest.mark.parametrize(
    "options", [{"deploy_kp_kd_scale": 0.5}, {"kp": 1.0}, {"kd": {".*": 0.1}}], ids=["scale", "kp", "kd"]
)
def test_hand1_refuses_gains_it_cannot_receive(hand1, options):
    with pytest.raises(ValueError, match=r"configure\(effort_limit_a=0\.3\)"):
        hand1(**options)


# --- gains -----------------------------------------------------------------------------------


def _nominal_sdk(field: str) -> np.ndarray:
    """Hand 2's ``default_dofs_<field>`` resolved over its joints, in SDK order (its ``dofs_name`` order)."""
    options = WujiHand2_2_L()
    _, names, values = resolve_matching_names_values(getattr(options, f"default_dofs_{field}"), options.dofs_name)
    assert names == options.dofs_name
    return np.array(values)


def _limit_warnings(caplog) -> list[str]:
    return [r.message for r in caplog.records if "torque limit is not" in r.message]


def test_hand2_programs_the_robots_joint_space_gains_and_trained_force_limits(hand2, eden_caplog):
    """MIT_V2 takes N·m/rad and N·m, so the hand gets exactly the gains and torque ceiling the policy trained with."""
    dep = hand2(deploy_kp_kd_scale=0.5)
    gains = dep._make_transport().gains
    np.testing.assert_allclose(gains.kp, 0.5 * _nominal_sdk("kp"))
    np.testing.assert_allclose(gains.kd, 0.5 * _nominal_sdk("kd"))
    np.testing.assert_allclose(gains.effort_limit, _nominal_sdk("force_limits"))
    np.testing.assert_allclose(dep.to_sdk(dep.programmed_torque_limit()), gains.effort_limit)
    assert not _limit_warnings(eden_caplog)


def test_hand2_names_the_torque_an_explicit_current_limit_costs(hand2, eden_caplog):
    gains = hand2(effort_limit_a=1.0)._make_transport().gains
    np.testing.assert_allclose(gains.effort_limit, _nominal_sdk("force_limits") / 1.5)  # trained at 1.5 A
    (warning,) = _limit_warnings(eden_caplog)
    assert "on 20 of 20 joints" in warning
    assert "l_pinky_mcp_flex (trained 0.669 N·m, hand 0.446 N·m, 67%)" in warning  # 0.4461 N·m/A at 1.5 A, then 1 A
    assert "effort_limit_a=1 A" in warning

    eden_caplog.clear()
    hand2(effort_limit_a=1.5)
    assert not _limit_warnings(eden_caplog), "1.5 A is the current the robot's force limits are derived from"


def test_a_pre_calibration_checkpoint_is_refused_before_it_reaches_the_hand(hand2_uncalibrated):
    """Its config.json trained at 5 N·m on every joint: far above 1.5 A through any of the hand's motors."""
    with pytest.raises(
        ValueError,
        match=r"default_dofs_force_limits would give .* above 1.5 A .* on 20 of 20 joints: "
        r"\['l_thumb_cmc_flex \(5 N·m, ceiling 0.62 N·m\)'.*before the Wuji Hand 2 calibration.*retrain it",
    ):
        hand2_uncalibrated()


def test_an_explicit_current_above_wujis_highest_configuration_is_refused(hand2):
    with pytest.raises(ValueError, match=r"effort_limit_a=1.6 A would give .* on 20 of 20 joints.*1.5 or less"):
        hand2(effort_limit_a=1.6)
    hand2(effort_limit_a=1.5)  # Wuji's MIT_V2 base configuration: at the ceiling, not over it


def test_an_explicit_current_limit_needs_every_joints_motor_spec(hand2, monkeypatch):
    partial = {k: v for k, v in WujiHand2_2_L.dofs_spec.items() if "pinky" not in k}
    monkeypatch.setattr(WujiHand2_2_L, "dofs_spec", partial)
    hand2()  # the robot's force limits need no torque constant
    with pytest.raises(ValueError, match=r"effort_limit_a=1 A cannot become.*maps joints \[.*'l_pinky_dip'.*\] to no"):
        hand2(effort_limit_a=1.0)


def test_hand2_per_joint_gains_reach_the_sdk_in_its_order(hand2):
    kp = {name: float(i) for i, name in enumerate(WujiHand2_2_L().dofs_name)}  # SDK index as the value
    gains = hand2(kp=kp, kd=0.1)._make_transport().gains
    np.testing.assert_allclose(gains.kp, np.arange(N))
    assert gains.kd == [0.1] * N


@pytest.mark.parametrize(
    "options, kp, kd",
    [
        ({"deploy_kp_kd_scale": 0.5}, 0.5 * _nominal_sdk("kp"), 0.5 * _nominal_sdk("kd")),
        (
            {
                "kp": 2.0,
                "kd": {".*_(mcp|cmc)_flex": 0.06, ".*_(mcp|cmc)_abd": 0.05, ".*_(thumb_mcp|ip|pip|dip)": 0.04},
            },
            np.full(N, 2.0),
            np.array([0.06, 0.05, 0.04, 0.04] * 5),
        ),
    ],
    ids=["scaled_nominal", "explicit"],
)
def test_hand2_reports_the_gains_it_programs(hand2, options, kp, kd):
    """``eden deploy`` compares slots with these; MIT_V2's gains are already in the policy's units."""
    dep = hand2(**options)
    gains = dep._make_transport().gains
    programmed_kp, programmed_kd = dep.programmed_gains()
    np.testing.assert_allclose(dep.to_sdk(programmed_kp), kp)
    np.testing.assert_allclose(dep.to_sdk(programmed_kd), kd)
    np.testing.assert_allclose(gains.kp, kp)
    np.testing.assert_allclose(gains.kd, kd)


def test_hand1_reports_no_gains_its_position_loop_could_be_compared_by(hand1):
    dep = hand1()
    assert dep.programmed_gains() is None and dep.programmed_torque_limit() is None


def test_hand2_programs_wuji_sims_torque_limits(hand2_right):
    """wuji-sim's ``joint_torque_limit`` (1.5 A through each motor, given to 1e-3 N·m), in SDK order."""
    gains = hand2_right()._make_transport().gains
    wuji_sim = [0.620, 0.532, 0.332, 0.200] + [0.620, 0.251, 0.251, 0.251] * 3 + [0.669, 0.167, 0.167, 0.167]
    np.testing.assert_allclose(gains.effort_limit, wuji_sim, atol=7e-4)  # thumb IP: 1.5 A x 0.1329 = 0.19935


def test_a_hand2_robot_without_motor_specs_programs_its_gains_as_it_trained(hand2, monkeypatch):
    """No conversion is needed, so a spec-less robot needs no explicit gains; only a current limit has no torque."""
    monkeypatch.setattr(WujiHand2_2_L, "dofs_spec", {})
    dep = hand2()
    gains = dep._make_transport().gains
    robot = dep._env.entities["robot"]
    np.testing.assert_allclose(dep.from_sdk(gains.kp), robot.get_default_dofs_kp(dep.dofs_name)[0].cpu().numpy())
    np.testing.assert_allclose(
        dep.from_sdk(gains.effort_limit), robot.get_default_dofs_force_limits(dep.dofs_name)[0].cpu().numpy()
    )
    assert dep.programmed_gains() is not None
    with pytest.raises(ValueError, match=r"effort_limit_a=1 A cannot become an MIT_V2 torque limit.*unset"):
        hand2(effort_limit_a=1.0)


# --- the control tick ------------------------------------------------------------------------


def test_targets_are_scattered_to_the_sdk_and_reads_gathered_back(hand1):
    sdk = np.arange(N, dtype=np.float64) / 10.0
    transport = ScriptedHandTransport(reads=[sdk])
    dep = hand1(transport)
    assert dep.sdk_joint_names == WujiHand1_R().dofs_name  # what a transport names joints by
    dep.send_payload(_command(dep.from_sdk(sdk)))
    np.testing.assert_allclose(transport.sent[-1], sdk)
    np.testing.assert_allclose(dep.read_state().dofs_pos, sdk[::-1])  # deployment order is the SDK's, reversed


def test_velocity_is_a_finite_difference(hand1):
    dep = hand1(ScriptedHandTransport(reads=[np.zeros(N), np.full(N, 0.02)], clock=[1.0, 1.02]))
    np.testing.assert_array_equal(dep.read_state().dofs_vel, 0.0)  # nothing to difference yet
    np.testing.assert_allclose(dep.read_state().dofs_vel, 1.0)


def test_velocity_low_pass_and_a_stalled_clock(hand1):
    q0, q1 = np.zeros(N), np.full(N, 0.02)
    dep = hand1(ScriptedHandTransport(reads=[q0, q1, q1], clock=[1.0, 1.02, 1.02]), vel_lowpass_hz=100.0)
    dep.read_state()
    a = 0.02 / (0.02 + 1.0 / (2.0 * np.pi * 100.0))
    np.testing.assert_allclose(dep.read_state().dofs_vel, a)
    np.testing.assert_allclose(dep.read_state().dofs_vel, a)  # a stalled clock keeps the estimate, never divides
    dep.reset_velocity_filter()
    np.testing.assert_array_equal(dep._vel, 0.0)


def test_limits_clip_every_target_including_ease_goals(hand1):
    transport = ScriptedHandTransport()
    dep = hand1(transport, clip_targets_to_joint_limits=True)
    lower, upper = dep._lower, dep._upper
    dep.send_payload(_command(np.full(N, 50.0)))
    dep.ease_to(np.full(N, -50.0), duration_s=0.0, rate_hz=100.0)
    np.testing.assert_allclose(dep.from_sdk(transport.sent[-1]), upper)
    np.testing.assert_allclose(dep.from_sdk(transport.eased[-1]), lower)


def test_target_lpf_smooths_the_sent_targets(hand1):
    transport = ScriptedHandTransport()
    dep = hand1(transport, target_lpf=0.5)
    dep.send_payload(_command(np.zeros(N)))
    dep.send_payload(payload := _command(np.full(N, 0.2)))
    np.testing.assert_allclose(transport.sent, [np.zeros(N), np.full(N, 0.1)])  # warm start, then a*new+(1-a)*prev
    np.testing.assert_allclose(payload.dofs_pos, 0.1)  # a debug record logs what was sent


def test_init_ramps_from_the_first_measured_pose_to_the_default_and_holds(hand1):
    """Re-reading the pose each tick would chase a sagging finger; the start is latched once."""
    start, sagged = np.full(N, 0.4), np.full(N, 0.1)
    transport = ScriptedHandTransport(reads=[start, sagged])
    dep = hand1(transport, init_steps=4)
    dep.reset()  # boots in STOP, measuring the start pose
    dep.request_init()
    sent_before = len(transport.sent)
    for _ in range(6):
        dep.step(None)
    transport.sent = transport.sent[sent_before:]
    default = dep.default_dof_pos
    got = [dep.from_sdk(t) for t in transport.sent]
    for sent, alpha in zip(got, [0.0, 0.25, 0.5, 0.75, 1.0, 1.0], strict=True):
        np.testing.assert_allclose(sent, start + alpha * (default - start), atol=1e-12)


def test_step_reads_and_syncs_the_scene_before_publishing_commands(hand1):
    """The order the port's sim-to-sim runs were validated with: a command grades this tick's state."""
    calls = []

    class Recording(wh.WujiHandDeployment):
        def sync_scene(self) -> None:
            calls.append(("sync_scene", float(self.state.dofs_pos[0])))

        def _update_commands(self, advance_reference: bool) -> None:
            calls.append(("commands", int(self._env.episode_length_buf[0])))

    transport = ScriptedHandTransport(reads=[np.full(N, 0.3)])
    dep = hand1(transport, cls=Recording)
    dep.action_to_payload = lambda action: _command(np.full(N, 0.1))
    dep.request_start()
    dep.step(torch.zeros(N))  # the START tick holds
    calls.clear()
    clock0 = int(dep._env.episode_length_buf[0])

    dep.step(torch.zeros(N))
    np.testing.assert_allclose(transport.sent[-1], 0.1)
    # The scene is never stepped on this path: the episode clock advances here, once per tick.
    assert calls == [("sync_scene", 0.3), ("commands", clock0 + 1)]


@pytest.mark.parametrize(("stream_mode", "paced_by_the_base"), [("sync", False), ("thread", True)])
def test_sync_streaming_is_the_loop_pacing_so_the_rate_limiter_is_not_stacked_on_it(
    hand1, stream_mode, paced_by_the_base
):
    assert (hand1(sync=True, stream_mode=stream_mode)._rate is not None) is paced_by_the_base


def test_a_hand_fault_stops_the_run_before_anything_is_sent(hand1):
    transport = ScriptedHandTransport(fault="joint nid=3 error 0x0001")
    with pytest.raises(wh.DeployStop, match="nid=3"):
        hand1(transport).step(torch.zeros(N))
    assert transport.sent == []


def test_stop_on_fault_off_tolerates_a_hardware_fault(hand1):
    hand1(ScriptedHandTransport(fault="joint nid=3 error 0x0001"), stop_on_fault=False).check_safety()


@pytest.mark.parametrize(
    "move",
    [
        lambda dep: dep.check_safety(),
        lambda dep: (dep.request_init(), dep.step(None)),
        lambda dep: dep.step(None),
        lambda dep: dep.ease_to(np.zeros(N), 1.0, 100.0),
    ],
    ids=["policy_tick", "init", "hold", "ease_to"],
)
def test_stale_feedback_stops_every_motion_even_with_stop_on_fault_off(hand1, move):
    """A hand must never move on a frozen reading, whatever ``stop_on_fault`` says."""
    transport = ScriptedHandTransport(stale="feed stale")
    with pytest.raises(wh.DeployStop, match="feedback lost: feed stale"):
        move(hand1(transport, stop_on_fault=False))
    assert transport.sent == transport.eased == []


def test_a_limp_joint_stops_the_run_even_with_stop_on_fault_off(hand1):
    transport = ScriptedHandTransport(disabled="joints left Enabled: ['l_pinky_dip (Stopped)']")
    with pytest.raises(wh.DeployStop, match=r"stopped following commands: joints left Enabled.*l_pinky_dip"):
        hand1(transport, stop_on_fault=False).step(torch.zeros(N))
    assert transport.sent == []


@pytest.mark.parametrize("old", ["mit_kp", "mit_kd"])
def test_the_legacy_mit_gain_names_are_refused_by_name(old):
    """A value carried over from legacy MIT was in firmware units: refuse it rather than read it as N·m/rad."""
    with pytest.raises(ValueError, match=rf"{old}=3.0, but mit_kp / mit_kd are gone.*kp= / kd= in N·m/rad.*JOINT_GAIN"):
        wh.WujiHandDeployment.configure(**{old: 3.0})


def test_ease_to_checks_the_hand_before_every_waypoint(hand1):
    """Feedback lost after the ease has started stops it: the check is not only made up front."""
    transport = ScriptedHandTransport()
    answers = iter([None, "feed stale"])  # fresh for the up-front check, stale by the first waypoint
    transport.stale = lambda: next(answers)
    with pytest.raises(wh.DeployStop, match="feedback lost: feed stale"):
        hand1(transport).ease_to(np.zeros(N), 1.0, 100.0)
    assert transport.eased == []


def test_target_lpf_restarts_from_an_ease_goal(hand1):
    """The command after an ease filters from where the hand was eased to, not back toward the old target."""
    transport = ScriptedHandTransport()
    dep = hand1(transport, target_lpf=0.5)
    dep.send_payload(_command(np.zeros(N)))
    dep.ease_to(np.full(N, 0.4), duration_s=0.0, rate_hz=100.0)
    dep.send_payload(_command(np.full(N, 0.4)))
    np.testing.assert_allclose(transport.sent[-1], 0.4)  # not 0.2, half-way back to the pre-ease 0.0


def test_a_tick_with_nothing_to_send_holds_for_the_period(hand1):
    """In "sync" the send is the loop's only wait; a tick that sends nothing must still take one period."""
    transport = ScriptedHandTransport()
    dep = hand1(transport)
    dep.request_start()
    dep.step(None)  # the START tick holds
    transport.sent.clear()
    transport.holds = 0
    dep.step(None)  # no action, and nothing written through write_dofs_targets
    assert transport.sent == [] and transport.holds == 1


def test_reset_restarts_the_episode_clock_and_the_velocity_estimate(hand1):
    # step, step, then reset's read.
    transport = ScriptedHandTransport(reads=[np.zeros(N), np.full(N, 0.5), np.ones(N)])
    transport.times = [1.0, 1.02, 100.0]
    dep = hand1(transport)
    dep.action_to_payload = lambda action: _command(np.zeros(N))
    dep.request_start()
    dep.step(torch.zeros(N))
    dep.step(torch.zeros(N))
    assert int(dep._env.episode_length_buf[0]) > 0 and np.all(dep.state.dofs_vel > 0)
    dep.reset()
    assert int(dep._env.episode_length_buf[0]) == 0
    # The pose moved by 0.5 across the reset; differencing it across the reset is not a velocity.
    np.testing.assert_array_equal(dep.state.dofs_vel, 0.0)


def test_the_episode_clock_is_the_policys_and_starts_at_the_handover(hand1):
    """A warm-up gated on the clock (the reorient task's) must still be running at START, however long the
    operator held and INITed before it.
    """
    dep = hand1(ScriptedHandTransport(), init_steps=3)
    dep.reset()
    for _ in range(4):
        dep.step(None)  # STOP hold
    dep.request_init()
    for _ in range(5):
        dep.step(None)  # the INIT ramp, then its hold
    assert int(dep._env.episode_length_buf[0]) == 0, "nothing counts before START"

    dep.request_start()
    dep.action_to_payload = lambda action: _command(np.zeros(N))
    dep.step(torch.zeros(N))
    assert int(dep._env.episode_length_buf[0]) == 0, "the START tick holds; its read is the policy's first"
    dep.step(torch.zeros(N))
    assert int(dep._env.episode_length_buf[0]) == 1, "the first policy tick"
    dep.step(torch.zeros(N))
    dep.request_stop()
    dep.step(None)
    assert int(dep._env.episode_length_buf[0]) == 2, "STOP freezes it"
    dep.request_start()
    dep.step(torch.zeros(N))
    assert int(dep._env.episode_length_buf[0]) == 0, "and every START restarts it"


def test_a_transport_cannot_be_swapped_once_connected(hand1):
    dep = hand1(ScriptedHandTransport())
    with pytest.raises(RuntimeError, match="before connect"):
        dep.use_transport(ScriptedHandTransport())


def test_a_transport_must_stream_as_the_deployment_is_configured(hand1):
    with pytest.raises(ValueError, match=r"streams 'thread'.*stream_mode='sync'.*dep\.stream"):
        hand1(ScriptedHandTransport(stream=wh.StreamOptions(mode="thread")))


def test_close_releases_the_transport_even_when_teardown_raises(hand1, monkeypatch):
    transport = ScriptedHandTransport()
    dep = hand1(transport)
    monkeypatch.setattr(dep, "_dump_record", lambda: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError, match="disk full"):
        dep.close()
    assert not transport.connected


# --- streaming -------------------------------------------------------------------------------


class _Recorder(wh.HandTransport):
    """Streams for real, recording every write; a write takes ``write_s``, and the hand always reads zeros."""

    def __init__(self, write_s: float = 0.0, **stream):
        super().__init__(wh.StreamOptions(**{"mode": "sync", "servo_hz": 200.0, "interp_s": 0.02, **stream}))
        self.sent = []
        self.write_s = write_s

    def read(self):
        return np.zeros(N)

    def write(self, qpos):
        self.sent.append(qpos.copy())
        time.sleep(self.write_s)

    def disconnect(self):
        pass


def test_sync_streaming_interpolates_over_the_period():
    t = _Recorder()
    t.command(np.ones(N))
    # 4 sub-targets at 200 Hz over 20 ms, ending on the target (upstream run_policy's streaming).
    np.testing.assert_allclose([s[0] for s in t.sent], [0.25, 0.5, 0.75, 1.0])
    bad = np.zeros(N)
    bad[3] = np.inf
    with pytest.raises(ValueError, match=r"non-finite joint target for \['sdk\[3\]'\]"):
        t.command(bad)
    with pytest.raises(ValueError, match="20 joint angles"):
        t.command(np.ones(12))
    t.close()  # a reconnect streams from the pose it then measures, not from the last target
    t.sent.clear()
    t.command(np.ones(N))
    assert t.sent[0][0] == pytest.approx(0.25)


def test_sync_ticks_last_one_period_absorbing_the_time_between_commands():
    """Upstream anchors each period before inference, so inference must not lengthen the tick."""
    t = _Recorder(write_s=0.002, interp_s=0.1)
    t0 = time.monotonic()
    t.command(np.ones(N))
    time.sleep(0.03)  # inference
    t.command(np.zeros(N))
    assert time.monotonic() - t0 == pytest.approx(0.2, abs=0.015)
    t = _Recorder(interp_s=1 / 30)
    t.command(np.ones(N))
    assert len(t.sent) == 7  # round(200 Hz x 33.3 ms), not truncated to 6 sub-targets (30 ms)


def test_thread_streaming_ramps_then_holds_and_surfaces_a_write_error():
    t = _Recorder(mode="thread", servo_hz=1000.0, interp_s=0.01)
    t.command(np.ones(N))
    time.sleep(0.05)
    assert t.sent[-1][0] == pytest.approx(1.0)  # ramp over, holding the target
    assert 0.0 <= min(s[0] for s in t.sent) < 1.0

    def fail(qpos):
        raise OSError("bus down")

    t.write = fail
    time.sleep(0.02)
    with pytest.raises(RuntimeError, match="servo stream stopped: bus down"):
        t.command(np.ones(N))
    with pytest.raises(RuntimeError, match="servo stream stopped: bus down"):
        t.ease_to(np.zeros(N), 0.05, 100.0, "cosine")
    t.stop_servo()


def test_ease_profiles_are_checked():
    t = _Recorder(servo_hz=100.0)
    with pytest.raises(ValueError, match=r"one of \('cosine', 'smoothstep'\)"):
        t.ease_to(np.ones(N), 0.01, 100.0, "linear")
    assert t.sent == []
    t.ease_to(np.ones(N), 0.04, 100.0, "smoothstep")
    assert [round(float(s[0]), 3) for s in t.sent] == [0.156, 0.5, 0.844, 1.0]


def test_ease_to_stops_where_its_guard_raises():
    t = _Recorder(servo_hz=100.0)
    calls = []

    def guard():
        calls.append(len(t.sent))
        if len(calls) == 3:
            raise wh.DeployStop("hand feedback lost: feed stale")

    with pytest.raises(wh.DeployStop, match="feed stale"):
        t.ease_to(np.ones(N), 0.04, 100.0, "smoothstep", guard=guard)
    assert calls == [0, 1, 2]  # before every waypoint
    assert [round(float(s[0]), 3) for s in t.sent] == [0.156, 0.5]
    t.sent.clear()
    t.command(np.ones(N))  # streams on from the last waypoint written, not from the unreached goal
    np.testing.assert_allclose([s[0] for s in t.sent], [0.75, 1.0])


def test_hold_restreams_the_last_target_for_one_period():
    t = _Recorder(interp_s=0.05)
    t0 = time.monotonic()
    t.hold()
    assert t.sent == []  # nothing commanded yet, so nothing to hold: it only waits
    assert time.monotonic() - t0 == pytest.approx(0.05, abs=0.015)
    t.command(np.full(N, 0.3))
    t.sent.clear()
    t.hold()
    np.testing.assert_allclose(t.sent, np.full((10, N), 0.3))  # 200 Hz x 50 ms, all the held target


def test_hand1_read_timeout_stops_the_run_and_stays_stale(monkeypatch):
    """Each Hand 1 read is a bus round-trip; one that times out is lost feedback, not a crash."""
    timeouts = []

    def read_joint_actual_position(timeout):
        timeouts.append(timeout)
        raise TimeoutError("no response")

    hand = SimpleNamespace(
        write_joint_effort_limit=lambda amps: None,
        write_joint_enabled=lambda on: None,
        realtime_controller=lambda **kwargs: SimpleNamespace(__enter__=SimpleNamespace, __exit__=lambda *exc: None),
        read_joint_actual_position=read_joint_actual_position,
    )
    lowpass = SimpleNamespace(LowPass=lambda cutoff_freq: None)
    monkeypatch.setitem(sys.modules, "wujihandpy", SimpleNamespace(Hand=lambda: hand, filter=lowpass))
    t = wh.Hand1Transport(wh.StreamOptions(), stale_after_s=0.2)
    t.connect()
    with pytest.raises(wh.DeployStop, match=r"feedback lost: read_joint_actual_position\(timeout=0.2\).*TimeoutError"):
        t.read()
    assert timeouts == [0.2] and "TimeoutError: no response" in t.stale()


def test_hand1_is_de_energized_when_its_controller_fails_to_open(monkeypatch):
    enabled = []

    def realtime_controller(**kwargs):
        raise OSError("controller busy")

    hand = SimpleNamespace(
        write_joint_effort_limit=lambda amps: None,
        write_joint_enabled=enabled.append,
        realtime_controller=realtime_controller,
    )
    lowpass = SimpleNamespace(LowPass=lambda cutoff_freq: None)
    monkeypatch.setitem(sys.modules, "wujihandpy", SimpleNamespace(Hand=lambda: hand, filter=lowpass))
    with pytest.raises(OSError, match="controller busy"):
        wh.Hand1Transport(wh.StreamOptions()).connect()
    assert enabled == [True, False]


# --- Hand 2 over a fake wuji_sdk ---------------------------------------------------------------


class FakeWujiSdk:
    """``wuji_sdk`` as far as :class:`Hand2Transport` uses it: a bus of devices, one hand's joint streams."""

    GLOVE, HAND = "WujiGlove", "WujiHand2"

    def __init__(self, devices, online=N, reporting=None):
        self.devices = devices
        self.online = online
        self.reporting = online if reporting is None else reporting
        self.connected: list[str] = []
        self.disconnected: list[str] = []
        self.enabled = False
        self.mit_error: Exception | None = None
        self.calls: list[str] = []  # the configuration writes, in order
        self.mode = "Position"  # whatever the last program left
        self.mode_sticks = False  # a hand that ignores the mode switch
        self.limits: list[float | None] = [None] * N
        self.params: list[tuple[float, float] | None] = [None] * N
        self.limit_readback: list[float | None] | None = None  # overrides what effort_limit().get() returns
        self.firmware: object = "v3.1.2"
        # The status word every online joint reports after enable(); None: no frame arrives in time.
        self.enable_state: tuple[int, str] | None = (2, "Enabled")
        self.enable_errors: dict[int, int] = {}  # nid -> the fault code that joint reports on enable()
        self.sent: list[list[float]] = []
        self.diag_cb = None
        sdk = self

        class _Value:
            def __init__(self, get=None, on_set=None):
                self._get, self._on_set = get, on_set

            def get(self):
                return self._get

            def set(self, value):
                if self._on_set:
                    self._on_set(value)

        class _Stream:
            def __init__(self, kind):
                self.kind = kind

            def subscribe_with_callback(self, cb):
                if self.kind == "states":  # the online joints report straight away
                    cb(SimpleNamespace(joints=[SimpleNamespace(nid=5 * (i // 4) + i % 4 + 1, position=0.1 * i)
                                               for i in range(sdk.reporting)]))  # fmt: skip
                else:
                    sdk.diag_cb = cb
                return SimpleNamespace(close=lambda: None)

            def publish(self):
                return SimpleNamespace(send=lambda cmds: sdk.sent.append([c.q for c in cmds]))

        def _mit_set(value):
            if sdk.mit_error:
                raise sdk.mit_error
            sdk.calls.append("mit_params")
            sdk.params = [SimpleNamespace(kp=kp, kd=kd) for kp, kd in value]

        def _limit_set(value):
            sdk.calls.append(f"effort_limit in {sdk.mode}")
            sdk.limits = list(value)

        def _mode_set(value):
            sdk.calls.append(f"control_mode {value}")
            if not sdk.mode_sticks:
                sdk.mode = value

        def _firmware():
            if isinstance(sdk.firmware, Exception):
                raise sdk.firmware
            return _Value(sdk.firmware)

        class Hand:
            serial_number = "SN-HAND"

            def online_joints_count(self):
                return _Value(sdk.online)

            def effort_limit(self):
                return _Value(sdk.limit_readback or sdk.read_online(sdk.limits), _limit_set)

            def mit_params(self):
                return _Value(sdk.read_online(sdk.params), _mit_set)

            def control_mode(self):
                return _Value(sdk.mode, _mode_set)

            def firmware_version(self):
                return _firmware()

            def joint_states(self):
                return _Stream("states")

            def joint_diagnostics(self):
                return _Stream("diag")

            def joint_command(self):
                return _Stream("cmd")

            def enable(self):
                sdk.calls.append("enable")
                sdk.enabled = True
                if sdk.diag_cb is not None and sdk.enable_state is not None:
                    sdk.diag_cb(sdk.diag_frame(state=sdk.enable_state, errors=sdk.enable_errors))

            def disable(self):
                sdk.calls.append("disable")
                sdk.enabled = False

            def describe_error(self, code):
                return {
                    "severity": "warning" if code == 1 else "error",
                    "name": f"E{code}",
                    "desc": "",
                    "resolution": "",
                }

        class Manager:
            def scan(self):
                return sdk.devices

            def connect(self, sn, device_name, options):
                sdk.connected.append((sn, device_name))
                return Hand()

            def disconnect(self, name):
                sdk.disconnected.append(name)

            def disconnect_all(self):
                raise AssertionError("disconnect_all would also drop every other wuji_sdk device")

        self.module = SimpleNamespace(
            SdkManager=SimpleNamespace(instance=Manager),
            ConnectOptions=lambda enable_bridge: None,
            MitParam=lambda kp, kd: (kp, kd),
            JointCommand=lambda q, dq, tau: SimpleNamespace(q=q),
            DeviceType=SimpleNamespace(WujiGlove=self.GLOVE, WujiHand2=self.HAND),
            ControlMode=SimpleNamespace(Mit="Mit", Position="Position", MitV2="MitV2"),
        )

    def diag_frame(self, state=(2, "Enabled"), errors=None, nids=None, temp=40.0):
        """A ``joint_diagnostics`` frame: every online joint (or ``nids``) in ``state``, ``errors`` by nid."""
        nids = [5 * (i // 4) + i % 4 + 1 for i in range(self.online)] if nids is None else nids
        errors = errors or {}
        status = SimpleNamespace(ext_state=state[0], ext_state_name=state[1])
        return SimpleNamespace(
            joints=[
                SimpleNamespace(nid=n, mcu_temp_c_fb=temp, error_code_current=errors.get(n, 0), status_word=status)
                for n in nids
            ]
        )

    def read_online(self, values):
        """A per-joint readback: offline joints (the last ones here) read ``None``."""
        return [v if i < self.online else None for i, v in enumerate(values)]

    @classmethod
    def device(cls, sn, kind):
        return SimpleNamespace(sn=sn, ip="10.0.0.2", transport_type="usb", device_type=kind)


@pytest.fixture
def fake_sdk(monkeypatch):
    def install(devices=(("SN-HAND", FakeWujiSdk.HAND),), online=N, reporting=None):
        sdk = FakeWujiSdk([FakeWujiSdk.device(sn, kind) for sn, kind in devices], online, reporting)
        monkeypatch.setitem(sys.modules, "wuji_sdk", sdk.module)
        return sdk

    return install


def _hand2_transport(**kwargs) -> wh.Hand2Transport:
    gains = wh.Hand2Gains(kp=[1.0] * N, kd=[0.1] * N, effort_limit=[1.0] * N)
    return wh.Hand2Transport(wh.StreamOptions(), gains, **kwargs)


def test_hand2_autoselect_skips_a_glove_on_the_bus(fake_sdk):
    sdk = fake_sdk(devices=[("SN-GLOVE", FakeWujiSdk.GLOVE), ("SN-HAND", FakeWujiSdk.HAND)])
    t = _hand2_transport()
    t.connect()
    assert [sn for sn, _ in sdk.connected] == ["SN-HAND"] and sdk.enabled
    np.testing.assert_allclose(t.read(), 0.1 * np.arange(N))
    assert t.stale() is None and t.fault() is None


def test_hand2_autoselect_refuses_two_hands_listing_them(fake_sdk):
    fake_sdk(devices=[("A", FakeWujiSdk.HAND), ("B", FakeWujiSdk.HAND)])
    with pytest.raises(RuntimeError, match=r"found 2 Wuji hands.*sn=A.*sn=B.*serial_number="):
        _hand2_transport().connect()


def test_each_hand_disconnects_only_its_own_connection(fake_sdk):
    sdk = fake_sdk()
    a, b = _hand2_transport(serial_number="SN-HAND"), _hand2_transport(serial_number="SN-HAND")
    a.connect()
    b.connect()
    assert a.device_name != b.device_name
    a.close()
    assert sdk.disconnected == [a.device_name]


def test_an_incomplete_hand_is_refused_and_released(fake_sdk):
    sdk = fake_sdk(online=16)
    t = _hand2_transport()
    with pytest.raises(RuntimeError, match=r"16/20 joints online.*wuji device list"):
        t.connect()
    assert sdk.disconnected == [t.device_name] and not sdk.enabled


def test_hand2_selects_mit_v2_on_disabled_joints_before_writing_the_torque_limit(fake_sdk, eden_caplog):
    """In legacy MIT the same limit would be amperes, and MIT_V2's gains are stored apart from MIT's."""
    sdk = fake_sdk()
    _hand2_transport().connect()
    assert sdk.calls == ["disable", "control_mode MitV2", "effort_limit in MitV2", "mit_params", "enable"]
    assert "sn=SN-HAND, firmware v3.1.2" in eden_caplog.text
    assert "MIT_V2: kp 1-1 N·m/rad, kd 0.1-0.1 N·m·s/rad, torque limit 1-1 N·m" in eden_caplog.text


def test_a_hand_that_stays_out_of_mit_v2_is_never_enabled(fake_sdk):
    sdk = fake_sdk()
    sdk.mode_sticks = True
    t = _hand2_transport()
    with pytest.raises(
        RuntimeError, match=r"reads Position after selecting MitV2.*3\.1\.0.*power-cycle.*--check"
    ) as exc:
        t.connect()
    assert "enable" not in sdk.calls and not any(c.startswith("effort_limit") for c in sdk.calls)
    assert sdk.disconnected == [t.device_name]
    assert wh.firmware_upgrade_steps("SN-HAND") in str(exc.value)


def test_a_torque_limit_that_reads_back_different_is_refused_by_joint(fake_sdk):
    sdk = fake_sdk()
    sdk.limit_readback = [1.0] * (N - 1) + [0.8]
    t = _hand2_transport(joint_names=WujiHand2_2_L().dofs_name)
    with pytest.raises(
        RuntimeError, match=r"1 joint\(s\) read back.*l_pinky_dip \(limit N·m.*wrote \(1\.0, 1\.0, 0\.1\), read \(0\.8"
    ):
        t.connect()
    assert "enable" not in sdk.calls and sdk.disconnected == [t.device_name]


@pytest.mark.parametrize("firmware", ["v2.13.1", "v3.0.0"])  # what the two lab hands reported before the upgrade
def test_firmware_without_mit_v2_is_refused_before_anything_is_written(fake_sdk, firmware):
    sdk = fake_sdk()
    sdk.firmware = firmware
    t = _hand2_transport()
    with pytest.raises(RuntimeError, match=rf"runs firmware {firmware}, and MIT_V2 .* needs 3\.1\.0 or later") as exc:
        t.connect()
    assert sdk.calls == ["disable"], "only the teardown's disable: no mode, limit, gain or enable write"
    assert sdk.disconnected == [t.device_name]
    assert wh.firmware_upgrade_steps("SN-HAND") in str(exc.value)


def test_the_upgrade_steps_name_the_cli_the_device_and_the_power_warning():
    steps = wh.firmware_upgrade_steps("WH2KA01260918006")
    assert "curl -fsSL https://get.wuji.tech/cli | bash" in steps and "`wuji upgrade --check`" in steps
    assert "`wuji upgrade --sn WH2KA01260918006`" in steps
    assert "Do not cut power or unplug the Ethernet cable" in steps and "white breathing" in steps
    assert "\n" not in steps


def test_firmware_older_than_the_shipped_release_connects_with_the_upgrade_steps(fake_sdk, eden_caplog):
    sdk = fake_sdk()
    sdk.firmware = "v3.1.0"
    _hand2_transport().connect()
    assert sdk.enabled
    (warning,) = [r.message for r in eden_caplog.records if "runs firmware v3.1.0" in r.message]
    assert "supports MIT_V2" in warning and "only from v3.1.1" in warning
    assert wh.firmware_upgrade_steps("SN-HAND") in warning


@pytest.mark.parametrize("firmware", ["v3.1.1", "v3.1.2", "v4.0.0"])
def test_current_firmware_connects_without_a_firmware_warning(fake_sdk, eden_caplog, firmware):
    sdk = fake_sdk()
    sdk.firmware = firmware
    _hand2_transport().connect()
    assert sdk.enabled and "wuji upgrade" not in eden_caplog.text


@pytest.mark.parametrize(
    ("version", "parsed"), [("v2.13.1", (2, 13, 1)), ("3.1.0", (3, 1, 0)), ("v3.1.0-rc1", None), ("unknown", None)]
)
def test_firmware_versions_parse_or_defer_to_the_mode_readback(version, parsed):
    assert wh._parse_firmware(version) == parsed


def test_an_sdk_without_mit_v2_names_the_version_to_install(fake_sdk):
    sdk = fake_sdk()
    sdk.module.ControlMode = SimpleNamespace(Mit="Mit", Position="Position")
    with pytest.raises(RuntimeError, match=r"no ControlMode\.MitV2.*wuji-sdk 2026\.11\.23"):
        _hand2_transport().connect()
    assert "enable" not in sdk.calls


@pytest.mark.parametrize(
    ("firmware", "logged"),
    [(OSError("no such resource"), "unknown (OSError: no such resource)"), ("v3.2.0-rc1", "v3.2.0-rc1")],
    ids=["unreadable", "unparsed"],
)
def test_a_firmware_version_that_cannot_be_checked_is_warned_and_left_to_the_mode_readback(
    fake_sdk, eden_caplog, firmware, logged
):
    sdk = fake_sdk()
    sdk.firmware = firmware
    _hand2_transport().connect()
    assert sdk.enabled
    (warning,) = [r.message for r in eden_caplog.records if "could not check its firmware" in r.message]
    assert f"({logged})" in warning and "`wuji upgrade --check`" in warning


def test_a_failed_gain_write_releases_the_hand(fake_sdk):
    sdk = fake_sdk()
    sdk.mit_error = OSError("mit_params rejected")
    t = _hand2_transport()
    with pytest.raises(OSError, match="mit_params rejected"):
        t.connect()
    assert sdk.disconnected == [t.device_name]


def test_nothing_is_streamed_until_every_joint_reports_enabled(fake_sdk):
    sdk = fake_sdk()
    sdk.enable_state = (1, "Ready")
    t = _hand2_transport(feedback_timeout_s=0.05, joint_names=WujiHand2_2_L().dofs_name)
    with pytest.raises(
        RuntimeError, match=r"20 joint\(s\) did not report Enabled.*l_thumb_cmc_flex \(Ready\).*connect_t"
    ):
        t.connect()
    assert t._pub is None and sdk.disconnected == [t.device_name] and not sdk.enabled


def test_a_joint_that_faults_on_enable_refuses_the_run(fake_sdk):
    """A joint enabled with MIT_V2 gains still at 0 reports MitV2GainsUninitialized instead of enabling."""
    sdk = fake_sdk()
    sdk.enable_state = (3, "Stopped")
    sdk.enable_errors = {2: 0x2124}
    t = _hand2_transport()
    with pytest.raises(RuntimeError, match=r"joint 'sdk\[1\]' \(nid=2\) error 0x2124 .* while enabling.*reconnect"):
        t.connect()
    assert t._pub is None and sdk.disconnected == [t.device_name]


def test_a_joint_that_leaves_enabled_after_connect_is_reported_as_disabled(fake_sdk):
    sdk = fake_sdk()
    t = _hand2_transport(joint_names=WujiHand2_2_L().dofs_name)
    t.connect()
    assert t.disabled() is None
    sdk.diag_cb(sdk.diag_frame(state=(3, "Stopped"), nids=[24]))
    assert t.disabled() == "joints left Enabled: ['l_pinky_dip (Stopped)']"
    assert t.fault() is None, "not a latched error code, so stop_on_fault does not decide it"


def test_a_reconnect_waits_for_its_own_enabled_reports(fake_sdk):
    """The previous connection's Enabled states must not pass the new connect before the joints re-enable."""
    sdk = fake_sdk()
    t = _hand2_transport(feedback_timeout_s=0.05)
    t.connect()
    t.close()
    sdk.enable_state = None
    with pytest.raises(RuntimeError, match=r"20 joint\(s\) did not report Enabled.*none reported"):
        t.connect()
    assert t._pub is None


def test_a_reconnect_after_a_power_cycle_forgets_the_previous_connections_errors(fake_sdk):
    sdk = fake_sdk()
    t = _hand2_transport()
    t.connect()
    sdk.diag_cb(sdk.diag_frame(errors={2: 0x2124}))
    assert "0x2124" in t.fault()
    t.close()
    t.connect()
    assert t.fault() is None and t.disabled() is None and sdk.enabled


def test_joints_that_never_report_time_out_the_connect_by_name(fake_sdk):
    sdk = fake_sdk(reporting=18)
    t = _hand2_transport(feedback_timeout_s=0.05, joint_names=WujiHand2_2_L().dofs_name)
    with pytest.raises(RuntimeError, match=r"for joints \['l_pinky_pip', 'l_pinky_dip'\].*connect_timeout_s="):
        t.connect()
    assert sdk.disconnected == [t.device_name] and not sdk.enabled


def test_a_joint_that_stops_reporting_is_stale(fake_sdk):
    fake_sdk()
    t = _hand2_transport(joint_names=WujiHand2_2_L().dofs_name)
    t.connect()
    assert t.stale() is None
    t._joint_t[3] -= 10.0
    assert t.stale() == "joint feedback stale for ['l_thumb_ip']"
    t._last_state_t -= 10.0
    assert "joint_states feed stale" in t.stale()


def test_hand2_faults_dismiss_warnings_and_latch_errors(fake_sdk):
    sdk = fake_sdk()
    t = _hand2_transport()
    t.connect()
    sdk.diag_cb(sdk.diag_frame(nids=[2], errors={2: 1}, temp=40.0))
    assert t.fault() is None  # a warning is logged once, then dismissed
    sdk.diag_cb(sdk.diag_frame(nids=[7], errors={7: 9}, temp=41.0))
    assert t.fault() == "joint 'sdk[5]' (nid=7) error 0x0009 E9 [error]  ()"
    assert t.temp_summary() == "40.0-41.0 C (mean 40.0)"  # 19 joints at 40 C since enable(), nid 7 at 41 C


def test_hand2_a_later_warning_does_not_unlatch_an_error(fake_sdk):
    sdk = fake_sdk()
    t = _hand2_transport()
    t.connect()
    sdk.diag_cb(sdk.diag_frame(nids=[7], errors={7: 9}))
    sdk.diag_cb(sdk.diag_frame(nids=[7], errors={7: 1}))
    assert t.fault() == "joint 'sdk[5]' (nid=7) error 0x0009 E9 [error]  ()"


def test_dofs_are_looked_up_by_name_beside_the_sdk_joint_map(hand2):
    assert_dofs_looked_up_by_name(hand2(ScriptedHandTransport()), WujiHand2_2_L())
