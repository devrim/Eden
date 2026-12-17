"""Tests for ``eden.extensions.retargeting.otretarget.presets`` against the real rigs and body models."""

from __future__ import annotations

import os

import numpy as np
import pytest

pytest.importorskip("proxsuite")
pytest.importorskip("threadpoolctl")

import eden as en
from eden.extensions.retargeting.otretarget import PRESETS, OTRetargeter, for_body_model
from eden.extensions.retargeting.otretarget.human import SMPLX_JOINT_NAMES
from eden.options import EnvOptions, SceneOptions
from eden.options.robots.composite import G1Wuji, OliWuji
from eden.utils.configs import EdenConfig
from tests.support.envs import build_env
from tests.support.wuji import WUJI_SIM_FIST

RIGS = {"g1_wuji": G1Wuji, "oli_wuji": OliWuji, "g1": en.robots.G1Dofs29, "oli": en.robots.Oli}
#: The SOMA rig's joints come from its model file (nvidia/soma-x); point this at SOMA_neutral.npz.
SOMA_MODEL = os.environ.get("EDEN_SOMA_MODEL", "")


@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(PRESETS))
def test_preset_builds_on_its_rig_and_every_probed_link_has_a_human_part(name):
    env = build_env(EdenConfig(env_options=EnvOptions(num_envs=1), scene_options=SceneOptions(robot=RIGS[name]())))
    # Construction validates every link, joint and T-pose name of the preset against the built rig.
    ret = OTRetargeter(env, OTRetargeter.configure(**PRESETS[name].retargeter_options()))
    grouped = {link for _, links in PRESETS[name].correspondences for link in links}
    probed = {ret.kin.link_names[c] for c in np.unique(ret.robot_probes.carrier)}
    assert probed <= grouped, f"links with surface but no human counterpart: {sorted(probed - grouped)}"


@pytest.mark.slow
@pytest.mark.parametrize(
    "left, right",
    [
        (en.robots.WujiHand2_2_L, en.robots.WujiHand2_2_R),
        (en.robots.WujiHand2_2Skeleton_L, en.robots.WujiHand2_2Skeleton_R),
    ],
    ids=["hand2_2", "skeleton"],
)
def test_the_wuji_preset_takes_each_hand_and_lets_it_close(left, right):
    """hand2_2's MJCF keeps its cover pads and fingertip sensor pads as links fixed to the hand's own: the preset does
    not name them, and they hand their probes to those links. Their capsules stay, filtered like the link each is
    fixed to and by the MJCF's own excludes: unfiltered, the palm pads met the finger roots by three quarters of the
    way into a fist, and without them the thumb and index sensor pads could close into each other unchecked.
    """
    from eden.utils.geom import segment_closest_points

    rig = OliWuji(left_hand=left(), right_hand=right())
    env = build_env(EdenConfig(env_options=EnvOptions(num_envs=1), scene_options=SceneOptions(robot=rig)))
    ret = OTRetargeter(env, OTRetargeter.configure(**PRESETS["oli_wuji"].retargeter_options()))
    names = ret.kin.link_names
    named = {link for _, links in PRESETS["oli_wuji"].correspondences for link in links}
    welded = [n for n, w in zip(names, ret.kin.link_welded) if w and n not in named and n.startswith(("l_", "r_"))]
    on_own = {names[c] for c in ret.robot_probes.carrier}
    assert not on_own & set(welded), sorted(on_own & set(welded))
    # A surface goes up only within its rigid body: the rig's weld to the arm is not the hand's.
    root = ret.kin.link_rigid_root
    np.testing.assert_array_equal(root[ret.surface_carrier], root)
    checked = {frozenset((names[ret.capsules.link[a]], names[ret.capsules.link[b]])) for a, b in ret.capsules.pairs}
    if left is en.robots.WujiHand2_2_L:
        assert {"r_palm_middle_cover", "r_index_finger_tip_sensor_frame"} <= set(welded)
        assert frozenset(("r_thumb_tip_sensor_frame", "r_index_finger_tip_sensor_frame")) in checked  # a pinch
        assert frozenset(("r_palm_middle_cover", "r_middle_finger_proximal_abd")) not in checked  # fixed to r_wrist
        options = PRESETS["oli_wuji"].retargeter_options()
        # A weight on links that carry no probes would weigh nothing: refused, saying where each link's surface is.
        with pytest.raises(
            ValueError, match=r"'r_\.\*_tip_sensor_frame' weighs no probe.*fixed to r_index_finger_distal"
        ):
            OTRetargeter(env, OTRetargeter.configure(**{**options, "link_weights": {r"r_.*_tip_sensor_frame": 5.0}}))
        # The tip frames have no geometry and the sensor pads hand theirs up: a fingertip weight written this way
        # reaches no probe either.
        with pytest.raises(ValueError, match=r"weighs no probe:.*l_index_finger_tip \(no surface.*and 12 more"):
            OTRetargeter(env, OTRetargeter.configure(**{**options, "link_weights": {r"[lr]_.*_tip.*": 5.0}}))
        # Once a probe is weighed, the entry stands.
        OTRetargeter(env, OTRetargeter.configure(**{**options, "link_weights": {r"[lr]_.*_(distal|tip.*)": 5.0}}))
        # Excluding the palm strips the pads fixed to it too.
        bare = OTRetargeter(env, OTRetargeter.configure(**{**options, "probe_exclude_links": ["r_wrist"]}))
        assert ret.kin.link_index("r_wrist") in ret.robot_probes.carrier
        assert ret.kin.link_index("r_wrist") not in bare.robot_probes.carrier
        # Excluding one pad takes its surface, and only its surface, off the palm.
        padless = OTRetargeter(env, OTRetargeter.configure(**{**options, "probe_exclude_links": ["r_thenar_cover"]}))
        palm = ret.kin.link_index("r_wrist")
        assert 0 < int((padless.robot_probes.carrier == palm).sum()) < int((ret.robot_probes.carrier == palm).sum())
        assert len(ret.robot_probes) - len(padless.robot_probes) == int(
            (ret.robot_probes.carrier == palm).sum() - (padless.robot_probes.carrier == palm).sum()
        )
        # Naming a part gives it probes of its own and leaves the surface as it was: it is still bolted on, so its
        # underside and the fingertip under it stay buried. Weighting it then works.
        pad = "r_index_finger_tip_sensor_frame"
        groups = [[h, r + [pad] if "r_index_finger_distal" in r else r] for h, r in options["correspondences"]]
        named = OTRetargeter(
            env, OTRetargeter.configure(**{**options, "correspondences": groups, "link_weights": {pad: 2.0}})
        )
        assert ret.kin.link_index(pad) in named.robot_probes.carrier
        assert len(named.robot_probes) == len(ret.robot_probes)
        # Named by no group, the mount still carries its own surface: it is its entity's root, so the wrist link the
        # rig welds it to is not part of its body.
        groups = [[h, [link for link in r if link != "r_mount"]] for h, r in options["correspondences"]]
        unnamed = OTRetargeter(env, OTRetargeter.configure(**{**options, "correspondences": groups}))
        mount = ret.kin.link_index("r_mount")
        assert int(unnamed.surface_carrier[mount]) == mount
        assert mount in unnamed.robot_probes.carrier

    q = ret._q_tpose.copy()
    for joint, value in WUJI_SIM_FIST.items():
        q[ret._q_index(f"r_{joint}")] = 0.75 * value
    ret.kin.set_configuration(q)
    a, b = ret.capsules.world(*ret.kin.link_poses())
    i, j = ret.capsules.pairs.T
    ca, cb = segment_closest_points(a[i], b[i], a[j], b[j])
    clearance = np.linalg.norm(ca - cb, axis=1) - ret.capsules.radius[i] - ret.capsules.radius[j]
    hand = np.array([n.startswith("r_") for n in names])[ret.capsules.link]
    stuck = np.flatnonzero((clearance < 0) & hand[i] & hand[j])
    assert not len(stuck), [(names[ret.capsules.link[i[s]]], names[ret.capsules.link[j[s]]]) for s in stuck]


@pytest.mark.parametrize("name", sorted(PRESETS))
def test_preset_human_side_names_smplx_joints(name):
    preset = PRESETS[name]
    parts = {p for human, _ in preset.correspondences for p in human} | set(preset.style_links.values())
    assert parts <= set(SMPLX_JOINT_NAMES), sorted(parts - set(SMPLX_JOINT_NAMES))
    # Each human part is matched to one group only.
    flat = [p for human, _ in preset.correspondences for p in human]
    assert len(flat) == len(set(flat))


@pytest.mark.parametrize("name", sorted(PRESETS))
def test_soma_translation_names_soma_joints(name):
    if not SOMA_MODEL or not os.path.isfile(SOMA_MODEL):
        pytest.skip(f"SOMA model not found at {SOMA_MODEL} (set EDEN_SOMA_MODEL)")
    soma = {str(n) for n in np.load(SOMA_MODEL)["joint_names"]}
    preset = for_body_model(PRESETS[name], "soma")
    parts = {p for human, _ in preset.correspondences for p in human} | set(preset.style_links.values())
    assert parts <= soma, sorted(parts - soma)
    assert preset.human_root == "Hips"
