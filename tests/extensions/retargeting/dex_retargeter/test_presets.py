"""The bundled ``HAND_PRESETS`` declare the side of the hand they build, and the Wuji Hand 2 presets solve on it."""

import numpy as np
import pytest

from eden.extensions.retargeting.dex_retargeter.presets import HAND_PRESETS
from eden.options import EnvOptions, SceneOptions
from eden.utils.configs import EdenConfig
from tests.support.envs import build_env


@pytest.mark.parametrize("name", sorted(HAND_PRESETS))
def test_preset_side_is_the_side_of_the_hand_it_builds(name):
    # A glove teleop refuses a preset whose side differs from the glove's, so a wrong ``side``
    # would let a left glove drive a right hand. The robot options name the hand ``*_L`` / ``*_R``.
    preset = HAND_PRESETS[name]
    robot_suffix = type(preset.robot_options_factory()).__name__.rsplit("_", 1)[-1]
    assert {"L": "left", "R": "right"}[robot_suffix] == preset.side


@pytest.mark.requires_genesis
@pytest.mark.parametrize("name", sorted(n for n in HAND_PRESETS if n.startswith("wuji_")))
def test_a_wuji_hand2_preset_solves_on_a_hand_rooted_at_its_wrist_link(name):
    """The Wuji Hand 2 is rooted at the wrist link its preset measures from, the frame the glove reports in: hand2_2
    drops its mount plate (``with_mount=False``) to be.
    """
    pytest.importorskip("nlopt")  # the optional ``dex-retargeter`` extra
    from eden.extensions.retargeting.dex_retargeter import DexRetargeter

    preset = HAND_PRESETS[name]
    env = build_env(
        EdenConfig(
            env_options=EnvOptions(num_envs=1), scene_options=SceneOptions(robot=preset.robot_options_factory())
        ),
        reset=True,
    )
    retargeter = DexRetargeter(env=env, options=preset.retargeter_options())
    assert env.entities["robot"].base_link_name == retargeter.options.wrist_link_name

    n_pairs = retargeter.optimizer.target_link_human_indices.shape[1]
    ref = np.random.default_rng(0).normal(scale=0.03, size=(n_pairs, 3)).astype(np.float32)
    start = retargeter.last_qpos.copy()
    qpos = retargeter.retarget(ref)
    assert qpos.shape == (20,) and np.isfinite(qpos).all()
    assert np.abs(retargeter.last_qpos - start).max() > 1e-6, "the solver returned its initial guess"
