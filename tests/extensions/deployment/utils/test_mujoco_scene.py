"""``robot_asset``: MuJoCo loads a robot from the file the env built it from."""

from __future__ import annotations

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from eden.extensions.deployment.utils.mujoco_scene import robot_asset  # noqa: E402
from eden.extensions.deployment.utils.mujoco_sim import MujocoSim  # noqa: E402
from eden.options.robots import FrankaResearch3, WujiHand2_2_R  # noqa: E402


def test_a_robot_that_loads_its_file_as_is_is_loaded_from_that_file():
    options = FrankaResearch3()
    assert robot_asset(options) == options.fetch_asset()


@pytest.mark.parametrize(("with_mount", "root", "mass"), [(True, "r_mount", 0.7836), (False, "r_wrist", 0.7146)])
def test_hand2_2_in_mujoco_has_the_root_and_mass_genesis_builds_it_with(with_mount, root, mass):
    """Without the mount, MuJoCo gets the wrist-rooted hand Genesis loads, not upstream's mounted file."""
    options = WujiHand2_2_R(is_fixed_base=True, with_mount=with_mount)
    sim = MujocoSim(robot_asset(options), list(options.dofs_name), floating_base=False, floor=None)
    assert mujoco.mj_id2name(sim.model, mujoco.mjtObj.mjOBJ_BODY, 1) == root
    assert float(np.sum(sim.model.body_mass)) == pytest.approx(mass, abs=1e-6)
    assert sim.model.njnt == 20
