"""Tests for ``eden.extensions.retargeting.otretarget.capsules``."""

from __future__ import annotations

import numpy as np
import trimesh

from eden.extensions.retargeting.otretarget.capsules import build_link_capsules, fit_capsule


def test_fit_capsule_recovers_a_cylinder_axis_and_radius():
    cyl = trimesh.creation.cylinder(radius=0.05, height=0.4, sections=64)
    pts, _ = trimesh.sample.sample_surface(cyl, 20000, seed=0)
    a, b, r = fit_capsule(np.asarray(pts), radius_quantile=0.95)
    axis = (b - a) / np.linalg.norm(b - a)
    assert abs(abs(axis[2]) - 1.0) < 1e-3
    np.testing.assert_allclose(r, 0.05, atol=2e-3)
    np.testing.assert_allclose(np.linalg.norm(b - a), 0.4 - 2 * r, atol=5e-3)


def test_touching_and_adjacent_links_are_not_checked():
    # Three links in a chain plus a far one: the chain's adjacent pairs and a pair touching at rest are
    # excluded, the far pair kept.
    rod = np.stack([np.linspace(0, 0.2, 50), np.zeros(50), np.zeros(50)], 1)
    pts = {0: rod, 1: rod, 2: rod, 3: rod}
    parent = np.array([-1, 0, 1, -1])
    pos = np.array([[0.0, 0, 0], [0.25, 0, 0], [0.5, 0, 0], [0.0, 1.0, 0]])
    caps = build_link_capsules(pts, parent, [(pos, np.tile(np.eye(3), (4, 1, 1)))], radius_quantile=1.0)
    kept = {tuple(sorted(caps.link[p])) for p in caps.pairs}
    assert (0, 1) not in kept and (1, 2) not in kept and (0, 2) not in kept
    assert (0, 3) in kept and (2, 3) in kept


def test_excluded_name_pairs_are_not_checked_in_either_order():
    rod = np.stack([np.linspace(0, 0.2, 50), np.zeros(50), np.zeros(50)], 1)
    parent = np.array([-1, -1, -1])
    pos = np.array([[0.0, 0, 0], [0.0, 0.5, 0], [0.0, 1.0, 0]])
    names = ["r_index_finger_distal", "r_middle_finger_distal", "r_thumb_distal"]
    caps = build_link_capsules(
        {0: rod, 1: rod, 2: rod},
        parent,
        [(pos, np.tile(np.eye(3), (3, 1, 1)))],
        radius_quantile=1.0,
        link_names=names,
        exclude=[(r"r_(index|middle)_finger_.*", r"r_(index|middle)_finger_.*")],
    )
    kept = {tuple(sorted(caps.link[p])) for p in caps.pairs}
    assert kept == {(0, 2), (1, 2)}  # finger-finger excluded, thumb-finger kept


def test_a_part_fixed_to_a_link_is_filtered_like_that_link():
    """A pad on link 1 (``link_body`` 1): never against link 1 itself or link 1's neighbours, nor against a link
    ``exclude`` pairs with link 1's name; still against a link far from link 1.
    """
    rod = np.stack([np.linspace(0, 0.2, 50), np.zeros(50), np.zeros(50)], 1)
    parent = np.array([-1, 0, -1, 1])  # 0 - 1, a lone link 2, and pad 3 fixed to 1
    pos = np.array([[0.0, 0, 0], [0.0, 0.5, 0], [0.0, 1.0, 0], [0.0, 1.5, 0]])
    rot = np.tile(np.eye(3), (4, 1, 1))
    names = ["r_wrist", "r_index_finger_proximal", "r_middle_finger_proximal", "r_index_palm_cover"]
    common = {"radius_quantile": 1.0, "link_names": names, "link_body": np.array([0, 1, 2, 1])}
    caps = build_link_capsules({i: rod for i in range(4)}, parent, [(pos, rot)], **common)
    kept = {tuple(sorted(caps.link[p])) for p in caps.pairs}
    assert (1, 3) not in kept and (0, 3) not in kept  # its own link, and that link's parent
    assert (2, 3) in kept
    fingers = r"r_(index|middle)_finger_.*"
    caps = build_link_capsules({i: rod for i in range(4)}, parent, [(pos, rot)], exclude=[(fingers, fingers)], **common)
    assert (2, 3) not in {tuple(sorted(caps.link[p])) for p in caps.pairs}  # the pad's own name matches neither
    # A pattern naming the pad itself leaves it out too.
    own = [("r_index_palm_cover", "r_middle_finger_proximal")]
    caps = build_link_capsules({i: rod for i in range(4)}, parent, [(pos, rot)], exclude=own, **common)
    assert (2, 3) not in {tuple(sorted(caps.link[p])) for p in caps.pairs}


def test_pairs_the_asset_excludes_are_not_checked():
    rod = np.stack([np.linspace(0, 0.2, 50), np.zeros(50), np.zeros(50)], 1)
    pos = np.array([[0.0, 0, 0], [0.0, 0.5, 0], [0.0, 1.0, 0]])
    caps = build_link_capsules(
        {0: rod, 1: rod, 2: rod},
        np.array([-1, -1, -1]),
        [(pos, np.tile(np.eye(3), (3, 1, 1)))],
        radius_quantile=1.0,
        excluded_pairs={(0, 2)},
    )
    assert {tuple(sorted(caps.link[p])) for p in caps.pairs} == {(0, 1), (1, 2)}


def test_a_fixed_link_between_two_jointed_ones_adds_no_level_to_adjacency():
    """A (0) -> L (1, fixed to A) -> B (2) -> C (3): with L part of A, C's grandparent body is A, so neither L-C nor
    A-C is checked, as in a model whose loader merged L into A.
    """
    rod = np.stack([np.linspace(0, 0.02, 50), np.zeros(50), np.zeros(50)], 1)
    parent = np.array([-1, 0, 1, 2])
    pos = np.array([[0.0, 0, 0], [0.0, 0.5, 0], [0.0, 1.0, 0], [0.0, 1.5, 0]])
    rot = np.tile(np.eye(3), (4, 1, 1))
    pts = {i: rod for i in range(4)}
    merged = build_link_capsules(pts, parent, [(pos, rot)], radius_quantile=1.0, link_body=np.array([0, 0, 2, 3]))
    assert {tuple(sorted(merged.link[p])) for p in merged.pairs} == set()
    alone = build_link_capsules(pts, parent, [(pos, rot)], radius_quantile=1.0)
    assert {tuple(sorted(alone.link[p])) for p in alone.pairs} == {(0, 3)}  # great-grandparent, checked
