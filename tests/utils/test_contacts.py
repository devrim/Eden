"""Tests for ``eden.utils.contacts``: grouped-contact aggregation and local link-index resolution, on plain tensors."""

from __future__ import annotations

import pytest
import torch

from eden.utils.contacts import aggregate_grouped_contacts, resolve_local_link_idx

SELF, OTHER = torch.tensor([10, 11]), torch.tensor([20, 21, 22])  # global link ids of the two groups


def _contacts(num_envs=1, max_contacts=1):
    return {
        "link_a": torch.full((num_envs, max_contacts), -1, dtype=torch.long),
        "link_b": torch.full((num_envs, max_contacts), -1, dtype=torch.long),
        "position": torch.zeros(num_envs, max_contacts, 3),
        "force": torch.zeros(num_envs, max_contacts, 3),
        "valid_mask": torch.zeros(num_envs, max_contacts, dtype=torch.bool),
    }


def _put(inp, env, slot, a, b, pos, force, valid=True):
    inp["link_a"][env, slot], inp["link_b"][env, slot] = a, b
    inp["position"][env, slot] = torch.tensor(pos)
    inp["force"][env, slot] = torch.tensor(force)
    inp["valid_mask"][env, slot] = valid


def test_no_valid_contact_aggregates_to_zeros():
    out = aggregate_grouped_contacts(**_contacts(2, 4), a_global=SELF, b_global=OTHER)
    assert out["position"].shape == (2, 2, 3, 3) and not out["valid"].any()
    assert (out["position"] == 0).all() and (out["force_norm_sum"] == 0).all()


@pytest.mark.parametrize(("a", "b"), [(11, 22), (22, 11)], ids=["self-as-a", "self-as-b"])
def test_a_contact_lands_on_its_self_other_pair_whichever_side_genesis_labels_self(a, b):
    inp = _contacts()
    _put(inp, 0, 0, a, b, [1.0, 2.0, 3.0], [3.0, 4.0, 0.0])
    out = aggregate_grouped_contacts(**inp, a_global=SELF, b_global=OTHER)
    assert out["valid"].sum() == 1 and out["valid"][0, 1, 2]
    torch.testing.assert_close(out["position"][0, 1, 2], torch.tensor([1.0, 2.0, 3.0]))
    assert out["force_norm_sum"][0, 1, 2].item() == pytest.approx(5.0)


def test_contacts_on_one_pair_average_their_positions_by_force():
    inp = _contacts(max_contacts=2)
    _put(inp, 0, 0, 10, 20, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0])
    _put(inp, 0, 1, 10, 20, [10.0, 0.0, 0.0], [3.0, 0.0, 0.0])
    out = aggregate_grouped_contacts(**inp, a_global=SELF[:1], b_global=OTHER[:1])
    torch.testing.assert_close(out["position"][0, 0, 0], torch.tensor([7.5, 0.0, 0.0]))
    assert out["force_norm_sum"][0, 0, 0].item() == pytest.approx(4.0)


def test_padding_and_unrelated_contacts_are_dropped():
    inp = _contacts(max_contacts=4)
    _put(inp, 0, 0, 10, 20, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
    _put(inp, 0, 1, 10, 20, [1000.0, 0.0, 0.0], [5.0, 0.0, 0.0], valid=False)  # stale padding with matching ids
    _put(inp, 0, 2, 99, 88, [1.0, 1.0, 1.0], [1.0, 0.0, 0.0])  # neither group
    out = aggregate_grouped_contacts(**inp, a_global=SELF[:1], b_global=OTHER[:1])
    torch.testing.assert_close(out["position"][0, 0, 0], torch.tensor([1.0, 0.0, 0.0]))
    assert out["force_norm_sum"][0, 0, 0].item() == pytest.approx(1.0) and out["valid"].sum() == 1


def test_non_finite_padding_does_not_poison_the_pair():
    """Padding slots hold whatever the solver buffer did; a NaN there once turned the weave_hoi contact reward NaN."""
    inp = _contacts(max_contacts=3)
    _put(inp, 0, 0, 10, 20, [1.0, 0.0, 0.0], [0.0, 2.0, 0.0])
    _put(inp, 0, 1, 10, 20, [float("nan")] * 3, [float("nan")] * 3, valid=False)  # stale NaN padding, matching ids
    _put(inp, 0, 2, 11, 21, [float("inf")] * 3, [float("inf")] * 3, valid=False)
    out = aggregate_grouped_contacts(**inp, a_global=SELF, b_global=OTHER)
    assert torch.isfinite(out["force_norm_sum"]).all() and torch.isfinite(out["position"]).all()
    assert out["force_norm_sum"][0, 0, 0].item() == pytest.approx(2.0) and out["valid"].sum() == 1
    torch.testing.assert_close(out["position"][0, 0, 0], torch.tensor([1.0, 0.0, 0.0]))


def test_pairs_and_envs_aggregate_independently():
    """The bimanual case: two (self, other) pairs in one env, and nothing leaking into the next env."""
    inp = _contacts(num_envs=2, max_contacts=3)
    _put(inp, 0, 0, 10, 20, [1.0, 0.0, 0.0], [1.0, 0.0, 0.0])
    _put(inp, 0, 1, 21, 11, [0.0, 1.0, 0.0], [0.0, 2.0, 0.0])
    _put(inp, 0, 2, 11, 21, [2.0, 1.0, 0.0], [0.0, 0.0, 2.0])
    out = aggregate_grouped_contacts(**inp, a_global=SELF, b_global=OTHER[:2])
    assert out["valid"][0].tolist() == [[True, False], [False, True]] and not out["valid"][1].any()
    torch.testing.assert_close(out["position"][0, 1, 1], torch.tensor([1.0, 1.0, 0.0]))
    assert out["force_norm_sum"][0, 1, 1].item() == pytest.approx(4.0)


def test_gradients_are_finite_and_zero_for_an_env_without_contacts():
    inp = _contacts(num_envs=2, max_contacts=2)
    _put(inp, 0, 0, 10, 20, [1.0, 2.0, 3.0], [0.0, 0.0, 4.0])
    pos, force = inp["position"].requires_grad_(True), inp["force"].requires_grad_(True)
    aggregate_grouped_contacts(**inp, a_global=SELF[:1], b_global=OTHER[:1])["position"].sum().backward()
    assert torch.isfinite(pos.grad).all() and torch.isfinite(force.grad).all()
    torch.testing.assert_close(pos.grad[1], torch.zeros(2, 3))


def _sum_each_pair(inp, a_global, b_global):
    """The aggregation written out pair by pair, the way it reads: a reference for the sorted running sum."""
    num_envs = inp["link_a"].shape[0]
    force_norm_sum = torch.zeros(num_envs, len(a_global), len(b_global), dtype=torch.float64)
    weighted = torch.zeros(num_envs, len(a_global), len(b_global), 3, dtype=torch.float64)
    for env in range(num_envs):
        for slot in range(inp["link_a"].shape[1]):
            if not inp["valid_mask"][env, slot]:
                continue
            a, b = int(inp["link_a"][env, slot]), int(inp["link_b"][env, slot])
            norm = inp["force"][env, slot].double().norm()
            for i, self_link in enumerate(a_global.tolist()):
                for j, other_link in enumerate(b_global.tolist()):
                    if (a, b) in ((self_link, other_link), (other_link, self_link)):
                        force_norm_sum[env, i, j] += norm
                        weighted[env, i, j] += norm * inp["position"][env, slot].double()
    position = torch.where(
        (force_norm_sum > 0)[..., None], weighted / force_norm_sum[..., None].clamp(min=1e-12), torch.zeros(())
    )
    return force_norm_sum.float(), position.float()


@pytest.mark.parametrize("seed", range(3))
def test_random_contacts_sum_per_pair_like_a_loop_over_the_pairs(seed):
    """Several contacts per pair, both labellings, padding, other entities' links, and unsorted groups with a repeat."""
    gen = torch.Generator().manual_seed(seed)
    num_envs, slots = 4, 40
    a_global, b_global = torch.tensor([12, 10, 11, 10]), torch.tensor([22, 20])  # 10 twice: both rows read it
    links = torch.tensor([10, 11, 12, 20, 21, 22, 99])  # 21 and 99 belong to neither group
    inp = {
        "link_a": links[torch.randint(len(links), (num_envs, slots), generator=gen)],
        "link_b": links[torch.randint(len(links), (num_envs, slots), generator=gen)],
        "position": torch.randn(num_envs, slots, 3, generator=gen),
        "force": torch.randn(num_envs, slots, 3, generator=gen),
        "valid_mask": torch.rand(num_envs, slots, generator=gen) < 0.7,
    }
    out = aggregate_grouped_contacts(**inp, a_global=a_global, b_global=b_global)
    force_norm_sum, position = _sum_each_pair(inp, a_global, b_global)
    assert out["valid"].sum() > 4  # the draw does land contacts on the pairs
    torch.testing.assert_close(out["force_norm_sum"], force_norm_sum)
    torch.testing.assert_close(out["position"], position)
    assert torch.equal(out["valid"], force_norm_sum > 0)
    torch.testing.assert_close(out["position"][:, 1], out["position"][:, 3], rtol=0, atol=0)


def test_a_non_finite_contact_stays_in_its_env():
    """A diverged env's NaN contact may spoil that env's later pairs, never another env's."""
    inp = _contacts(num_envs=2, max_contacts=2)
    for env in range(2):
        _put(inp, env, 0, 10, 20, [1.0, 0.0, 0.0], [0.0, 2.0, 0.0])
    _put(inp, 0, 1, 11, 21, [float("nan")] * 3, [float("nan")] * 3)  # valid, in a pair: a diverged env
    out = aggregate_grouped_contacts(**inp, a_global=SELF, b_global=OTHER)
    assert out["valid"][1, 0, 0] and out["valid"][1].sum() == 1
    torch.testing.assert_close(out["position"][1, 0, 0], torch.tensor([1.0, 0.0, 0.0]))
    assert torch.isfinite(out["position"]).all()  # an invalid pair reads zero


def test_overlapping_groups_are_rejected():
    """Disjointness is what the orientation folding relies on; an overlap would double-count."""
    with pytest.raises(ValueError, match="disjoint"):
        aggregate_grouped_contacts(**_contacts(), a_global=torch.tensor([3, 7]), b_global=torch.tensor([7, 9]))


# ---------------------------------------------------------------------------
# resolve_local_link_idx
# ---------------------------------------------------------------------------


def test_resolve_local_link_idx_normalises_its_input():
    cpu = torch.device("cpu")
    assert torch.equal(resolve_local_link_idx(None, num_links=5, device=cpu), torch.arange(5))
    assert resolve_local_link_idx([2, 4, 1], num_links=5, device=cpu).tolist() == [2, 4, 1]
    ready = torch.tensor([0, 2, 4], dtype=torch.long)
    assert resolve_local_link_idx(ready, num_links=5, device=cpu) is ready  # hoisted to build(): no per-call copy


@pytest.mark.parametrize(
    ("idx", "error", "match"),
    [
        ([], ValueError, "cannot be empty"),
        ([5], IndexError, r"\[0, 5\)"),
        ([-1], IndexError, None),
        (torch.tensor([[0, 1]]), ValueError, "must be 1-D"),
        (torch.tensor([0, 5], dtype=torch.long), IndexError, r"\[0, 5\)"),  # the already-resolved form too
    ],
)
def test_resolve_local_link_idx_rejects_a_bad_selection(idx, error, match):
    with pytest.raises(error, match=match):
        resolve_local_link_idx(idx, num_links=5, device=torch.device("cpu"))


def test_link_bounds_are_checked_once_per_tensor(count_cuda_syncs):
    idx = torch.tensor([1, 2], dtype=torch.long, device="cuda")
    assert resolve_local_link_idx(idx, 4, idx.device) is idx
    assert count_cuda_syncs(lambda: resolve_local_link_idx(idx, 4, idx.device)) == 0
    with pytest.raises(IndexError, match="out of range"):
        resolve_local_link_idx(torch.tensor([1, 9], dtype=torch.long, device="cuda"), 4, idx.device)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_link_bounds_are_checked_again_after_an_in_place_write(device):
    idx = torch.tensor([1, 2], dtype=torch.long, device=device)
    assert resolve_local_link_idx(idx, 4, idx.device) is idx
    idx[1] = 9
    with pytest.raises(IndexError, match="out of range"):
        resolve_local_link_idx(idx, 4, idx.device)
    with torch.inference_mode():
        frozen = torch.tensor([1, 9], dtype=torch.long, device=device)
    with pytest.raises(IndexError, match="out of range"):  # no version counter: checked on every call
        resolve_local_link_idx(frozen, 4, frozen.device)
