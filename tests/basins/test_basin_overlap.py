"""Tests of pykmc.basins.basin_overlap: two basins meet, restart, merge or dissolve."""

import math

import numpy as np
import pytest
from scipy.linalg import expm

from pykmc.basins.basin_overlap import (
    MERGE_RULE,
    merge,
    reform,
    restart_on_contact,
)
from pykmc.basins.chain_solver import ChainFactor
from pykmc.basins.shared_pool import BasinGraph, Hop, chain, rounds, step

RULES = {"workers": 2, "ceiling": 64, "energy_thr": 0.5, "d_exit": 1.0}


def reach(spacing):
    """Return the sites a walker reaches inside 1 a0 of its entry, on one side."""
    return math.ceil(1.0 / spacing) - 1


def sites(x, half):
    """Return the site ids within `half` sites of site `x`."""
    return frozenset(range(x - half, x + half + 1))


def walker(x, spacing):
    """Return one walker's basin from site `x`: hop rate 1 each way, barrier 0.1."""
    n = reach(spacing)
    return BasinGraph(
        x,
        lambda i: [Hop(i - 1, 0.1, 1.0), Hop(i + 1, 0.1, 1.0)],
        lambda i: (i * spacing,),
        sites(x, n),
        sites(x, n + 1),
    )


def pair_hops(state):
    """Return the hops of two exclusion walkers a < b on a line, rate 1 each."""
    a, b = state
    hops = [Hop((a - 1, b), 0.1, 1.0), Hop((a, b + 1), 0.1, 1.0)]
    if a + 1 < b:
        hops += [Hop((a + 1, b), 0.1, 1.0), Hop((a, b - 1), 0.1, 1.0)]
    return hops


def pair(xa, xb, spacing):
    """Return the merged basin of the walkers at `xa` < `xb`: one centroid each."""
    a, b = walker(xa, spacing), walker(xb, spacing)
    return BasinGraph(
        (xa, xb),
        pair_hops,
        lambda s: (s[0] * spacing, s[1] * spacing),
        a.footprint | b.footprint,
        a.zone | b.zone,
        defects=2,
    )


def live(x, spacing, formed_at, rng):
    """Return the live basin of a walker at `x` and its chain (equal weights)."""
    *_, pool = rounds([walker(x, spacing)], **RULES)
    (basin,), _ = step(pool, rng, formed_at)
    K, X = chain(pool[0])
    return basin, ChainFactor(K, X, np.zeros(len(K))), K, X


@pytest.mark.parametrize("elapsed", [0.0, 3.0])
def test_contact_restarts_both_from_alpha_t(elapsed):
    """Contact kills both draws: each basin restarts from a state of its alpha(t).

    Gap: no lint or ratchet brings two live basins into contact; restart_basin
    is checked for one disturbed basin only.
    """
    rng = np.random.default_rng(5)
    a, fa, Ka, Xa = live(0, 0.4, 1.0, rng)
    b, fb, Kb, Xb = live(6, 0.4, 2.0, rng)
    time = 2.0 + elapsed
    restarts = restart_on_contact([(a, fa), (b, fb)], time, rng)
    for r, basin, K, X in ((restarts[0], a, Ka, Xa), (restarts[1], b, Kb, Xb)):
        Q = K - np.diag(K.sum(axis=1) + X.sum(axis=1))
        p = expm(Q * (time - basin.formed_at))[0]
        assert r.alpha == pytest.approx(p / p.sum(), abs=1e-9)
        assert (r.time, r.form, r.basin) == (time, "sample", None)
        assert 0 <= r.state < len(K) and r.alpha[r.state] > 0
    if elapsed == 0.0:
        assert restarts[1].state == 0  # B formed at the contact: its entry
    far, ff, *_ = live(7, 0.4, 2.0, rng)
    with pytest.raises(ValueError, match="do not overlap"):
        restart_on_contact([(a, fa), (far, ff)], time, rng)
    for count in ([(a, fa)], [(a, fa), (b, fb), (far, ff)]):
        with pytest.raises(ValueError, match="exactly two"):
            restart_on_contact(count, time, rng)


@pytest.mark.parametrize("xa, xb", [(0, 1), (-3, 3)])
def test_merge_within_ceiling_is_the_joint_chain(xa, xb):
    """A merged basin that closes within the ceiling is the joint chain of both.

    Its states are the pairs with each walker inside 1 a0 of its own entry, its
    exits the pairs where one walker reaches 1 a0, and it forms with one draw.
    Gap: no lint or ratchet explores a basin of two defects.
    """
    n = reach(0.4)
    m = merge(pair(xa, xb, 0.4), np.random.default_rng(3), 7.5, **RULES)
    e = m.exploration
    inside = {
        (a, b)
        for a in range(xa - n, xa + n + 1)
        for b in range(xb - n, xb + n + 1)
        if a < b
    }
    assert e.status == "ready" and set(e.states) == inside
    assert m.merge_rule == MERGE_RULE and m.ordinary == []
    assert all(x.reason == "displacement" for x in e.exits.values())
    assert all(
        max(abs(s[0] - xa), abs(s[1] - xb)) == n + 1 and len(x.displacement) == 2
        for s, x in e.exits.items()
    )
    K, X = chain(e)
    row = {s: i for i, s in enumerate(e.states)}
    joint = np.zeros_like(K)
    for s in e.states:
        for h in pair_hops(s):
            if h.target in row:
                joint[row[s], row[h.target]] += 1.0
    assert np.array_equal(K, joint)
    assert X.sum() == pytest.approx(
        sum(h.target not in row for s in e.states for h in pair_hops(s))
    )
    assert m.basin is not None and m.basin.formed_at == 7.5
    assert m.basin.footprint == pair(xa, xb, 0.4).footprint


@pytest.mark.parametrize("xa, xb, n_hops", [(0, 1, 2), (0, 5, 4)])
def test_merge_past_ceiling_dissolves(xa, xb, n_hops):
    """A merged basin past the ceiling dissolves: every hop of both is ordinary.

    Gap: no lint or ratchet explores a basin of two defects.
    """
    g = pair(xa, xb, 0.15)
    m = merge(g, np.random.default_rng(3), 7.5, **RULES)
    assert m.exploration.status == "dissolved" and len(m.exploration.states) == 64
    assert m.basin is None and m.merge_rule == MERGE_RULE
    assert [(o.rate, o.moved) for o in m.ordinary] == [(1.0, g.footprint)] * n_hops


@pytest.mark.parametrize("distance, apart", [(14, False), (15, True)])
def test_dissolved_pair_reforms_once_apart(distance, apart):
    """A dissolved pair stays ordinary while two zones share an atom, then re-forms.

    Gap: no lint or ratchet runs a dissolved pair.
    """
    graphs = [walker(0, 0.15), walker(distance, 0.15)]
    out = reform(graphs, np.random.default_rng(3), 4.0, **RULES)
    if not apart:
        assert out is None
        return
    basins, ordinary = out
    assert ordinary == [] and [b.formed_at for b in basins] == [4.0, 4.0]
    assert [b.zone for b in basins] == [g.zone for g in graphs]
