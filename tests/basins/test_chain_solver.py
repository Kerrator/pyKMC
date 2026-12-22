"""Tests of pykmc.basins.chain_solver: solve, sampler law, format and balance."""

import dataclasses
from fractions import Fraction

import numpy as np
import pytest
import scipy.linalg

from pykmc.basins.chain_solver import (
    EntryError,
    Exit,
    FirstPassageSampler,
    Saddle,
    State,
    SuperbasinEntry,
    read_entry,
    solve_chain,
    write_entry,
)


def exact_solve(K, X):
    """Exact rational tau, B, second moment and n-bar = N q - 1 of the float64
    rates (every float is an exact rational): an independent solve by
    Gauss-Jordan on Fractions."""
    n, m = X.shape
    F = [[Fraction(float(v)) for v in row] for row in K]
    out = [
        sum(F[i][j] for j in range(n) if j != i) + sum(Fraction(float(v)) for v in X[i])
        for i in range(n)
    ]
    A = [[(out[i] if i == j else -F[i][j]) for j in range(n)] for i in range(n)]

    def solve(cols):
        M = [A[i][:] + [c[i] for c in cols] for i in range(n)]
        for c in range(n):
            p = next(r for r in range(c, n) if M[r][c] != 0)
            M[c], M[p] = M[p], M[c]
            inv = 1 / M[c][c]
            M[c] = [x * inv for x in M[c]]
            for r in range(n):
                if r != c and M[r][c] != 0:
                    f = M[r][c]
                    M[r] = [x - f * y for x, y in zip(M[r], M[c], strict=True)]
        return [[M[i][n + k] for k in range(len(cols))] for i in range(n)]

    ones = [Fraction(1)] * n
    rcols = [[Fraction(float(X[i, j])) for i in range(n)] for j in range(m)]
    sol = solve([ones, out] + rcols)
    tau = [row[0] for row in sol]
    m2 = [2 * row[0] for row in solve([tau])]
    return (
        np.array([float(t) for t in tau]),
        np.array([[float(v) for v in row[2:]] for row in sol]),
        np.array([float(v) for v in m2]),
        np.array([float(row[1] - 1) for row in sol]),
    )


def three_state(k12=3.0, k21=2.0, k23=5.0):
    K = np.array([[0.0, k12], [k21, 0.0]])
    X = np.array([[0.0], [k23]])
    return K, X, (k12 + k21 + k23) / (k12 * k23), np.array([1.0])


def two_exit(k12=3.0, k21=2.0, ka=1.5, kb=0.7):
    K = np.array([[0.0, k12], [k21, 0.0]])
    X = np.array([[ka, 0.0], [0.0, kb]])
    det = ka * k21 + ka * kb + k12 * kb
    return K, X, (k12 + k21 + kb) / det, np.array([ka * (k21 + kb), k12 * kb]) / det


def toy():
    """The #246 toy: 0<->1 at 5, 1<->2 at 1, exit A from 0 at 0.2, B from 2 at 2."""
    K = np.array([[0.0, 5.0, 0.0], [5.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
    X = np.array([[0.2, 0.0], [0.0, 0.0], [0.0, 2.0]])
    return K, X, 185 / 67, np.array([17 / 67, 50 / 67])


CHAINS = {
    "three_state": three_state(),
    "toy": toy(),
    "two_exit": two_exit(),
    # flicker 1e12 times faster than the escape
    "stiff_1e12": three_state(k12=1e12, k21=1e12, k23=1.0),
    # 1e16: 1e16 + 1 is not a float64, so LU on -Q loses the escape entirely
    "stiff_1e16": three_state(k12=1e16, k21=1e16, k23=1.0),
}


@pytest.mark.parametrize("name", list(CHAINS))
def test_gth_solve_equals_closed_forms_and_exact_solve(name):
    """tau, B, the second moment and n-bar from every row equal the exact solve of
    the rates.

    Gap: no lint or ratchet runs the chain solver; nothing else checks GTH on
    a stiff chain, where a plain float64 inverse fails.
    """
    K, X, tau1, B1 = CHAINS[name]
    sol = solve_chain(K, X)
    tau, B, m2, hops = exact_solve(K, X)
    np.testing.assert_allclose(sol.tau[0], tau1, rtol=1e-14)
    np.testing.assert_allclose(sol.B[0], B1, rtol=0, atol=1e-15)
    np.testing.assert_allclose(sol.tau, tau, rtol=1e-14)
    np.testing.assert_allclose(sol.B, B, rtol=0, atol=1e-15)
    np.testing.assert_allclose(sol.second_moment, m2, rtol=1e-14)
    np.testing.assert_allclose(sol.hops, hops, rtol=1e-14)
    if name == "toy":  # n-bar from state 0, q_i = -Q_ii (provisional, OQ15)
        np.testing.assert_allclose(sol.hops[0], 900 / 67, rtol=1e-9)


# neb210c window chain of the 37-SIA <100> loop: class energies and class
# saddles (eV, analysis/05 period_chain.json) and the lumped copy graph.
CLASS_E = dict(
    S=0.0,
    T=0.007720208777755033,
    F=0.013210909026990217,
    G=0.017965104167766793,
    P=0.051469169431584305,
    N=0.04341044446664455,
    M=0.04312055326408881,
)
CLASS_SADDLE = {
    ("F", "S"): 0.014001293002365856,
    ("F", "T"): 0.01660729322975385,
    ("G", "T"): 0.028770541390258586,
    ("F", "P"): 0.05616861311864341,
    ("G", "P"): 0.05606027249359613,
    ("N", "P"): 0.06038875934518728,
    ("M", "N"): 0.0490987704224608,
}
LUMPS = ["S", "T", "Fp", "Fm", "Gp", "Gm", "Pa", "Na", "M", "Nb", "Pb"]
LUMP_CLASS = dict(
    S="S", T="T", Fp="F", Fm="F", Gp="G", Gm="G", Pa="P", Na="N", M="M", Nb="N", Pb="P"
)
NCOPY = dict(S=1, T=4, Fp=4, Fm=4, Gp=4, Gm=4, Pa=4, Na=4, M=8, Nb=4, Pb=4)
LINKS = [
    ("S", "Fp", 0, 4),
    ("Fp", "S", 0, 1),
    ("S", "Fm", 0, 4),
    ("Fm", "S", 0, 1),
    ("Fp", "T", 0, 1),
    ("T", "Fp", 0, 1),
    ("Fm", "T", 0, 1),
    ("T", "Fm", 0, 1),
    ("T", "Gp", 0, 2),
    ("Gp", "T", 0, 2),
    ("T", "Gm", 0, 2),
    ("Gm", "T", 0, 2),
    ("Fp", "Pa", 0, 1),
    ("Pa", "Fp", 0, 1),
    ("Gp", "Pa", 0, 1),
    ("Pa", "Gp", 0, 1),
    ("Pa", "Na", 0, 1),
    ("Na", "Pa", 0, 1),
    ("Na", "M", 0, 2),
    ("M", "Na", 0, 1),
    ("M", "Nb", 0, 1),
    ("Nb", "M", 0, 2),
    ("Nb", "Pb", 0, 1),
    ("Pb", "Nb", 0, 1),
    ("Pb", "Gm", +1, 1),
    ("Gm", "Pb", -1, 1),
    ("Pb", "Fm", +1, 1),
    ("Fm", "Pb", -1, 1),
]
BRIDGE = {"Pa", "Na", "M", "Nb", "Pb"}
EXITS = [("S", 1), ("S", -1), ("Pa", 1), ("Pb", -2)]


def neb210_window(nu=1.0e13):
    window = [
        (lump, k)
        for k in (-1, 0, 1)
        for lump in LUMPS
        if not (lump == "S" and k != 0) and not (k == 1 and lump in BRIDGE)
    ]
    names = window + EXITS
    idx = {nm: i for i, nm in enumerate(names)}
    states = [
        State(
            energy=CLASS_E[LUMP_CLASS[lump]],
            transient=(lump, k) in window,
            copies=NCOPY[lump],
            label=f"{lump}({k:+d})",
        )
        for lump, k in names
    ]
    copies = {(a, b, s): c for a, b, s, c in LINKS}
    saddles, seen = [], set()
    for lump, k in window:
        for a, b, s, c in LINKS:
            if a != lump:
                continue
            i, j = idx[(lump, k)], idx[(b, k + s)]
            if (min(i, j), max(i, j)) in seen:
                continue
            seen.add((min(i, j), max(i, j)))
            pair = tuple(sorted((LUMP_CLASS[a], LUMP_CLASS[b])))
            saddles.append(
                Saddle(
                    a=i,
                    b=j,
                    energy=CLASS_SADDLE[pair],
                    prefactor_ab=nu,
                    prefactor_ba=nu,
                    copies_ab=c,
                    copies_ba=copies[(b, a, -s)],
                )
            )
    exits = [
        Exit(state=idx[e], cell_shift=[0, 0, e[1]], reason="window exit") for e in EXITS
    ]
    return SuperbasinEntry(
        entry_id="neb210c-window",
        entry_state=idx[("S", 0)],
        states=states,
        saddles=saddles,
        exits=exits,
        status="incomplete",
        geometry={
            "key_positions": np.arange(12.0).reshape(4, 3),
            "key_species": np.array([1, 1, 2, 1]),
        },
    )


def test_neb210_window_at_100k_equals_exact_solve():
    """The entry's rates at 100 K give tau, B and n-bar equal to an exact solve of
    the same rates.

    Gap: no lint or ratchet runs the chain solver or builds rates from a stored graph.
    """
    entry = neb210_window()
    K, X = entry.rates(100.0)
    sol = entry.solve(100.0)
    tau, B, m2, hops = exact_solve(K, X)
    np.testing.assert_allclose(sol.tau, tau, rtol=1e-13)
    np.testing.assert_allclose(sol.B, B, rtol=0, atol=1e-14)
    np.testing.assert_allclose(sol.second_moment, m2, rtol=1e-13)
    np.testing.assert_allclose(sol.hops, hops, rtol=1e-13)
    # analysis/05 and the slice-1 demo (exact rational solve), entry state S(0)
    np.testing.assert_allclose(sol.tau[0], 2.1916573803741143e-10, rtol=1e-13)
    np.testing.assert_allclose(
        sol.B[0],
        [
            0.4956095393587403,
            0.49560953935874047,
            0.004390460641238566,
            0.004390460641238569,
        ],
        rtol=0,
        atol=1e-13,  # the demo rounds the same rates in another order
    )
    assert entry.balance_residual(100.0) < 1e-12


def _split(record):
    """Return a record's numeric float fields (scalars and float lists, such as
    the exit displacement) and its other, discrete fields (ids, labels, integer
    lattice shifts)."""
    fields = dataclasses.asdict(record)

    def is_float(v):
        if isinstance(v, float):
            return True
        return isinstance(v, list) and any(isinstance(x, float) for x in v)

    floats = {k: v for k, v in fields.items() if is_float(v)}
    return floats, {k: v for k, v in fields.items() if k not in floats}


def test_entry_round_trip(tmp_path):
    """A written entry reads back to the same graph, geometry and solve: discrete
    fields exactly, numbers within tolerance.

    Gap: nothing else writes or reads `superbasin-entry/1`.
    """
    entry = neb210_window()
    back = read_entry(write_entry(entry, tmp_path / "e"))
    assert back.entry_state == entry.entry_state
    for mine, theirs in (
        (entry.states, back.states),
        (entry.saddles, back.saddles),
        (entry.exits, back.exits),
    ):
        assert len(mine) == len(theirs)
        for a, b in zip(mine, theirs, strict=True):
            (fa, da), (fb, db) = _split(a), _split(b)
            assert da == db and sorted(fa) == sorted(fb)
            for k in fa:
                np.testing.assert_allclose(fb[k], fa[k], rtol=1e-14, atol=1e-12)
    assert sorted(back.geometry) == sorted(entry.geometry)
    for key, value in entry.geometry.items():
        value = np.asarray(value)
        if np.issubdtype(value.dtype, np.floating):
            np.testing.assert_allclose(
                back.geometry[key], value, rtol=1e-14, atol=1e-12
            )
        else:
            np.testing.assert_array_equal(back.geometry[key], value)
    np.testing.assert_allclose(back.solve(300.0).B, entry.solve(300.0).B, rtol=1e-14)


def _break_copies(e):
    e.saddles[0].copies_ab += 1


def _saddle_below_end(e):
    e.saddles[0].energy = (
        max(e.states[e.saddles[0].a].energy, e.states[e.saddles[0].b].energy) - 1e-3
    )


def _second_saddle_for_a_pair(e):
    s = e.saddles[0]
    e.saddles.append(
        Saddle(
            a=s.b,
            b=s.a,
            energy=s.energy + 0.01,
            prefactor_ab=1e13,
            prefactor_ba=1e13,
            copies_ab=s.copies_ba,
            copies_ba=s.copies_ab,
        )
    )


def _constant_prefactors_differ(e):
    e.saddles[0].prefactor_ab *= 2.0


def _cycle_does_not_close(e):
    for sd in e.saddles:
        sd.prefactor_source = "htst"
    e.saddles[0].prefactor_ab *= 2.0


def _broken_cycle_in_second_component(e):
    """A second component (three transient states, one exit) whose directional
    prefactors multiply to 2 around its cycle."""
    n = len(e.states)
    e.states += [
        State(0.0, True),
        State(0.0, True),
        State(0.0, True),
        State(0.0, False),
    ]
    e.saddles += [
        Saddle(n, n + 1, 0.1, 2e13, 1e13, prefactor_source="htst"),
        Saddle(n + 1, n + 2, 0.1, 1e13, 1e13, prefactor_source="htst"),
        Saddle(n + 2, n, 0.1, 1e13, 1e13, prefactor_source="htst"),
        Saddle(n, n + 3, 0.2, 1e13, 1e13, prefactor_source="htst"),
    ]
    e.exits.append(Exit(state=n + 3, reason="test"))


@pytest.mark.parametrize(
    "breaker, reason",
    [
        (_break_copies, "copies break balance"),
        (_saddle_below_end, "below an end"),
        (_second_saddle_for_a_pair, "a second saddle"),
        (_constant_prefactors_differ, "constant prefactors differ"),
        (_cycle_does_not_close, "close around a cycle"),
        (_broken_cycle_in_second_component, "close around a cycle"),
    ],
)
def test_entry_that_breaks_balance_is_refused_on_load(tmp_path, breaker, reason):
    """A file whose copies break g_i m_ij = g_j m_ji, whose two rates do not share
    one saddle energy, or whose prefactors break detailed balance (constant ones
    unequal, or ratios that do not close around a cycle, in any connected
    component) is refused when read, for that reason; the record is otherwise
    well formed (states, saddles and exits all written).

    Gap: nothing else reads `superbasin-entry/1`.
    """
    entry = neb210_window()
    path = write_entry(entry, tmp_path / "e")
    breaker(entry)
    import json
    from dataclasses import asdict

    data = json.loads(path.read_text())
    data["states"] = [asdict(s) for s in entry.states]
    data["saddles"] = [asdict(s) for s in entry.saddles]
    data["exits"] = [asdict(e) for e in entry.exits]
    path.write_text(json.dumps(data))
    with pytest.raises(EntryError, match=reason):
        read_entry(path)


def toy_entry():
    """States 0, 1, 2; 0<->1 at 5, 1<->2 at 1, exit A from 0 at 0.2 and exit B
    from 2 at 2 (s^-1, any T: every energy is 0, the prefactors are the rates)."""
    return SuperbasinEntry(
        entry_id="toy",
        entry_state=0,
        states=[State(0.0, True), State(0.0, True), State(0.0, True)]
        + [State(0.0, False), State(0.0, False)],
        saddles=[
            Saddle(0, 1, 0.0, 5.0, 5.0),
            Saddle(1, 2, 0.0, 1.0, 1.0),
            Saddle(0, 3, 0.0, 0.2, 0.2),
            Saddle(2, 4, 0.0, 2.0, 2.0),
        ],
        exits=[Exit(state=3, reason="A"), Exit(state=4, reason="B")],
    )


F = Fraction
# start, closed-form mean exit time and P(exit A) (#246, 10 Dec additions);
# None: GTH from the entry state is the reference
SAMPLER_LAW = {
    "neb210_entry_state": (neb210_window, 300.0, 0, (1e-13, 3e-12, 2e-11), None),
    "toy_state0": (toy_entry, 300.0, 0, (0.1, 1.0, 5.0), (F(185, 67), F(17, 67))),
    "toy_state1": (toy_entry, 300.0, 1, (0.1, 1.0, 5.0), (F(179, 67), F(15, 67))),
    "toy_state2": (toy_entry, 300.0, 2, (0.1, 1.0, 5.0), (F(82, 67), F(5, 67))),
    "toy_alpha": (
        toy_entry,
        300.0,
        np.array([0.5, 0.3, 0.2]),
        (0.1, 1.0, 5.0),
        (F(813, 335), F(14, 67)),
    ),
}


@pytest.mark.parametrize("name", list(SAMPLER_LAW))
def test_sampler_law_is_the_chain_law(name):
    """From any start alpha the exact sampler's law is the chain's: tau and B are
    alpha tau and alpha B (GTH, and the closed forms), P(T <= t) equals
    1 - alpha exp(Qt) 1 and its density by exit equals alpha exp(Qt) R.

    Gap: no lint or ratchet runs the sampler; sampled frequencies are evidence only.
    """
    build, temperature, start, times, closed = SAMPLER_LAW[name]
    entry = build()
    K, X = entry.rates(temperature)
    sampler = entry.sampler(temperature, start)
    assert sampler.mode == "spectral"
    sol = solve_chain(K, X)
    alpha = sampler.alpha
    np.testing.assert_allclose(sampler.tau, alpha @ sol.tau, rtol=1e-14)
    np.testing.assert_allclose(sampler.B, alpha @ sol.B, rtol=0, atol=1e-15)
    if closed is not None:
        tau, p_a = closed
        np.testing.assert_allclose(sampler.tau, float(tau), rtol=1e-9)
        np.testing.assert_allclose(sampler.B, [float(p_a), float(1 - p_a)], atol=1e-9)
    np.testing.assert_allclose(
        sampler.cdf_exit(1e3 * sampler.tau, 0)[0], sampler.B[0], rtol=1e-12
    )
    Q = K.copy()
    np.fill_diagonal(Q, -(K.sum(1) + X.sum(1)))
    for t in times:
        survival = alpha @ scipy.linalg.expm(Q * t) @ np.ones(len(Q))
        cdf = sum(sampler.cdf_exit(t, e)[0] for e in range(X.shape[1]))
        np.testing.assert_allclose(cdf, 1.0 - survival, rtol=1e-10, atol=1e-14)
        flux = alpha @ scipy.linalg.expm(Q * t) @ X
        dt = t * 1e-4  # smaller steps cancel digits; larger ones add truncation
        dcdf = np.array(
            [
                (sampler.cdf_exit(t + dt, e) - sampler.cdf_exit(t - dt, e))[0]
                / (2 * dt)
                for e in range(X.shape[1])
            ]
        )
        np.testing.assert_allclose(dcdf, flux, rtol=1e-5)


TOY_QSD = (0.429404749, 0.411957476, 0.158637775)  # 9 digits, #246
# start, dt, alpha(dt) reference (a 60-digit series sharing no code, #246),
# its tolerance (absolute), and whether the survival is below 1e-300
OCCUPATION = {
    "dt0_state": (0, 0.0, (1.0, 0.0, 0.0), 0.0, False),
    "dt0_alpha": ([0.5, 0.3, 0.2], 0.0, (0.5, 0.3, 0.2), 1e-15, False),
    "dt0.001": (
        0,
        0.001,
        (0.995024419321, 0.004973091982, 0.000002488697),
        1e-12,
        False,
    ),
    "dt0.2": (0, 0.2, (0.555516935493, 0.400551974106, 0.043931090402), 1e-12, False),
    "dt5": (0, 5.0, (0.429404900683, 0.411957580615, 0.158637518702), 1e-12, False),
    "survival_underflow": (0, 2000.0, TOY_QSD, 1e-9, True),
}


@pytest.mark.parametrize("name", list(OCCUPATION))
def test_conditional_occupation(name):
    """alpha(t) = alpha exp(Qt) / (alpha exp(Qt) 1) from the stored factorisation
    sums to one, is alpha at t = 0, matches an independent series, and is the QSD,
    finite, once the survival underflows.

    Gap: nothing else propagates a basin's occupation (the restart of a
    disturbed basin, spec section 4a).
    """
    start, dt, reference, atol, underflow = OCCUPATION[name]
    factor = toy_entry().solve(300.0).factor
    assert factor.route == "spectral", factor.reason
    occupation = factor.occupation(start, dt)
    assert np.all(np.isfinite(occupation))
    np.testing.assert_allclose(occupation.sum(), 1.0, rtol=0, atol=1e-15)
    np.testing.assert_allclose(occupation, reference, rtol=0, atol=atol)
    assert (factor.log_survival(start, dt) < np.log(1e-300)) == underflow
    if underflow:
        np.testing.assert_allclose(occupation, factor.qsd, rtol=0, atol=1e-15)
        np.testing.assert_allclose(factor.qsd, TOY_QSD, rtol=0, atol=1e-9)
    if dt == 0 and np.ndim(start) == 0:
        rng = np.random.default_rng(0)
        assert {factor.draw_state(start, dt, rng) for _ in range(20)} == {start}


# two states: 0 -> 1 at a, 1 -> 0 at b, exit g = 1 from state 1; the weights
# given to the factor (ln pi); whether the slow gap is beyond double precision.
# Reversible weights are pi = (b, a); uniform weights do not symmetrise Q when
# a != b. The #301 rows are the flicker chain a = b = w.
TWO_STATE_QSD = {
    "non_reversible_uniform_weights": (5.0, 15.0, np.zeros(2), False),
    "stiff_1e12_unequal_weights": (1e12, 3e12, np.log([3.0, 1.0]), False),
    "stiff_1e16_unequal_weights": (1e16, 3e16, np.log([3.0, 1.0]), True),
    "flicker_1e12": (1e12, 1e12, np.zeros(2), False),
    "flicker_1e16": (1e16, 1e16, np.zeros(2), True),
    # just past the floor: the bound is 1.8 true relaxation times
    "flicker_1e15": (1e15, 1e15, np.zeros(2), True),
}


@pytest.mark.parametrize("name", list(TWO_STATE_QSD))
def test_qsd_and_decay_rate_equal_the_left_eigenvector(name):
    """The factor's QSD is the left eigenvector of Q's slowest mode and its decay
    rate that mode's rate, whichever route it takes (stiff, or weights that do
    not symmetrise Q). The QSD stands in for alpha(t) only past ln 1e9
    relaxation times (an upper bound where the gap is unresolved): before it
    alpha(t) and ln P(T > t) are the exact propagator's, after it alpha(t) is
    the QSD and ln P(T > t) = ln c_1 - lambda_1 t; ln P(T > 0) = 0 (#301).

    Gap: nothing else computes a basin's QSD; the spectral route loses a stiff
    one and pi * r is not the left vector of a non-reversible chain.
    """
    a, b, log_weights, unresolved = TWO_STATE_QSD[name]
    K, X = np.array([[0.0, a], [b, 0.0]]), np.array([[0.0], [1.0]])
    factor = solve_chain(K, X, log_weights).factor
    # x Q = -lambda_1 x with Q = [[-a, a], [b, -(b + 1)]]: x proportional to
    # (b, a - lambda_1), the right vector to (a, a - lambda_1); lambda_1 the
    # small root of l^2 - (a + b + 1) l + a
    lam1 = 2 * a / ((a + b + 1) + np.sqrt((a + b + 1) ** 2 - 4 * a))
    qsd = np.array([b, a - lam1]) / (b + a - lam1)
    c1 = a * (b + a - lam1) / (a * b + (a - lam1) ** 2)  # from state 0
    np.testing.assert_allclose(factor.decay_rate, lam1, rtol=1e-9)
    np.testing.assert_allclose(factor.qsd, qsd, rtol=0, atol=1e-9)
    relax = factor.relaxation_time
    assert factor.stiff == unresolved and 0 < relax < 1.0 / lam1
    threshold = -np.log(1e-9) * relax
    Q = K - np.diag(K.sum(1) + X.sum(1))
    for start in (0, qsd):
        assert factor.log_survival(start, 0.0) == 0.0
    before = 0.5 * threshold
    p = scipy.linalg.expm(Q * before)[0]
    np.testing.assert_allclose(
        factor.occupation(0, before), p / p.sum(), rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        factor.log_survival(0, before), np.log(p.sum()), rtol=1e-12, atol=1e-14
    )
    after = 2.0 * threshold
    np.testing.assert_allclose(factor.occupation(0, after), qsd, rtol=0, atol=1e-9)
    np.testing.assert_allclose(
        factor.log_survival(0, after), np.log(c1) - lam1 * after, rtol=1e-12, atol=1e-15
    )


def flicker_on_resolved_gap():
    """0 -> 1 at 1e7, 1 -> 0 at 3e6, 1 <-> 2 at 1, exits 0.2 from 0 and 1 from 2:
    a fast flicker on a resolved slow gap (relaxation time 0.47 s)."""
    K = np.array([[0.0, 1e7, 0.0], [3e6, 0.0, 1.0], [0.0, 1.0, 0.0]])
    return K, np.array([[0.2, 0.0], [0.0, 0.0], [0.0, 1.0]]), 1e-9


def slow_internal_unit_exits():
    """Internal rates of order 0.005, a unit exit from every state: P(T > t) =
    e^-t from any start (it underflows by t = 800), relaxation time 348."""
    K = np.array([[0.0, 0.005, 0.0], [0.01, 0.0, 0.005], [0.0, 0.002, 0.0]])
    return K, np.ones((3, 1)), 1000.0


@pytest.mark.parametrize(
    "build",
    [flicker_on_resolved_gap, slow_internal_unit_exits],
    ids=lambda f: f.__name__,
)
def test_qsd_route_propagates_exactly_before_the_relaxation_time(build):
    """On the QSD route, before the relaxation threshold, alpha(t) and
    ln P(T > t) are the exact propagator's, finite where the survival underflows
    (scaled by the slowest mode, spec section 4a); ln P(T > 0) = 0.

    Gap: the QSD shortcut and the unscaled expm both pass the two-state rows;
    nothing else propagates a non-reversible basin before it relaxes.
    """
    K, X, dt = build()
    factor = solve_chain(K, X, np.zeros(3)).factor
    assert factor.route == "qsd" and dt < -np.log(1e-9) * factor.relaxation_time
    assert factor.log_survival(0, 0.0) == 0.0
    Q = K - np.diag(K.sum(1) + X.sum(1))
    exits = X.sum(1)
    if np.all(exits == exits[0]):  # survival e^-gt exactly; occupation internal
        G = K - np.diag(K.sum(1))
        p, log_s = scipy.linalg.expm(G * dt)[0], -exits[0] * dt
    else:
        p = scipy.linalg.expm(Q * dt)[0]
        log_s = np.log(p.sum())
    np.testing.assert_allclose(
        factor.occupation(0, dt), p / p.sum(), rtol=0, atol=1e-12
    )
    # ln P(T > t): absolute error = relative error of the survival
    np.testing.assert_allclose(
        factor.log_survival(0, dt), log_s, rtol=1e-12, atol=1e-14
    )


def line40():
    """40 states, unit nearest-neighbour rates, a unit common exit at every state
    and a unit rare exit at the far end (rare-exit probability ~2.6e-17)."""
    n = 40
    K = np.zeros((n, n))
    for i in range(n - 1):
        K[i, i + 1] = K[i + 1, i] = 1.0
    X = np.zeros((n, 2))
    X[:, 0] = 1.0
    X[-1, 1] = 1.0
    return K, X, np.ones(n)


def cold_entry():
    """At 10 K: states at 0, -1 (transient) and -1.1 eV (exit), saddles at 0 and
    -1 eV, unit prefactors; the 1 -> 0 rate e^-1160 underflows to 0, so the two
    slowest modes coincide (both 1 /s)."""
    entry = SuperbasinEntry(
        entry_id="cold",
        entry_state=0,
        states=[State(0.0, True), State(-1.0, True), State(-1.1, False)],
        saddles=[Saddle(0, 1, 0.0, 1.0, 1.0), Saddle(1, 2, -1.0, 1.0, 1.0)],
        exits=[Exit(state=2, reason="test")],
    )
    entry.check()
    return entry


def cold_10k():
    """The cold entry's rates: tau = 2 s and 1 s, Boltzmann weights e^(+-1160)."""
    entry = cold_entry()
    K, X = entry.rates(10.0)
    np.testing.assert_allclose(solve_chain(K, X).tau, [2.0, 1.0], rtol=1e-14)
    return K, X, entry.weights(10.0)


def partly_stiff():
    """Flicker 1e10 between two states, a 1e3 exit from each: the slowest mode
    misses the mean time given each exit by 5e-8 and the walk needs 1e7 hops
    per draw, so no route but the fallback."""
    w = 1e10
    return np.array([[0.0, w], [w, 0.0]]), np.array([[1e3, 0.0], [0.0, 1e3]]), None


@pytest.mark.parametrize(
    "K, X, weights, route, why",
    [
        (
            CHAINS["stiff_1e16"][0],
            CHAINS["stiff_1e16"][1],
            np.array([1.0, 1.0]),
            "qsd",
            "eigenvalue",
        ),
        (
            np.array([[0.0, 3.0], [1.0, 0.0]]),
            np.array([[1.0], [1.0]]),
            np.array([1.0, 1.0]),
            "qsd",  # a unit exit from both states: T is exp(-t) from any start
            "not reversible",
        ),
        (*line40(), "walk", "exit 1"),
        (*cold_10k(), "walk", "not representable"),
        (*partly_stiff(), "fallback", "hops per draw"),
    ],
    ids=["stiff", "not_reversible", "rare_exit_line40", "cold_10K", "partly_stiff"],
)
def test_sampler_route_when_spectral_cannot_be_trusted(K, X, weights, route, why):
    """When the spectral form cannot be trusted (stiff, not reversible, a rare exit
    the spectral sums cannot resolve, weights out of float range) the sampler
    records the route it takes and why: on the slowest-mode and walk routes the
    drawn law's mean and second moment are GTH's to 1e-9; on the fallback the
    exit law is B and the mean time tau, and the time law exponential.

    Gap: no lint or ratchet runs the sampler off its spectral route.
    """
    sampler = FirstPassageSampler(K, X, 0, weights)
    assert sampler.mode == route and why in sampler.reason, sampler.reason
    sol = solve_chain(K, X)
    np.testing.assert_allclose(sampler.B, sol.B[0], rtol=1e-14, atol=1e-30)
    np.testing.assert_allclose(sampler.tau, sol.tau[0], rtol=1e-14)
    times, _ = sampler.sample(np.random.default_rng(0), 4)
    assert sampler.last_fallback == (route == "fallback") and np.all(times > 0)
    if route == "fallback":
        np.testing.assert_allclose(
            sampler.cdf_exit(sol.tau[0], 0)[0],
            sol.B[0, 0] * (1 - np.exp(-1.0)),
            rtol=1e-14,
        )
    else:
        np.testing.assert_allclose(sampler.law_mean, sol.tau[0], rtol=1e-9)
        np.testing.assert_allclose(
            sampler.law_second_moment, sol.second_moment[0], rtol=1e-9
        )


@pytest.mark.parametrize("name", ["stiff_1e12", "stiff_1e16"])
def test_stiff_route_draws_the_slowest_mode(name):
    """On the two-state chain (flicker w each way, exit g = 1 from state 1) at
    w = 1e12 and 1e16 the stiff route's drawn law has mean (2w + g) / (w g) and
    is exponential at the slowest decay rate
    lambda_1 = 2wg / ((2w + g) + sqrt((2w + g)^2 - 4wg)), both to 1e-9 (#301).

    Gap: the spectral sampler cannot draw from these chains; nothing else draws
    a stiff basin's exit time.
    """
    K, X, closed_tau, _ = CHAINS[name]
    w, g = K[0, 1], X[1, 0]
    lam1 = 2 * w * g / ((2 * w + g) + np.sqrt((2 * w + g) ** 2 - 4 * w * g))
    sampler = FirstPassageSampler(K, X, 0, np.ones(2))
    assert sampler.mode == "qsd", sampler.reason
    np.testing.assert_allclose(closed_tau, (2 * w + g) / (w * g), rtol=1e-15)
    np.testing.assert_allclose(sampler.law_mean, closed_tau, rtol=1e-9)
    np.testing.assert_allclose(sampler.decay_rate, lam1, rtol=1e-9)
    np.testing.assert_allclose(sampler.law_second_moment, 2 / lam1**2, rtol=1e-9)
    np.testing.assert_allclose(
        solve_chain(K, X, np.zeros(2)).factor.decay_rate, lam1, rtol=1e-9
    )


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_spectral_second_moment_of_a_rate_whose_square_overflows():
    """A one-state exit at 1e155 /s has the spectral second moment 2 / 1e155^2.

    That is 2e-310, subnormal but representable; squaring the rate first
    overflows and loses it to zero.

    Gap: no lint or ratchet runs the sampler at a rate whose square overflows.
    """
    sampler = FirstPassageSampler(np.zeros((1, 1)), np.array([[1e155]]), 0, np.ones(1))
    assert sampler.mode == "spectral", sampler.reason
    assert sampler.law_second_moment == pytest.approx(2e-310, rel=1e-6, abs=0)


ARITHMETIC_RANGE = {
    # slow state first: the multiplier overflows
    "overflow": lambda: solve_chain(
        np.array([[0.0, 1e-130], [1e200, 0.0]]), np.array([[0.0], [1e200]])
    ),
    # the same chain, fast state first: the multiplier underflows to zero
    "underflow": lambda: solve_chain(
        np.array([[0.0, 1e200], [1e-130, 0.0]]), np.array([[1e200], [0.0]])
    ),
    # one state, exit 1e-200 /s: tau 1e200 s, second moment 2e400 s^2 (inf)
    "second_moment": lambda: solve_chain(np.zeros((1, 1)), np.array([[1e-200]])),
    # degenerate slowest modes: the QSD power iteration does not converge
    "qsd_not_converged": lambda: cold_entry().solve(10.0).factor.occupation(0, 1.0),
}


@pytest.mark.parametrize("name", list(ARITHMETIC_RANGE))
def test_rates_beyond_float_range_are_reported_as_arithmetic_range(name):
    """Rates whose terms leave float64 range in the elimination, in either state
    order, a solved time or moment that is not finite, or a QSD whose power
    iteration did not converge, raise an arithmetic_range error, not a false
    closed-class error or an untrusted result (rescaling is not built).

    Gap: no lint or ratchet runs the solver at extreme rate ratios.
    """
    from pykmc.basins.chain_solver import ArithmeticRange

    with pytest.raises(ArithmeticRange, match="arithmetic_range"):
        ARITHMETIC_RANGE[name]()
