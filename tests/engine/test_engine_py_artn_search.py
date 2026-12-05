"""The ARTn search worker operation on the dimer's dedicated serial LAMMPS instance.

Serial: pytest tests/engine/test_engine_py_artn_search.py

The system is the dimer op tests' fcc Ni vacancy (4x4x4 cubic cells minus one
atom, shifted so no atom sits on a face); the central atom's hop into the
vacancy crosses the x and y boundaries, 1.185 eV with this potential.
"""

import numpy as np
import pytest

lammps = pytest.importorskip("lammps")

from mpi4py import MPI  # noqa: E402

import pykmc.py_artn  # noqa: E402
from pykmc.config import PartnConfig  # noqa: E402
from pykmc.dimer import DimerResult  # noqa: E402
from pykmc.engine import Engine  # noqa: E402
from pykmc.engine.py_artn_search import PyArtnSearchExtension  # noqa: E402
from pykmc.eventsearch.strategies.py_artn import py_artn_options  # noqa: E402

from .test_engine_dimer_search import (  # noqa: E402, F401 (fixtures)
    DELR_THR,
    HOP_BARRIER,
    _make_engine,
    _minimum_image,
    eam_config,
    vacancy,
)

# pyKMC's [pARTn] defaults; the rad push (1 Å) reaches the central atom only.
OPTIONS = py_artn_options(PartnConfig())
# A seed whose search reaches the hop. With these defaults most seeds end in
# eigenvalue_lost: the plain core has no perpendicular step limit out of the
# basin, so its first relaxation there undoes the strain of the two pushes.
HOP_SEED = 3


def _close(engine: Engine) -> None:
    instance = engine._extensions["PyArtnSearchExtension"]._force_engine
    if instance is not None:
        instance.close()
    engine.close()


def _search(engine: Engine, system, seed: int = HOP_SEED, **kwargs) -> DimerResult:  # noqa: ANN001
    request = dict(
        positions=system.positions,
        types=system.types,
        cell=system.cell,
        pbc=system.pbc,
        movable=np.arange(len(system.positions)),
        central_atom=system.central,
        seed=seed,
        options=OPTIONS,
    )
    request.update(kwargs)
    return engine.py_artn_search(**request)


class TestPyArtnSearchSerial:
    @pytest.fixture(autouse=True)
    def require_serial(self) -> None:
        if MPI.COMM_WORLD.Get_size() > 1:
            pytest.skip("serial tests must run without mpirun")

    @pytest.fixture
    def engine(self, eam_config, vacancy):  # noqa: ANN001, ANN201, F811
        engine = _make_engine(
            eam_config,
            None,
            vacancy.positions,
            vacancy.types,
            vacancy.cell,
            vacancy.pbc,
            PyArtnSearchExtension,
        )
        yield engine
        _close(engine)

    def test_finds_the_hop_and_counts_every_force_call(  # noqa: D102
        self,
        engine,  # noqa: ANN001
        vacancy,  # noqa: ANN001, F811
        monkeypatch,  # noqa: ANN001
    ) -> None:
        core = pykmc.py_artn.py_artn_search
        seen = {}

        def counted(positions, cell, pbc, mask, central, seed, query, **options):  # noqa: ANN001, ANN003, ANN202
            seen["calls"] = 0
            seen["masses"] = options["masses"]

            def query_counted(x):  # noqa: ANN001, ANN202
                seen["calls"] += 1
                return query(x)

            return core(
                positions, cell, pbc, mask, central, seed, query_counted, **options
            )

        monkeypatch.setattr("pykmc.engine.py_artn_search.run_py_artn", counted)
        result = _search(engine, vacancy)

        assert isinstance(result, DimerResult)
        assert result.success and result.reason is None
        assert result.seed == HOP_SEED
        assert result.e_saddle - result.e_start == pytest.approx(HOP_BARRIER, abs=0.02)
        assert result.curvature < 0
        assert min(result.delr1, result.delr2) < DELR_THR
        assert 0 < result.force_calls_saddle < result.force_calls_total
        assert result.force_calls_total == seen["calls"]
        # FIRE gets the instance's masses: the EAM file's 58.710, not ASE's 58.6934.
        instance = engine._extensions["PyArtnSearchExtension"]._force_engine
        expected = np.asarray(instance.lmp.numpy.extract_atom("mass"))[1]
        assert expected == pytest.approx(58.710)
        np.testing.assert_array_equal(seen["masses"], expected)
        assert seen["masses"].shape == (len(vacancy.positions),)

    def test_shares_the_dimer_instance_and_repeats_exactly(  # noqa: D102
        self,
        engine,  # noqa: ANN001
        vacancy,  # noqa: ANN001, F811
    ) -> None:
        extension = engine._extensions["PyArtnSearchExtension"]
        first = _search(engine, vacancy)
        instance = extension._force_engine
        assert instance is not None and instance.comm is MPI.COMM_SELF
        again = _search(engine, vacancy)
        assert extension._force_engine is instance
        for name, value in first._asdict().items():
            if isinstance(value, np.ndarray):
                assert np.array_equal(value, getattr(again, name)), name
            else:
                assert value == getattr(again, name), name


# pARTn's active volume on the Ni cell (edge 14.1 Å): movable within 4.0 Å,
# buffer 2.5 Å thick (to 6.5 Å).
AV_RADII = (4.0, 2.5)
AV_OPTIONS = {**OPTIONS, "av_radii": AV_RADII}
# A seed whose active-volume search reaches the hop; its barrier is 1.220 eV.
AV_HOP_SEED = 3


def _av_sets(system):  # noqa: ANN001, ANN202
    """The active volume's atoms and buffer, from the builder `partn_search` uses."""
    from pykmc.region import CoreShellParams, RegionStrategy

    rmov, rbuff = AV_RADII
    movable, buffer = RegionStrategy.create(
        "core_shell",
        config=CoreShellParams(
            center_atom=system.central, core_radius=rmov, shell_thickness=rbuff
        ),
    ).partition(system.positions, np.array(system.cell))
    av_idx = np.flatnonzero(movable | buffer)
    return av_idx, buffer[av_idx]


class TestPyArtnSearchAVSerial:
    @pytest.fixture(autouse=True)
    def require_serial(self) -> None:
        if MPI.COMM_WORLD.Get_size() > 1:
            pytest.skip("serial tests must run without mpirun")

    @pytest.fixture
    def engine(self, eam_config, vacancy):  # noqa: ANN001, ANN201, F811
        engine = _make_engine(
            eam_config,
            None,
            vacancy.positions,
            vacancy.types,
            vacancy.cell,
            vacancy.pbc,
            PyArtnSearchExtension,
        )
        yield engine
        _close(engine)

    @pytest.mark.parametrize("hold_buffer", [False, True])
    @pytest.mark.parametrize(
        ("backend", "energy_tol", "force_tol"),
        [
            ("lammps", dict(rel=1e-12), 1e-10),
            # The Rust EAM evaluator agrees with LAMMPS eam/alloy to round-off
            # of its own summation (tests/engine/test_rust_eam.py).
            ("rust", dict(abs=1e-8), 1e-9),
        ],
    )
    def test_the_core_gets_partns_active_volume_and_forces(  # noqa: D102
        self,
        engine,  # noqa: ANN001
        eam_config,  # noqa: ANN001, F811
        vacancy,  # noqa: ANN001, F811
        monkeypatch,  # noqa: ANN001
        hold_buffer: bool,
        backend: str,
        energy_tol: dict,
        force_tol: float,
    ) -> None:
        options = AV_OPTIONS
        if backend == "rust":
            from pykmc.engine import rust_eam

            missing = rust_eam.missing_library_message()
            if missing and not rust_eam.library_path().is_file():
                pytest.skip(missing)
            if missing:  # a file is there but unusable: a broken build
                pytest.fail(missing)
            options = {**AV_OPTIONS, "force_backend": "rust"}
        av_idx, buffer = _av_sets(vacancy)
        # The strategy's movable set, the atoms within rmov, less one neighbour
        # of the central atom, as [frozen_atoms] would hold it.
        offsets = _minimum_image(
            vacancy.positions[av_idx] - vacancy.positions[vacancy.central],
            vacancy.cell,
        )
        held = av_idx[np.argsort(np.linalg.norm(offsets, axis=1))[1]]
        movable = np.setdiff1d(av_idx[~buffer], [held])
        # After the start, two geometries move the inner and buffer atoms, as
        # the core does, and never the held atom. The first ("small") moves
        # every atom less than half the Rust evaluator's 0.5 A skin, so its
        # neighbour list is reused; the second ("moved") moves one buffer atom
        # past it, so the list is updated with the buffer moving.
        rng = np.random.default_rng(0)
        start = vacancy.positions[av_idx]
        moving = (av_idx != held)[:, None]
        small = start + moving * rng.uniform(-0.1, 0.1, (len(av_idx), 3))
        moved = start + moving * rng.normal(0, 0.05, (len(av_idx), 3))
        moved[np.flatnonzero(buffer)[0]] += [0.3, 0.0, 0.0]
        built = []
        if backend == "rust":
            rust_query = PyArtnSearchExtension._rust_query

            def recording(self: object, *args: object, **kwargs: object) -> object:
                built.append(rust_query(self, *args, **kwargs))
                return built[-1]

            monkeypatch.setattr(PyArtnSearchExtension, "_rust_query", recording)
        seen = {}

        def fake(positions, cell, pbc, mask, central, seed, query, **options):  # noqa: ANN001, ANN003, ANN202
            seen.update(positions=positions, pbc=pbc, mask=mask, central=central)
            seen["start"] = query(positions)
            seen["small"] = query(small)
            if built:
                seen["stats_small"] = dict(built[0].stats)
            seen["moved"] = query(moved)
            fields = dict.fromkeys(DimerResult._fields)
            fields.update(success=False, reason="stub", seed=seed)
            fields.update(force_calls_saddle=0, force_calls_total=0)
            return DimerResult(**fields)

        monkeypatch.setattr("pykmc.engine.py_artn_search.run_py_artn", fake)
        options = {**options, "av_hold_buffer": hold_buffer}
        result = _search(engine, vacancy, movable=movable, options=options)

        assert result.reason == "stub" and result.saddle_positions is None
        np.testing.assert_array_equal(seen["positions"], vacancy.positions[av_idx])
        assert av_idx[seen["central"]] == vacancy.central
        assert seen["pbc"].all()
        # The core moves the buffer, as pARTn's fix does, but not the held atom;
        # with av_hold_buffer it moves neither.
        np.testing.assert_array_equal(
            seen["mask"], (av_idx != held) & ~(buffer & hold_buffer)
        )
        assert 0 < buffer.sum() < len(av_idx) < len(vacancy.positions)
        # The forces of the active volume alone, built independently: zero on the buffer
        # and on the held atom.
        reference = _make_engine(
            eam_config,
            MPI.COMM_SELF,
            vacancy.positions[av_idx],
            [vacancy.types[i] for i in av_idx],
            vacancy.cell,
            np.ones(3, dtype=bool),
        )
        try:
            for name, x in (("start", start), ("small", small), ("moved", moved)):
                energy, forces = reference.get_energy_and_forces(x)
                forces[buffer | (av_idx == held)] = 0.0
                assert seen[name][0] == pytest.approx(energy, **energy_tol), name
                np.testing.assert_allclose(
                    seen[name][1], forces, rtol=0, atol=force_tol
                )
        finally:
            reference.close()
        assert np.abs(seen["start"][1][~buffer & (av_idx != held)]).max() > 0
        for x in (small, moved):
            assert np.array_equal(x[av_idx == held], start[av_idx == held])
        small_step = np.linalg.norm(small - start, axis=1)
        assert 0 < small_step[buffer].max() and small_step.max() < 0.25
        assert np.linalg.norm(moved - start, axis=1)[buffer].max() > 0.25
        if backend == "rust" and not hold_buffer:
            # One evaluator, built once at the start: the moving buffer is in
            # its mobile set. The small move reused its neighbour list; the
            # large one refreshed it. Neither rebuilt the cached background
            # (the held atom). With av_hold_buffer the buffer is background,
            # which the core never moves; these geometries move it, so the
            # evaluator rebuilds, and its numbers are checked above.
            (evaluator,) = built
            assert seen["stats_small"]["full_builds"] == 1
            assert seen["stats_small"]["frozen_change_rebuilds"] == 0
            assert seen["stats_small"]["local_refreshes"] == 0
            assert evaluator.stats["full_builds"] == 1
            assert evaluator.stats["frozen_change_rebuilds"] == 0
            assert evaluator.stats["local_refreshes"] == 1

    def test_a_av_search_maps_back_to_the_full_system(  # noqa: D102
        self,
        engine,  # noqa: ANN001
        vacancy,  # noqa: ANN001, F811
    ) -> None:
        av_idx, _ = _av_sets(vacancy)
        outside = np.setdiff1d(np.arange(len(vacancy.positions)), av_idx)
        result = _search(engine, vacancy, seed=AV_HOP_SEED, options=AV_OPTIONS)

        assert result.success and result.reason is None
        assert result.e_saddle - result.e_start == pytest.approx(HOP_BARRIER, abs=0.05)
        assert min(result.delr1, result.delr2) < DELR_THR
        for name in ("saddle_positions", "min1_positions", "min2_positions"):
            value = getattr(result, name)
            assert value.shape == vacancy.positions.shape
            np.testing.assert_array_equal(value[outside], vacancy.positions[outside])
        assert np.array_equal(result.mode[outside], np.zeros((len(outside), 3)))
        assert np.linalg.norm(result.mode) == pytest.approx(1.0)

    def test_only_the_search_instance_gets_search_cmdargs(  # noqa: D102
        self,
        eam_config,  # noqa: ANN001, F811
        vacancy,  # noqa: ANN001, F811
        monkeypatch,  # noqa: ANN001
    ) -> None:
        import dataclasses

        import pykmc.engine.lammps as engine_module

        opened = []
        real = engine_module.lammps

        def recording(**kwargs):  # noqa: ANN003, ANN202
            opened.append(kwargs["cmdargs"])
            return real(**kwargs)

        monkeypatch.setattr(engine_module, "lammps", recording)
        config = dataclasses.replace(eam_config)
        config.search_cmdargs = ["-echo", "none"]
        # The full path and the active-volume path each build the instance.
        for seed, options in ((HOP_SEED, OPTIONS), (AV_HOP_SEED, AV_OPTIONS)):
            opened.clear()
            engine = _make_engine(
                config,
                None,
                vacancy.positions,
                vacancy.types,
                vacancy.cell,
                vacancy.pbc,
                PyArtnSearchExtension,
            )
            try:
                _search(engine, vacancy, seed=seed, options=options)
            finally:
                _close(engine)
            assert [args[4:] for args in opened] == [[], ["-echo", "none"]]

    def test_neighbor_list_reuse_leaves_the_av_search_unchanged(  # noqa: D102
        self,
        engine,  # noqa: ANN001
        vacancy,  # noqa: ANN001, F811
    ) -> None:
        results = [
            _search(
                engine,
                vacancy,
                seed=AV_HOP_SEED,
                options={**AV_OPTIONS, "reuse_neighbor_list": reuse},
            )
            for reuse in (False, True)
        ]

        assert results[0].success and results[1].success
        assert results[1].force_calls_total == results[0].force_calls_total
        for name in ("e_start", "e_saddle", "e_min1", "e_min2"):
            assert getattr(results[1], name) == pytest.approx(
                getattr(results[0], name), abs=1e-8
            )
        np.testing.assert_allclose(
            results[1].saddle_positions, results[0].saddle_positions, atol=1e-6
        )

    def test_the_full_path_after_a_av_search_is_unchanged(  # noqa: D102
        self,
        engine,  # noqa: ANN001
        eam_config,  # noqa: ANN001, F811
        vacancy,  # noqa: ANN001, F811
    ) -> None:
        _search(engine, vacancy, options=AV_OPTIONS)
        after_av = _search(engine, vacancy)
        fresh = _make_engine(
            eam_config,
            None,
            vacancy.positions,
            vacancy.types,
            vacancy.cell,
            vacancy.pbc,
            PyArtnSearchExtension,
        )
        try:
            expected = _search(fresh, vacancy)
        finally:
            _close(fresh)
        for name, value in expected._asdict().items():
            if isinstance(value, np.ndarray):
                assert np.array_equal(value, getattr(after_av, name)), name
            else:
                assert value == getattr(after_av, name), name

    def test_a_skewed_cell_is_refused(self, engine, vacancy) -> None:  # noqa: ANN001, D102, F811
        cell = np.array(vacancy.cell)
        cell[1, 0] = 0.5
        with pytest.raises(ValueError, match="orthogonal cell"):
            _search(engine, vacancy, cell=cell, options=AV_OPTIONS)

    def test_the_rust_evaluator_gets_the_callers_pbc(  # noqa: D102
        self,
        engine,  # noqa: ANN001
        vacancy,  # noqa: ANN001, F811
        monkeypatch,  # noqa: ANN001
    ) -> None:
        """A Rust AV search on a non-periodic axis is refused by the evaluator.

        The active volume's LAMMPS box is periodic whatever the caller's pbc;
        the Rust evaluator must get the caller's pbc, and refuses it.

        Gap: the start-up check refuses such a cell before any search, so no
        ratchet run reaches the worker with it, and lint runs no code.
        """
        from pykmc.engine import rust_eam

        missing = rust_eam.missing_library_message()
        if missing and not rust_eam.library_path().is_file():
            pytest.skip(missing)
        if missing:  # a file is there but unusable: a broken build
            pytest.fail(missing)

        def never(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
            raise AssertionError("the core ran on a non-periodic axis")

        monkeypatch.setattr("pykmc.engine.py_artn_search.run_py_artn", never)
        with pytest.raises(
            ValueError, match="needs a fully periodic orthorhombic cell"
        ):
            _search(
                engine,
                vacancy,
                pbc=np.array([True, True, False]),
                options={**AV_OPTIONS, "force_backend": "rust"},
            )
