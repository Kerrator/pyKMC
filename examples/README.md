# Examples

Each subdirectory is a ready-to-run system with its input template. The examples shipped with `v1.0.0` also hold the outputs of a reference run in `expected_outputs/` (`pykmc.out`, `pykmc.events`, `pykmc.info`, `pykmc.log`), generated with `v1.0.0-rc1`, whose code is identical to `v1.0.0`, except `Cu_fcc_2047at_monovacancy` and `Fe_bcc_1999at_monovacancy`, whose reference runs were re-recorded with a later version with the tuned `[pARTn]` search block of their templates. To compare a run with them, see `compare_outputs.py`. The script compares `pykmc.info` exactly, and this version writes more to it, so expect that file to be reported as different. Event searches are random, so a run with other settings or another seed will not match them step for step: compare the energy barriers and the events found, not the trajectory.

The five older regression systems (`Ni_fcc_4000at_monovacancy+sia`, `Cu_fcc_sia`, `Fe_bcc_6746at_bivacancies`, `NiCr_fcc_447at_slab_monovacancy`, `NiSi_Surface`) live in `tests/regression/`.

## How to run an example

1. Copy the template input file. `input.in` is not tracked, so `input.in.template` stays untouched.
   ```bash
   cp input.in.template input.in
   ```
2. Edit `input.in` if needed.
3. Run the simulation. The templates are set up for at least 8 MPI ranks (`n_sessions = 7` plus one driver rank).
   ```bash
   mpirun -n 8 python -m pykmc -in input.in
   ```

## Parameter choices

The inputs follow the recommendations of the [best practices](../docs/best_practices.md) page of the documentation:
8 MPI ranks, a constant prefactor, `basin = False` and `recycle = False` by default, and an active volume only where
the cell is large enough for one. That page also says which settings have been measured on which kind of system;
several examples (Cu, Si, the alloy slab, the NiSi surface) use settings that have not been benchmarked.

## Checking the examples

Two checks cover the examples. The first runs no simulation:

```bash
python -m pytest tests/test_examples_inputs.py
```

It checks that every input loads, that the parser ignores none of its keys, that the files it points to exist, that
this README lists the example, and that `expected_outputs/` was made with the shipped parameters.

The second runs each entry's input (the shipped input, with a variant's keys set) for 3 KMC steps on as many MPI ranks
as that input asks for and compares each run with `scripts/examples_baseline.json`. It finds an example under
`examples/` or `tests/regression/`. The manual is `docs/dev_examples_ratchet.md`:

```bash
python scripts/examples_ratchet.py              # every entry but the large set
python scripts/examples_ratchet.py --smoke      # one entry per code path, lighter verdict
python scripts/examples_ratchet.py --large      # the Fe 6,746-atom bivacancy entries
python scripts/examples_ratchet.py --dry-check  # run nothing: stored seed records against their own entries
```

## Nickel

Nickel has weak elastic effects and is the simplest case.

- `Ni_fcc_2047at_monovacancy`: one vacancy. The simplest example.
- `Ni_fcc_4001at_sia`: one self-interstitial, for interstitial handling and symmetries.
- `tests/regression/Ni_fcc_4000at_monovacancy+sia`: vacancy-SIA recombination, run with an active volume
  (`rmov = 9`, `rbuff = 7`).

## Copper

Stronger elastic effects than nickel.

- [`Cu_FP`](Cu_FP/README.md): one vacancy and one interstitial in 8,788 sites, followed to recombination. A script prepares its input.
- `Cu_fcc_2047at_monovacancy`: one vacancy.
- `Cu_fcc_2049at_sia`: one self-interstitial.
- `tests/regression/Cu_fcc_sia`: vacancy-SIA recombination.

## Iron

- `Fe_bcc_1999at_monovacancy`: one vacancy in BCC iron.
- `Fe_bcc_1950at_50vac`: 50 vacancies in BCC iron.
- `Fe_bcc_1998at_divacancy`: two vacancies 13.0 A apart, with the FeP_mm `eam/fs` potential. While the vacancies stay
  apart, recycling (`recycle = True`) carries refined events from one step to the next.
- `Fe_bcc_3456at_monovacancy+sia`: one vacancy and one <110> dumbbell self-interstitial 16.83 A apart (a Frenkel
  pair), with the FeP_mm `eam/fs` potential and dimer + DAV searches on an active volume.
- `Fe_bcc_3457at_sia`: one relaxed <110> dumbbell self-interstitial, with the FeP_mm `eam/fs` potential and dimer +
  DAV searches on an active volume. Made from the cell above by filling its vacant site.
- `tests/regression/Fe_bcc_6746at_bivacancies`: four vacancies in a 2x1NN initial configuration, for basins and
  flickering. The input ships with `basin = False`.

## Silicon

- `cSi_511at_monovacancy`: one vacancy in diamond silicon, with a Stillinger-Weber potential and the `diamond/graph`
  atomic environment.
- `cSi_8000at_vac+sia`: vacancies and SIA in diamond silicon, with a Stillinger-Weber potential. For recombination.

## Alloys and surfaces

- `tests/regression/NiCr_fcc_447at_slab_monovacancy`: an FCC(100) NiCr surface slab with one top-surface vacancy, a
  demonstration of `atom_coloring_mode` (the contrast appears with `basin = True`; see the template header).
- `tests/regression/NiSi_Surface`: a Ni adatom on a silicon surface with a machine-learned potential
  (`pair_style mtp/extrapolation`, needs a LAMMPS build with the MLIP interface) and a direction bias.
