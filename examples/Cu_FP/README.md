# Cu Frenkel pair recombination

This guide runs one vacancy and one interstitial in a full periodic Cu cell until they recombine or the run stops.
It covers installation, a check, the run command and what to report. The checks, warnings and file
formats are described in [Cu Frenkel Pairs](../../docs/cu_frenkel_pairs.md).

**The settings are under validation.** No capture time or volume from this version has been compared
with an independent method yet.

## 1. Install on Linux

You need git, CMake 3.21 or later, GCC with gfortran, an MPI with its compiler wrappers, BLAS and
LAPACK, and Python 3.10 to 3.13 with its headers. The pinned pydantic does not install on 3.14. Use one
MPI for everything.

You also need this branch of pyKMC, as a Git checkout or as an archive, and the SHA of its commit. Everything goes
into one folder, `CU_ROOT`, here `$HOME/cu-fp`. If you choose another one, change it in each block that sets it. Put
pyKMC there first, so that its `pyproject.toml` is at `$HOME/cu-fp/pyKMC/pyproject.toml`. For a tar archive, with the
name of your file in place of `pyKMC.tar`:

```bash
export CU_ROOT="$HOME/cu-fp"
mkdir -p "$CU_ROOT/pyKMC"
tar -xf pyKMC.tar -C "$CU_ROOT/pyKMC"   # add --strip-components=1 if all files are in one top folder
```

An archive holds no Git metadata. Note the SHA supplied with it, and leave out the `rev-parse` line below, which could
print the commit of another repository around it. Then run these commands in one shell. Change only the first two
lines.

```bash
export CU_ROOT="$HOME/cu-fp"
PYTHON=python3                         # one from 3.10 to 3.13
export CC=mpicc
mkdir -p "$CU_ROOT" && cd "$CU_ROOT"
"$PYTHON" -m venv env
source "$CU_ROOT/env/bin/activate"

# pyKMC, this branch. Keep the SHA of its commit with your results
git -C pyKMC rev-parse HEAD            # only in a Git checkout, not in an archive
pip install --no-binary mpi4py mpi4py
pip install -e "$CU_ROOT/pyKMC"

# LAMMPS
git clone -b stable_22Jul2025_update3 --depth 1 https://github.com/lammps/lammps.git
cmake -S lammps/cmake -B lammps/build -DBUILD_SHARED_LIBS=on -DLAMMPS_EXCEPTIONS=on \
  -DPKG_MANYBODY=on -DPKG_EXTRA-COMPUTE=on -DPKG_PLUGIN=on -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=mpicxx -DCMAKE_C_COMPILER=mpicc -DCMAKE_Fortran_COMPILER=mpif90 \
  -DPython_EXECUTABLE="$CU_ROOT/env/bin/python"
cmake --build lammps/build -j 8
cmake --build lammps/build --target install-python

# pARTn, a fork with the fire/artn minimizer. It takes the place of v1.1.0
git clone -b fixes-for-devel https://gitlab.com/Kerrator/artn-plugin.git
git -C artn-plugin checkout 2ec928087073330cf2891244dd2b80409e956b78
cmake -S artn-plugin -B artn-plugin/build -DWITH_LAMMPS=ON \
  -DLAMMPS_PATH="$CU_ROOT/lammps/build" -DARTN_INSTALL_PYTHON=ON \
  -DCMAKE_CXX_FLAGS_INIT="-std=c++17"
cmake --build artn-plugin/build -j 8
cmake --install artn-plugin/build

# IRA
git clone https://github.com/mammasmias/IterativeRotationsAssignments.git
git -C IterativeRotationsAssignments checkout 3cb0c299e2e664f8131948b90f9926869d42459c
pip install ./IterativeRotationsAssignments
```

In every new shell or job, load the same MPI and run:

```bash
export CU_ROOT="$HOME/cu-fp" OMP_NUM_THREADS=1
source "$CU_ROOT/env/bin/activate"
unset ARTN_LIB PYTHONPATH              # an older pARTn or IRA could hide this one
cd "$CU_ROOT/pyKMC"
```

Once per machine, check both drivers:

```bash
python examples/Cu_FP/check_stack.py
```

It checks that the imported pyKMC has every Python file of this checkout's `pykmc/`, unchanged. Extra files in the
imported pyKMC are ignored. It also looks for the native features that `fire/artn` and
`next_displ` need, and prints the digests of the loaded libraries and of their Python wrappers. It must end with `All checks passed.` It runs
no force call. The next step does.

## 2. One-step check of each driver

```bash
for driver in fire/artn next_displ; do
  name="cu-demo-${driver%/*}"
  python scripts/prepare_cu_pair.py "$name" --demo far --temperature 500 --k0 1.0 --seed 1 --run-id 0 --steps 1 --driver "$driver"
  (cd "$name" && mpirun -n 5 python -m pykmc -in input.in)
  python scripts/collect_cu_pairs.py --out "$name-check" "$name"
done
```

`--k0 1.0` and the built-in start are for this check only. In each `all_runs.csv` expect
`status = step_limit`, `steps = 1` and no flagged, warned or rejected draw. In `cu_pair_steps.jsonl`
expect `distinct_directions = 8`, four rotations with none missing, translations near 0.098 eV,
rotations near 0.232 eV and a total rate near 0.85 ps⁻¹. The hold itself depends on the ranks.

## 3. Runs

```bash
K0=...                                 # your prefactor for this temperature, in 1/ps
python scripts/prepare_cu_pair.py runs/500K-001 --initial start.xyz \
  --temperature 500 --k0 "$K0" --seed 101 --run-id 1
(cd runs/500K-001 && mpirun -n 5 python -m pykmc -in input.in)
```

- `start.xyz` is an extended XYZ file of 4n³ Cu atoms in a cubic periodic cell, one of them displaced
  from a vacancy to an interstitial. The axes lie along x, y and z, and an ideal lattice site must be
  at the origin. `--sia-data cell.lmp --vacancy-seed 17` deletes one atom of a relaxed LAMMPS cell with
  one interstitial instead.
- `--k0` is the constant prefactor in ps⁻¹ for this temperature. There is no default.
- Give every run a new directory, its own MPI group, seed and run number. Runs cannot restart.
- `--sessions` is the number of workers, one less than the ranks. Keep it fixed within a set.
- **Prepare every input again with this script.** Do not reuse old inputs, catalogues or
  `refine_thr` values. In a pair run, `refine_thr` is a share of the summed rate: at most 0.01 % of the
  rate of the list before the first draw of a step may be left unrefined (`F`) or, for added copies, not placed. It
  cannot count exits that were never found or whose placement failed.

**A run stops as `unresolved` if its list of exits is in doubt, or if the drawn exit fails.** No time
passes in that step. See `held_step` in `cu_pair.json`. Keep the whole folder, and report it with the
others. That is the switch `cu_hold`. It works only together with `cu_check_paths`, and a prepared input has both on.
Keep `cu_check_paths` on for every run that you will collect: the collector lists a run made without it, but gives no
estimate from it.
With `--no-hold`, for tests only, the run goes on: a list in doubt is drawn from and the draw is flagged. A drawn exit
that fails is rejected, and the draw is repeated without it, as long as a candidate remains. The remaining list is not
checked again.

### The lone-interstitial barrier

The volume formula needs the barrier of one translation of a lone interstitial, found with the same
settings as the pairs. The preparation script prepares pairs only, so write this input by hand. One
run serves every temperature, because the prefactor is constant and the barrier does not depend on it.

1. **Cell.** Use one relaxed <100> split interstitial in the same cubic cell as the pairs: 4n³ + 1
   atoms, the same n, lattice constant and potential file.
2. **Input.** Start from the `input.in` of a prepared pair run, not from the input of
   `examples/Cu_fcc_2049at_sia`. That example uses other tolerances, cutoffs, searches and a default
   pARTn section. It is useful only to see a cell with a lone interstitial.
3. **Keep** these settings as they are in the pair input:

   | Section | Keys |
   |---|---|
   | `[Control]` | `refine_thr`, `refine_all`, `n_sessions`, `engine_use_rank_0` |
   | `[Lammps]` | all |
   | `[AtomicEnvironment]` | `rnei`, `rcut` |
   | `[EventSearch]` | all, with the same `nsearch` |
   | `[pARTn]` | all: driver, skin, force limits, Lanczos sizes, `r_max_attempts` |
   | `[RateConstant]` | `k0` and `T` of one of your temperatures |
   | `[PSR]`, `[IRA]` | `matching_score_thr`, `added_copies`, `kmax_factor` |

4. **Delete** the controls that hold for a pair only: `cu_pair_run_id`, `cu_check_paths`,
   `cu_check_rotations`, `cu_unique_fast`, `cu_unique_all` and `cu_hold`. The input is refused if one of
   the checks stays without `cu_pair_run_id`. Set `initial_config` to the new cell, `n_steps = 1` and
   any nonzero seed.
5. **Choose one translation.** `pykmc.events` lists the exits of the step. The translations are the eight
   refined rows (`T`) at the two interstitial atoms with the lowest barrier, near 0.098 eV with this
   potential. Each moves the interstitial by one site and turns its axis. They are equal by symmetry, so
   their values of `dE forward` should agree within 1 meV. If not, or if there are not eight, do not use the
   run. Take the mean of the eight. Do not take the four on-site rotations near 0.23 eV, the summed rate of
   the eight paths, or a barrier from a pair run, where the vacancy changes it.
6. Give that one number to the collector as `--bulk-barrier-eV`. It multiplies the prefactor of the
   pair runs by the Boltzmann factor of this barrier, for one path and not for eight.

### Options

| Option | Default | Use |
|---|---|---|
| `--driver` | `fire/artn` | `fire` is the plain control. `next_displ` is experimental, needs atoms of one mass and has lost saddles near 5.4 eV in Fe. Use one driver for a whole set |
| `--skin` | 0.5 | Neighbour skin in Å. `default` keeps LAMMPS's own 2.0 Å. Use one value for a whole set |
| `--refine-attempts` | 5 | Tries per refinement. Fewer has not been checked with `fire/artn` |
| `--refine-all` | off | Reference run that tries to refine every placement, added copies included. Compare the candidates of its first step with those of a normal run from the same start |
| `--unique-all` | on | Removes verified copies of one path at every separation, if every pair of their group agrees. With `--no-unique-all` a list is flagged if two or more verified rows of such a group are left after the other rules. One of these tries to reduce the exits below 0.16 eV of a distant pair to eight translations, and the [final direction check](../../docs/cu_frenkel_pairs.md#checks-of-each-step) flags a direction that is then missing. A flag stops the run unless `--no-hold` is set |
| `--no-hold` | off | For tests: draw from a list in doubt, and flag it |

## 4. Collect and report

```bash
python scripts/collect_cu_pairs.py --out results-500K runs/500K-*/
```

Add `--bulk-barrier-eV` for the volume. **Inspect every flag and warning.** Never drop a flagged,
unresolved or capped run: long runs stop most often, so dropping them biases the mean. The estimate of
a temperature is withheld if a run did not recombine, is flagged, has a rejected placement, was made with
`cu_check_paths` off, or does not name all of its code and libraries.

**An unfinished folder, or one that fails a check, stops the collection.** No table is written, and the error
normally names the folder. A killed job usually leaves `status = running` in `cu_pair.json`, which has this
effect. So have a missing required file, a changed input, and accepted steps that do not agree with their record. Not all damage is found: the list of a held step, for example, is
[not checked](../../docs/cu_frenkel_pairs.md#collecting-runs). Leave out only unfinished folders and folders that
fail the collection. Keep them, and list each separately with its path, run number and seed. The collector does
not know of them, so an estimate made without them is not complete. A finished run that stopped as `unresolved`
belongs in the command.

Send back the SHA of the pyKMC commit (the supplied one if you have an archive), `all_runs.csv`, `summary.csv`, the seeds, the list of every planned
start, and the whole folder of each run, also of those that stopped or were killed. The `cu_pair*` files
alone are not enough to collect a run again. Add the whole folder of the lone-interstitial run and the
barrier taken from it.

## Known limits

- An atom that crosses the 9 Å shell can hide the way back of a hop. It is then refined
  [from the saddle of that hop](../../docs/cu_frenkel_pairs.md#second-tries-for-a-list-in-doubt), which does not
  recover other exits that the same change hides. If that fails and the missing exit would carry
  more than `1 - refine_thr` of the rate, its own included, the list is flagged, and with `cu_hold` on the run stops as
  `unresolved`. A smaller one gives the warning `lost_return` only, and is tried again only if something else
  flags the list.
- An on-site rotation can count more than once, because its saddle is nearly flat. `audit.close_saddles` gives at
  most one earlier close match for each refined row that was verified before the draw. These are the rows that are not
  among the slowest, and slow ones that failed earlier in the same step, while they were not, and hold now. `audit.merged` records
  the refined rows that are out in the end for the row that is kept. That can be a row that the engine had dropped, or
  one that it had listed and that a dropped one replaced. Neither is a complete count of repeated turns. In one
  saved list at 500 K, eight extra rows carried 4 % of the rate. They leave the rate of each hop and
  capture as it is, but they shorten the waits and make turns more likely.
- A distant interstitial and one with the vacancy just outside its 9 Å shell share a label. Capture
  events are therefore tried, and fail, at distant sites. A capture could also be missed because the
  label was searched before.
- At 700 K the 0.098 eV barrier is only 1.6 kT. The method assumes the pair settles between jumps, so
  compare with molecular dynamics before trusting 600 to 700 K.
- A rotation recovered by one step back (`retry = one step back` in `audit.settled`) can depend on the push of the
  reconstruction, 15 % of the way from the saddle toward each minimum. In the one state measured, the path
  came back to its start with 15 %, but missed it with 14 % and with 5 %.
- One run of a close pair, with `next_displ` and an earlier commit of this branch, was reported to recombine
  after four draws. It is no result of this version. The records reviewed on 24 December 2026 contain no run of
  a close pair from its own start to recombination with this version.
- These settings were tested on single states and short runs only.
