# Cu Frenkel pair recombination

This guide runs one vacancy and one interstitial in a full periodic Cu cell until they recombine.
It covers installation, a check, the production command and what to report. The checks, warnings and
file formats are described in [Cu Frenkel Pairs](../../docs/cu_frenkel_pairs.md).

## 1. Install

Install pyKMC from this checkout, LAMMPS (`stable_22Jul2025_update3`) and IRA (`3cb0c299`) as in the
[main README](../../README.md#requirements). Use one MPI for all of them. Build pARTn from this
revision instead of `v1.1.0`, because the default driver needs its `fire/artn` minimizer:

```bash
git clone -b fixes-for-devel https://gitlab.com/Kerrator/artn-plugin.git cu-partn
cd cu-partn
git checkout 2ec928087073330cf2891244dd2b80409e956b78
./configure --with-lammps "LAMMPS_PATH=/path/to/lammps/build"
make lmplib "CXX=mpicxx -std=c++17"
export ARTN_LIB="$PWD/lib/libartn-lmp.so"
export PYTHONPATH="$PWD/interface:$PYTHONPATH"
```

Set the last two variables in every shell or job. From the pyKMC checkout, run once per machine:

```bash
python examples/Cu_FP/check_stack.py
```

It compares the imported pyKMC with this checkout and looks for every native feature. It must end
with `All checks passed.`

## 2. One-step check

```bash
export OMP_NUM_THREADS=1
python scripts/prepare_cu_pair.py cu-demo --demo far --temperature 500 --k0 1.0 --seed 1 --run-id 0 --steps 1
(cd cu-demo && mpirun -n 5 python -m pykmc -in input.in)
python scripts/collect_cu_pairs.py --out cu-demo-check cu-demo
```

`--k0 1.0` and the built-in start are for this check only. In `cu-demo-check/all_runs.csv` expect
`status = step_limit`, `steps = 1` and no flagged, warned or rejected draw. In `cu_pair_steps.jsonl`
expect `distinct_directions = 8`, four rotations with none missing, translations near 0.098 eV,
rotations near 0.232 eV and a total rate near 0.85 ps⁻¹. The hold itself depends on the ranks.

## 3. Production

```bash
python scripts/prepare_cu_pair.py runs/500K-001 --initial start.xyz \
  --temperature 500 --k0 "$K0" --seed 101 --run-id 1
(cd runs/500K-001 && mpirun -n 5 python -m pykmc -in input.in)
```

- `--k0` is the constant prefactor in ps⁻¹ for this temperature. There is no default.
- Give every run a new directory, its own MPI group, seed and run number. Runs cannot restart.
- More workers (`--sessions`) are the simplest speed-up. Keep the number fixed within a set.
- `--sia-data cell.lmp --vacancy-seed 17` deletes one atom of a relaxed interstitial cell instead.
- **Prepare every input again with this script.** Do not reuse old inputs, catalogues or
  `refine_thr` values. `refine_thr` is now a share of the summed rate: at most 0.01 % of the
  final list may be left at stored barriers. It cannot count exits that were never found.

**Before each temperature,** measure the hop barrier and rate of a lone interstitial with the same
settings. The volume formula needs them.

| Option | Default | Use |
|---|---|---|
| `--driver` | `fire/artn` | `fire` is the plain control. `next_displ` is experimental, needs atoms of one mass and has lost saddles near 5.4 eV in Fe. Use one driver for a whole set |
| `--refine-all` | off | Reference run that places every copy. Compare its candidates with a normal run from the same start |
| `--unique-all` | off | Also drops valid copies of one path near the vacancy. Not yet checked on saved states |
| `--skin` | 0.5 | Neighbour skin in Å. `default` keeps LAMMPS's own 2.0 Å. Use one value for a whole set |
| `--refine-attempts` | 5 | 1 is faster. Not yet checked with `fire/artn` |

## 4. Collect and report

```bash
python scripts/collect_cu_pairs.py --out results-500K runs/500K-*/
```

Add `--bulk-barrier-eV` for the volume. **Stop and inspect a run on any flag or warning.** Never drop
a flagged or capped run: long runs are flagged most often, so dropping them biases the mean. The
estimate of a temperature is withheld while a run is flagged or unfinished.

Send back `all_runs.csv`, `summary.csv`, the three `cu_pair*` files of each run, the seeds, and the
list of every planned start.

## Known limits

- Two valid copies of one path near the vacancy both count, unless `--unique-all` is set.
- An atom that crosses the 9 Å shell can hide the way back of a hop. `lost_return` reports it, and
  there is no cure yet.
- A distant interstitial and one with the vacancy just outside its 9 Å shell share a label. Capture
  events are therefore tried, and fail, at distant sites. A capture could also be missed because the
  label was searched before.
- At 700 K the 0.098 eV barrier is only 1.6 kT. The method assumes the pair settles between jumps, so
  compare with molecular dynamics before trusting 600 to 700 K.
- These settings were tested on single states and short runs. No capture time or volume from this
  version has been validated.
