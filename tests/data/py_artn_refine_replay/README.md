# pARTn v1.1.0 refinement replay fixture

One attempt of pyKMC's `partn_refine`, recorded at every force evaluation by
issue R03 of the Python ARTn plan with pARTn v1.1.0 (`9b753517`), pyKMC
`072f9b8` and LAMMPS 22Jul2025 on one rank. The default LAMMPS-free tests
(`tests/test_py_py_artn_refine_replay.py`) replay every pARTn step of it to the
saddle, with the core stopping there (`lpush_final = .false.`).

`ffail-r00_a2.npz` is attempt 2 of a refinement of central atom 1311 with
`r_delr_sad_thr = 0`, so every saddle is rejected and pARTn retries. It starts
from the eigenvector pARTn carried from attempt 1, with `nperp` -1 and
`old_lanczos_vec` zero, and reaches its saddle at step 84 (85 steps).

The cell is the Fe vacancy cell (`FeP_mm.eam.fs`, `pair_style eam/fs`). The
active volume (AV) has 994 atoms in tag order, 440 movable and 554 in the
buffer (`rmov = 10.7`, `ract = 14.2`). `zseed = 494828123`; the other `r_*`
keys are pyKMC's defaults. The file's `meta_json` keeps the run's config and
pARTn's `set` calls; the loader checks the replay's parameters against them.

The file is cut to pARTn's numbered steps (`partn_step >= 0`; the setup
evaluation, the 45 repeats and the evaluation after the stop are dropped).
Positions, energies and scalars are unchanged. Forces on buffer atoms are set
to zero, which the core masks; velocities are kept only after FIRE steps,
where the replay compares them; eigenvectors only in the versions those steps
use. Local paths in the meta are cut to file names.

R03's eighteen full recordings (154 MB: eight refinements, all accepted on
attempt 1, and five attempts each of the forced failure `ffail-r00` and the
forced retry `fretry-r00`) are kept outside git in the
`2026-11-25-partn-refine-recordings` benchmark archive. Set
`PYKMC_PY_ARTN_REFINE_RECORDINGS` to its `recordings` folder to replay all of
them. To rebuild this file (byte for byte) from that archive's folder BENCH:

```sh
python -I tests/data/py_artn_refine_replay/make_refine_replay_set.py BENCH DST
```

| File | Full recording (BENCH/recordings) | Committed fixture | Bytes |
|---|---|---|---:|
| `ffail-r00_a2.npz` | `0a976912fdda3a4f31ecea70eaf585eb311c7d40fb83ad7e6528fd71fff9ea12` | `0a1b079fa71f041efec6ebe7e8fe19d474bb4f288cb57e4e0077c8ea63e71cb7` | 3,898,830 |
