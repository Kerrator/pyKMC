# Recorded pARTn search used by the event-table tests

`avoff_swapped_boundary_bystander.npz` is one event search recorded through `LammpsEngine.partn_search` on pyKMC
`develop` 1f633fc with pARTn v1.1.0 (commit 9b753517). The fixture `recorded_saddle_row` in
`tests/test_event_table.py` reads its initial minimum and saddle to build a reference event. Nothing here needs
LAMMPS or pARTn.

- Cell: bcc Fe, 8x8x8 conventional cells, a = 2.855312 Å, box 22.842496 Å, 1023 atoms, one vacancy, lattice
  shifted by -0.25 Å in x. Active volume off.
- Potential: `FeP_mm.eam.fs` from LAMMPS `potentials/` (A04), `pair_style eam/fs`.
- The search was accepted with pARTn's second minimum the closer one (minima and barriers swapped). The hopping
  atom's displacement from pARTn's first minimum to the saddle crosses the x face; its minimum-image mover is atom
  922.

The archive opens with `np.load(..., allow_pickle=False)`. The fixture reads `res_min1` and `res_saddle` (the
oriented minimum and saddle, full system, (N, 3)) and `box_lo`, `box_hi`. `meta` is a JSON string of the recorded
inputs, raw pARTn values and pyKMC result. Machine-specific fields of `meta` are removed.

The other eleven searches of this recording and its replay test were moved out of the test suite as evidence.
