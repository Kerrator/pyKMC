"""Build the LAMMPS-free refinement replay fixture from issue R03's recordings.

The fixture is one attempt, the retry ffail-r00 attempt 2, cut to pARTn's
numbered steps (``partn_step >= 0``): positions, energies and scalars
unchanged; forces on the buffer atoms set to zero (the core masks them);
velocities kept only after FIRE steps; the eigenvector versions those steps
use; the draws, the carried eigenvector and ``nperp`` at the start; pARTn's
start and saddle. The meta adds pARTn's ``set``
calls from the run's ``result.json``. Run from any directory:

    python -I make_refine_replay_set.py BENCH DST

where BENCH is R03's ``2026-11-25-partn-refine-recordings`` folder.
"""

import json
import re
import sys
from pathlib import Path

import numpy as np

ATTEMPTS = ("ffail-r00_a2",)
FIRE = (3, 6)  # pARTn's disp_code for PERP and RELX
KEEP = (
    "attempt",
    "n_attempts",
    "nperp_start",
    "nperp_limitation_start",
    "movable",
    "av_idx",
    "cell",
    "pbc",
    "draw_initial_push",
    "draw_first_lanczos_vector",
    "carried_eigenvec",
    "draw_new_chance_push",
    "partn_tau_init",
    "partn_tau_sad",
)

bench, dst = Path(sys.argv[1]), Path(sys.argv[2])
for name in ATTEMPTS:
    with np.load(bench / "recordings" / f"{name}.npz", allow_pickle=False) as z:
        meta = json.loads(str(z["meta_json"]))
        tag = meta["tag"]
        meta["sets"] = json.loads((bench / "runs" / tag / "result.json").read_text())[
            "sets"
        ]
        steps = np.flatnonzero(z["partn_step"] >= 0)
        codes = z["scalars_out"][:, meta["scalars"].index("partn_disp_code")]
        # The velocity is read after a FIRE step: the step whose block, set on
        # the numbered step before, is PERP or RELX.
        after_fire = np.zeros(len(steps), dtype=bool)
        after_fire[1:] = np.isin(codes[steps[:-1]], FIRE)
        f = z["f"][steps].copy()
        f[:, ~z["movable"]] = 0.0
        v_in = z["v_in"][steps].copy()
        v_in[~after_fire] = 0.0
        used, index = np.unique(z["eigenvec_index"][steps], return_inverse=True)
        if used[0] < 0:  # steps before the first eigenvector keep index -1
            index = index - 1
            used = used[1:]
        keep = {key: z[key] for key in KEEP if key in z.files}
        keep.update(
            x=z["x"][steps],
            f=f,
            v_in=v_in,
            scalars_in=z["scalars_in"][steps],
            scalars_out=z["scalars_out"][steps],
            partn_step=z["partn_step"][steps],
            repeat=z["repeat"][steps],
            kind=z["kind"][steps],
            eigenvec=z["eigenvec"][used],
            eigenvec_index=index.astype(np.int32),
        )
        meta["trimmed"] = (
            f"pARTn's {len(steps)} numbered steps of {len(z['partn_step'])} evaluations "
            f"({int(z['repeat'].sum())} repeats dropped); buffer forces zero; velocities "
            "after FIRE steps only; eigenvectors those steps use"
        )
        text = re.sub(
            r'/(?:Users|home)/[^"\s]+', lambda m: Path(m[0]).name, json.dumps(meta)
        )
        keep["meta_json"] = np.array(text)
    out = dst / f"{name}.npz"
    np.savez_compressed(out, **keep)
    print(f"{out.name}: {len(steps)} steps, {out.stat().st_size} bytes")
