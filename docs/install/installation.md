# Installation

pyKMC is a Python package. A working simulation also needs three other codes,
all currently required (no alternative implementations exist yet):

- **[LAMMPS](https://github.com/lammps/lammps)**: the energy/force engine
- **[pARTn](https://gitlab.com/mammasmias/artn-plugin/-/tree/v1.1.0)** `v1.1.0`: saddle-point searches (event discovery)
- **[IRA](https://github.com/mammasmias/IterativeRotationsAssignments)**: shape matching (event reconstruction)

The steps below assume you are comfortable building LAMMPS and managing Python
environments, with MPI compilers (C, C++, Fortran) and CMake available. The
exact system packages for each OS are listed in the [Linux](pykmc_linux_Compile_Instructions.md)
and [macOS](pykmc_mac_Compile_Instructions.md) guides. If you would rather not build
anything by hand, one-shot scripts install the complete stack, see
[Automated install and platform guides](#automated-install-and-platform-guides)
at the end.

## Manual install

--8<-- "README.md:manual-install"

## Notes

### Optional compiled backends

`pip install -e .` installs pyKMC as pure Python. The optional Rust EAM force library for Python ARTn
(`[EventSearch] py_artn_force_backend = rust`) is built only with
`PYKMC_BUILD_RUST_EAM=1 pip install -e .` and Rust's `cargo` on PATH; see
"Python ARTn forces from Rust" in the user guide. The optional ChemGP force predictor
is built the same way with `PYKMC_BUILD_CHEMGP=1`; see "Predicted forces in Python ARTn".

### mpi4py

`mpi4py` must be linked against the same MPI you will run with. If
`from mpi4py import MPI` fails or the run crashes at startup, rebuild it from
source against your MPI compiler wrapper:

```bash
CC=mpicc pip install --no-binary mpi4py mpi4py --force-reinstall
```

On clusters that provide an `mpi4py` module, load the module instead of
pip-installing it.

### Using an existing LAMMPS

You can use a LAMMPS you already have (a recent release, tested with
`stable_22Jul2025_update3`) provided it was built:

- as a **shared library** (`BUILD_SHARED_LIBS=on`),
- with **`PKG_PLUGIN`** (loads pARTn) and **`PKG_EXTRA-COMPUTE`** (CNA),
- with the pair-style packages your potentials need (e.g. `MANYBODY` for EAM),
- optionally **`PKG_PHONON`** — only needed for HTST rate prefactors
  (`dynamical_matrix`); an HTST run stops at startup without it. The install
  scripts and the manual install above leave it out: add `-DPKG_PHONON=on` to
  their LAMMPS `cmake` command for HTST.

If so, the only step needed is installing its Python bindings into the active
venv:

```bash
cd /path/to/lammps/build      # the cmake build directory
make install-python
```

Verify the module and its packages:

```bash
python -c "import lammps; lmp = lammps.lammps(); print(lmp.installed_packages)"
```

More details in the [LAMMPS cmake guide](https://docs.lammps.org/Build_cmake.html).

### pARTn

pyKMC targets the pARTn release `v1.1.0`. Later pARTn versions may introduce
breaking changes. With `pypARTn` installed into the venv as above, input files
need no library-path configuration (the `[pARTn]` section can stay empty) and
no `PYTHONPATH` exports.

More details in the [pARTn documentation](https://mammasmias.gitlab.io/artn-plugin/user_guide/Installation.html).

### IRA

IRA has no usable release tag, so pyKMC is validated against a fixed revision
(`3cb0c29`). Later revisions may work but are not tested.

More details in the [IRA documentation](https://mammasmias.github.io/IterativeRotationsAssignments/#compilation).

## Verify

```bash
python -c "
from lammps import lammps
import ase, pykmc, ira_mod, pypARTn
print('All imports OK')
"
```

If an import fails, see the [Notes](#notes) above and the platform guides ([Linux](pykmc_linux_Compile_Instructions.md), [macOS](pykmc_mac_Compile_Instructions.md)).

## Running

pyKMC runs under MPI. Use at least `n_sessions + 1` ranks: rank 0 runs the
main KMC loop and the remaining ranks are split among the `n_sessions` LAMMPS
instances (`[Control]` section of the input file).

```bash
mpirun -n 8 python -m pykmc -in input.in
```

On a cluster, submit through your scheduler as usual. For example, with Slurm,
activate the venv in the job script and launch with `srun`:

```bash
source /path/to/pykmc_env/bin/activate
srun --ntasks=$SLURM_NTASKS python -m pykmc -in input.in
```

Build LAMMPS and pARTn with the same toolchain and MPI you run with, and
prefer your site's `mpi4py` module if one is provided.

## Automated install and platform guides

- **One-shot installers** build the whole stack (pyKMC + LAMMPS + pARTn + IRA)
  into a `pykmc_install/` folder under the current directory (a folder named
  `pykmc` would shadow the package on import):
  [`install_pykmc_linux.sh`](https://github.com/hugomoison/pyKMC/blob/main/scripts/installation/install_pykmc_linux.sh),
  [`install_pykmc_mac.sh`](https://github.com/hugomoison/pyKMC/blob/main/scripts/installation/install_pykmc_mac.sh)
- **Platform guides** (system prerequisites, running the installer, running pyKMC):
  [Linux](pykmc_linux_Compile_Instructions.md),
  [macOS](pykmc_mac_Compile_Instructions.md)
- **DRAC/Alliance cluster specifics** (module loads, filesystem rules, sbatch
  templates):
  [cluster notes](pykmc_linux_Compile_Instructions.md#drac-alliance-hpc-clusters)
