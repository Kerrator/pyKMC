# Developer Guide

## Code Formatting

pyKMC uses [Ruff](https://docs.astral.sh/ruff/) for Python formatting. Formatting is enforced by CI on every push and pull request — the check runs `ruff format --check` and fails if any file is not formatted.

### Installation

```bash
pip install ruff
# or, if using uv:
uv sync --extra dev
```

### Formatting

```bash
# Format all files
ruff format .

# Check without modifying (same as CI)
ruff format --check .
```

### Linting

```bash
ruff check .
```

The CI also runs this check. The selected rules are `E4, E7, E9, F, B, Q, ANN, D` with the numpy docstring convention. Annotations and docstrings are required in `pykmc/` only.

Configuration lives in `ruff.toml` at the repo root. Key settings: line length 88, Python 3.10 target, double quotes.

### Editor Setup

=== "VSCode"

    Install the [Ruff extension](https://marketplace.visualstudio.com/items?itemName=charliermarsh.ruff) (`charliermarsh.ruff`).

    The repo includes `.vscode/settings.json` which sets Ruff as the default Python formatter and enables format-on-save automatically.

=== "PyCharm / JetBrains"

    Install the [Ruff plugin](https://plugins.jetbrains.com/plugin/20574-ruff) from the JetBrains Marketplace.

    Then enable format-on-save: **Settings → Tools → Ruff → Format on save**.

    The plugin automatically picks up `ruff.toml` from the project root.

=== "Neovim / other editors"

    Any editor with an LSP client can use `ruff server`. See the [Ruff editor integrations docs](https://docs.astral.sh/ruff/editors/) for setup instructions.

## Linting

CI runs `ruff check` with Ruff 0.17.5 (pinned in `.github/workflows/format.yml` and the
`dev` extra), and it must report nothing. `ANN` and `D` apply to `pykmc/` only: `tests/`
and `scripts/` are exempt in `ruff.toml`.

`scripts/lint_ratchet.py` is a local check on top of that gate. It runs the same
`ruff check` and holds the source size budget in `scripts/lint_baseline.json` (package
code and docstring lines, test and script lines, test functions, config keys):

```bash
python scripts/lint_ratchet.py           # fails on a new finding or a size over budget
python scripts/lint_ratchet.py --update  # after an intended change; commit the baseline
```

Run it with the pinned Ruff, since counts can change between Ruff releases.
