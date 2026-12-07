"""Check per-file Ruff counts and source sizes against the committed baseline.

Size measures count Python (.py) files recursively:
  pykmc_code_lines       Nonblank physical lines outside docstrings and
                         comment-only lines.
  pykmc_docstring_lines  Physical lines spanned by AST module, class and
                         function docstrings, including delimiters and blanks.
  tests_lines            All physical lines in tests/, including blanks.
  scripts_lines          All physical lines in scripts/, including blanks.
  test_functions         Sync and async definitions in tests/ named test_*.
  config_keys            Public annotated fields declared on top-level
                         BaseModel subclasses in pykmc/config.py, including
                         the root Config's section keys.
"""

from __future__ import annotations

import argparse
import ast
import io
import json
import shutil
import subprocess
import sys
import tokenize
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASELINE = Path(__file__).resolve().with_name("lint_baseline.json")
SELF = "python scripts/lint_ratchet.py"

# {file path relative to the repository root: {rule code: number of findings}}
Counts = dict[str, dict[str, int]]


def ruff_command() -> list[str]:
    """Return the command that runs ruff: the executable, else the module."""
    executable = shutil.which("ruff")
    return [executable] if executable else [sys.executable, "-m", "ruff"]


def ruff_version() -> str:
    """Return the version of the ruff that will be run, such as ``0.15.4``."""
    result = subprocess.run(
        [*ruff_command(), "--version"], capture_output=True, text=True, check=True
    )
    return result.stdout.split()[-1]


def current_counts() -> Counts:
    """Run ``ruff check`` on the repository and count findings by file and rule."""
    result = subprocess.run(
        [*ruff_command(), "check", "--output-format", "json", "--exit-zero", "."],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    tally: Counter[tuple[str, str]] = Counter()
    for finding in json.loads(result.stdout):
        path = Path(finding["filename"]).resolve().relative_to(ROOT).as_posix()
        tally[(path, finding["code"] or "syntax-error")] += 1
    counts: Counts = {}
    for (path, code), number in sorted(tally.items()):
        counts.setdefault(path, {})[code] = number
    return counts


def python_sources(area: str) -> Iterator[tuple[Path, str]]:
    """Read Python sources under the given directory."""
    for path in (ROOT / area).rglob("*.py"):
        with tokenize.open(path) as file:
            yield path, file.read()


def package_lines() -> tuple[int, int]:
    """Count package code and docstring lines."""
    code = docstrings = 0
    scopes = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
    for path, source in python_sources("pykmc"):
        doc_rows: set[int] = set()
        for node in ast.walk(ast.parse(source, filename=str(path))):
            if (
                isinstance(node, scopes)
                and ast.get_docstring(node, clean=False) is not None
            ):
                literal = node.body[0].value
                doc_rows.update(range(literal.lineno, literal.end_lineno + 1))
        comments = {
            token.start[0]
            for token in tokenize.generate_tokens(io.StringIO(source).readline)
            if token.type == tokenize.COMMENT
            and not token.line[: token.start[1]].strip()
        }
        excluded = doc_rows | comments
        code += sum(
            bool(line.strip()) and row not in excluded
            for row, line in enumerate(io.StringIO(source), 1)
        )
        docstrings += len(doc_rows)
    return code, docstrings


def config_keys() -> int:
    """Count declared public config fields without importing the models."""
    path = ROOT / "pykmc/config.py"
    with tokenize.open(path) as file:
        tree = ast.parse(file.read(), filename=str(path))
    return sum(
        isinstance(field, ast.AnnAssign)
        and isinstance(field.target, ast.Name)
        and not field.target.id.startswith("_")
        for model in tree.body
        if isinstance(model, ast.ClassDef)
        and any(
            isinstance(base, ast.Name) and base.id == "BaseModel"
            for base in model.bases
        )
        for field in model.body
    )


def current_sizes() -> dict[str, int]:
    """Measure the six size budgets from source."""
    code, docstrings = package_lines()
    tests_lines = test_functions = 0
    for path, source in python_sources("tests"):
        tests_lines += len(io.StringIO(source).readlines())
        test_functions += sum(
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name.startswith("test_")
            for node in ast.walk(ast.parse(source, filename=str(path)))
        )
    return {
        "pykmc_code_lines": code,
        "pykmc_docstring_lines": docstrings,
        "tests_lines": tests_lines,
        "scripts_lines": sum(
            len(io.StringIO(source).readlines())
            for _, source in python_sources("scripts")
        ),
        "test_functions": test_functions,
        "config_keys": config_keys(),
    }


def regressions(baseline: Counts, current: Counts) -> list[str]:
    """List every file and rule whose count is above the baseline."""
    lines = []
    for path, rules in current.items():
        for code, number in rules.items():
            allowed = baseline.get(path, {}).get(code, 0)
            if number > allowed:
                lines.append(f"{path}: {code} {allowed} -> {number}")
    return lines


def total(counts: Counts) -> int:
    """Return the number of findings in ``counts``."""
    return sum(number for rules in counts.values() for number in rules.values())


def main() -> int:
    """Compare the current findings with the baseline, or rewrite it."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--update",
        action="store_true",
        help="rewrite the baseline from current findings and sizes",
    )
    args = parser.parse_args()

    version = ruff_version()
    current = current_counts()
    try:
        sizes = current_sizes()
    except (SyntaxError, tokenize.TokenError) as error:
        print(f"Cannot measure source sizes: {error}", file=sys.stderr)
        return 1

    if args.update:
        data = {"ruff_version": version, "sizes": sizes, "counts": current}
        BASELINE.write_text(json.dumps(data, indent=2) + "\n")
        print(
            f"Baseline updated: {total(current)} findings in {len(current)} files "
            f"(ruff {version})."
        )
        return 0

    data = json.loads(BASELINE.read_text())
    if "sizes" not in data:
        print(f"The baseline needs size measures. Run `{SELF} --update`.")
        return 1
    baseline: Counts = data["counts"]
    allowed_sizes: dict[str, int] = data["sizes"]
    if version != data["ruff_version"]:
        print(
            f"Note: the baseline was written with ruff {data['ruff_version']} and "
            f"this is ruff {version}. Counts can differ between versions."
        )

    worse = regressions(baseline, current)
    oversized = [
        f"  {name} {allowed_sizes[name]} -> {number}"
        for name, number in sizes.items()
        if number > allowed_sizes[name]
    ]
    if worse:
        print("New ruff findings (file: rule baseline -> now):")
        for line in worse:
            print(f"  {line}")
        print(
            "\nFix them; `ruff check <file> --select <rule>` lists them.\n"
            f"If a file was only moved or renamed, run `{SELF} --update` and "
            "commit the baseline."
        )
    if oversized:
        print("Size budget exceeded (measure baseline -> now):")
        print("\n".join(oversized))
        print(f"To record intentional growth, run `{SELF} --update` and commit it.")
    if worse or oversized:
        return 1

    print(f"Lint ratchet OK: {total(current)} findings, baseline {total(baseline)}.")
    print(f"Size budget OK: {len(sizes)} measures.")
    if current != baseline or sizes != allowed_sizes:
        print(f"The baseline can be lowered: run `{SELF} --update` and commit it.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
