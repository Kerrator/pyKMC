import importlib
import pkgutil
from collections.abc import Iterable


def autodiscover(
    package_name: str, package_path: Iterable[str]
) -> dict[str, ImportError]:
    """Import every public submodule so components register themselves.

    A private submodule (leading underscore) holds implementation that its
    component imports when used, so it is not imported here. Modules that
    fail to import are skipped silently. The returned mapping
    lets callers surface a precise error only when the unavailable component
    is explicitly requested.

    Returns
    -------
    dict[str, ImportError]
        Module names that could not be imported, keyed by module name.
    """
    failed: dict[str, ImportError] = {}
    for _, module_name, _ in pkgutil.iter_modules(package_path):
        if module_name.startswith("_"):
            continue
        try:
            importlib.import_module(f"{package_name}.{module_name}")
        except ImportError as e:
            failed[module_name] = e
    return failed
