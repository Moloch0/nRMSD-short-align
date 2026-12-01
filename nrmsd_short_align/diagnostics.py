"""Report the Python and native artifacts used by the current environment."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path


_MODULES = (
    "nrmsd_short_align",
    "nrmsd_short_align._native.rmsd",
    "nrmsd_short_align._native.alignment.approximate",
    "nrmsd_short_align._native.alignment.exact",
)


def _module_path(module_name: str) -> str:
    try:
        module = importlib.import_module(module_name)
    except Exception as exc:  # The diagnostic should report, not hide, failures.
        return f"unavailable ({type(exc).__name__}: {exc})"

    module_file = getattr(module, "__file__", None)
    if module_file is None:
        return "loaded without __file__"
    return str(Path(module_file).resolve())


def main() -> None:
    print(f"Python executable: {Path(sys.executable).resolve()}")
    for module_name in _MODULES:
        print(f"{module_name}: {_module_path(module_name)}")

if __name__ == "__main__":
    main()
