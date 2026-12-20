"""Load a production kernel file by path without importing its package.

Kernel files are loaded from their checkout, unmodified; only heavy unrelated
package imports (torch, maxtext.common) are stubbed so the module body runs.
"""
from __future__ import annotations

import importlib.util
import sys
import types


def stub_module(name: str, **attrs) -> None:
    parts = name.split(".")
    parent: types.ModuleType | None = None
    for i in range(1, len(parts) + 1):
        sub = ".".join(parts[:i])
        part = parts[i - 1]
        mod = sys.modules.get(sub)
        if mod is None:
            mod = types.ModuleType(sub)
            sys.modules[sub] = mod
        if i < len(parts) and not hasattr(mod, "__path__"):
            mod.__path__ = []
        if parent is not None:
            setattr(parent, part, mod)
        parent = mod
    for k, v in attrs.items():
        setattr(sys.modules[name], k, v)


def load_file(name: str, path: str) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot create module spec for {name!r} from {path!r}")
    mod = importlib.util.module_from_spec(spec)
    prev = sys.modules.get(name)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        if prev is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = prev
        raise
    return mod
