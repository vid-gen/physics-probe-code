"""(Original non-English docstring omitted in the public release.)"""

from __future__ import annotations

import importlib
import pkgutil
from typing import Any, Dict, List, Optional, Tuple

from mass_probe.v2_fair.common import ModelSpec

_CACHE: Optional[Tuple[Dict[str, ModelSpec], Dict[str, Any], Dict[str, str]]] = None


def _discover(refresh: bool = False):
    global _CACHE
    if _CACHE is not None and not refresh:
        return _CACHE
    from mass_probe.v2_fair import models as models_pkg

    specs: Dict[str, ModelSpec] = {}
    modules: Dict[str, Any] = {}
    errors: Dict[str, str] = {}
    for info in sorted(pkgutil.iter_modules(models_pkg.__path__), key=lambda m: m.name):
        if info.name.startswith("_"):
            continue
        modname = f"{models_pkg.__name__}.{info.name}"
        try:
            mod = importlib.import_module(modname)
        except Exception as exc:
            errors[modname] = repr(exc)
            continue
        mod_specs = getattr(mod, "SPECS", None)
        if not isinstance(mod_specs, dict) or not hasattr(mod, "build"):
            errors[modname] = "module lacks SPECS dict or build()"
            continue
        for name, spec in mod_specs.items():
            if name != spec.name:
                errors[modname] = f"SPECS key {name!r} != spec.name {spec.name!r}"
                continue
            if name in specs:
                errors[modname] = f"duplicate model name {name!r} (already in {modules[name].__name__})"
                continue
            specs[name] = spec
            modules[name] = mod
    _CACHE = (specs, modules, errors)
    return _CACHE


def list_models() -> List[str]:
    return sorted(_discover()[0])


def get_spec(name: str) -> ModelSpec:
    specs, _mods, errors = _discover()
    if name not in specs:
        raise KeyError(f"unknown model {name!r}; known: {sorted(specs)}; import errors: {errors}")
    return specs[name]


def module_of(name: str):
    get_spec(name)
    return _discover()[1][name]


def build(name: str, device: str = "cuda:0"):
    """(Original non-English docstring omitted in the public release.)"""
    spec = get_spec(name)
    return module_of(name).build(spec, device)


def import_errors() -> Dict[str, str]:
    return dict(_discover()[2])
