"""Model registry: auto-discovers the modules under ``mass_probe.v2_fair.models``.

Each model module (models/<family>.py) exports:

* ``SPECS: Dict[str, ModelSpec]`` -- model name -> spec (model names are globally unique);
* ``build(spec: ModelSpec, device: str) -> Extractor`` -- builds a frozen feature extractor (see the common.Extractor protocol).

Modules import their heavy dependencies (diffusers, third-party sources, ...) only when used: keep top-level
imports lightweight and put heavy imports inside ``build``, so that ``list_models()`` does not fail because one
family's dependencies are missing. Modules that fail to import are recorded in ``import_errors()`` and do not
affect the others.
"""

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
    """``registry.build(name, device)`` -> Extractor."""
    spec = get_spec(name)
    return module_of(name).build(spec, device)


def import_errors() -> Dict[str, str]:
    return dict(_discover()[2])
