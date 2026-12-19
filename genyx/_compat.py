"""Backward-compatible import aliases for the legacy ``honey`` namespaces.

The project was renamed from HONEY to GENYX.  Existing scripts, notebooks,
Kaggle kernels and downstream users still import ``honey`` / ``honey_vision``,
so those names keep working as thin aliases in front of the new packages.

The alias mechanism is deliberately namespace-level only: it changes *where*
code is imported from, never *what* the code does.  Weights, checkpoints,
latent statistics, datasets and serialised metadata are untouched.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
from importlib.abc import Loader, MetaPathFinder
from importlib.machinery import ModuleSpec
from types import ModuleType
from typing import Optional, Sequence

__all__ = ["install_alias", "make_alias_package"]

_RESERVED = frozenset(
    {
        "__path__",
        "__all__",
        "__spec__",
        "__loader__",
        "__file__",
        "__package__",
        "__builtins__",
        "__getattr__",
        "__dir__",
        "__doc__",
    }
)


class _AliasLoader(Loader):
    """Loader that re-points a module object at its canonical counterpart."""

    def __init__(self, real_name: str) -> None:
        self._real_name = real_name

    def create_module(self, spec: ModuleSpec) -> Optional[ModuleType]:
        return importlib.import_module(self._real_name)

    def exec_module(self, module: ModuleType) -> None:
        # The canonical module has already been executed by ``create_module``.
        return None

    def _real_spec(self) -> ModuleSpec:
        return importlib.util.find_spec(self._real_name)

    def get_code(self, fullname: str):
        return self._real_spec().loader.get_code(self._real_name)

    def get_filename(self, fullname: str) -> str:
        return self._real_spec().loader.get_filename(self._real_name)

    def get_source(self, fullname: str) -> Optional[str]:
        loader = self._real_spec().loader
        getter = getattr(loader, "get_source", None)
        if getter is None:
            return None
        return getter(self._real_name)

    def is_package(self, fullname: str) -> bool:
        return self._real_spec().submodule_search_locations is not None


class _AliasFinder(MetaPathFinder):
    """Resolves ``<alias>.*`` imports to ``<real>.*`` modules."""

    def __init__(self, alias: str, real: str) -> None:
        self._alias = alias
        self._real = real
        self._prefix = alias + "."

    def find_spec(
        self,
        fullname: str,
        path: Optional[Sequence[str]] = None,
        target: Optional[ModuleType] = None,
    ) -> Optional[ModuleSpec]:
        if not fullname.startswith(self._prefix):
            return None
        real_name = self._real + fullname[len(self._alias):]
        try:
            real_spec = importlib.util.find_spec(real_name)
        except (ImportError, AttributeError, ValueError):
            return None
        if real_spec is None:
            return None
        spec = ModuleSpec(fullname, _AliasLoader(real_name))
        # ``origin`` and ``has_location`` must mirror the canonical module so
        # that ``python -m honey.runner`` gets a usable ``sys.argv[0]``.
        spec.origin = real_spec.origin
        spec.has_location = real_spec.has_location
        if real_spec.submodule_search_locations is not None:
            spec.submodule_search_locations = list(real_spec.submodule_search_locations)
        return spec


def install_alias(alias: str, real: str) -> None:
    """Register ``alias`` -> ``real`` submodule aliasing exactly once."""

    for finder in sys.meta_path:
        if isinstance(finder, _AliasFinder) and finder._alias == alias:
            return
    sys.meta_path.insert(0, _AliasFinder(alias, real))


def make_alias_package(
    alias: str, real: str, doc: str, module: Optional[ModuleType] = None
) -> ModuleType:
    """Turn the calling module into a lazy alias of ``real``.

    The returned module proxies attribute access to the canonical package so
    that ``from honey import PRESETS`` and ``honey.models.latent_stats`` keep
    working without eagerly importing the whole package.
    """

    install_alias(alias, real)

    def __getattr__(name: str):
        if name in _RESERVED:
            raise AttributeError(name)
        canonical = importlib.import_module(real)
        if hasattr(canonical, name):
            value = getattr(canonical, name)
        else:
            try:
                value = importlib.import_module(real + "." + name)
            except ImportError as exc:
                raise AttributeError(
                    f"module {alias!r} has no attribute {name!r}"
                ) from exc
        module.__dict__[name] = value
        return value

    def __dir__():
        canonical = importlib.import_module(real)
        return sorted(set(list(module.__dict__) + dir(canonical)))

    if module is None:
        module = sys.modules[__name__]
    module.__getattr__ = __getattr__
    module.__dir__ = __dir__
    module.__doc__ = doc
    return module
