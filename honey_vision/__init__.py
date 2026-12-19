"""Legacy ``honey_vision`` namespace — kept for backward compatibility.

The project was renamed to **GENYX**.  ``honey_vision`` is retained as a
deprecated alias of the :mod:`genyx_vision` package so that existing scripts,
notebooks, Kaggle kernels and API consumers keep working unchanged::

    from honey_vision import PRESETS
    from honey_vision.pipeline import generate

Only the import namespace changes; the engine, the model registry and the
attribution/licence statements are unchanged.
"""

import sys

from genyx._compat import make_alias_package as _make_alias_package

_make_alias_package(
    "honey_vision",
    "genyx_vision",
    "Deprecated alias for the GENYX Vision package (formerly ``honey_vision``).",
    module=sys.modules[__name__],
)

__all__ = []
