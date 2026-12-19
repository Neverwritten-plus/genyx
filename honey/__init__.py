"""Legacy ``honey`` namespace — kept for backward compatibility.

The project was renamed to **GENYX**.  ``honey`` is retained as a deprecated
alias of the :mod:`genyx` package so that existing scripts, notebooks and
Kaggle kernels keep working unchanged::

    import honey                 # -> genyx
    from honey.data.dataset import VideoClipDataset
    python -m honey.sample ...

Nothing about the model, the weights or the data changes: the alias only
re-points the import namespace.
"""

import sys

from genyx._compat import make_alias_package as _make_alias_package

_make_alias_package(
    "honey",
    "genyx",
    "Deprecated alias for the GENYX package (formerly ``honey``).",
    module=sys.modules[__name__],
)

__all__ = []
