"""Convenience exports when the parent of the project is on sys.path."""

import sys

from . import mxhbbpe as _impl
from .mxhbbpe import *
from .mxhbbpe import __all__

# Expose the reference-style submodules from this outer wrapper as well.
for _name in ("base", "basic", "regex", "gpt4"):
    _module = getattr(_impl, _name)
    sys.modules[f"{__name__}.{_name}"] = _module
    globals()[_name] = _module

del _impl, _name, _module
