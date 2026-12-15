"""Old name of :mod:`whobpyt.archive` (frozen code of published papers).

Kept so existing scripts keep working: ``import whobpyt.depr.momi2023.jansen_rit``
returns the very same module object as ``whobpyt.archive.momi2023.jansen_rit``
(no second copy, so classes and ``isinstance`` checks agree). New code should
import from :mod:`whobpyt.archive`.
"""

import importlib
import importlib.abc
import importlib.util
import sys
import warnings

from whobpyt.archive import *  # noqa: F401,F403

_OLD, _NEW = __name__, 'whobpyt.archive'

warnings.warn("whobpyt.depr has been renamed whobpyt.archive; please update imports.",
              FutureWarning, stacklevel=2)


class _ArchiveAlias(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Resolve ``whobpyt.depr.<x>`` to the already-importable ``whobpyt.archive.<x>``."""

    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith(_OLD + '.'):
            return importlib.util.spec_from_loader(fullname, self)
        return None

    def create_module(self, spec):
        module = importlib.import_module(_NEW + spec.name[len(_OLD):])
        self._spec = module.__spec__
        return module

    def exec_module(self, module):
        # the import machinery stamped the alias spec on the module; restore it
        module.__spec__ = self._spec


if not any(isinstance(f, _ArchiveAlias) for f in sys.meta_path):
    sys.meta_path.insert(0, _ArchiveAlias())
