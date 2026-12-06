"""A small import hook shared by stop E's two start-up hooks (standard library only). Ours; the pattern of stop A's
stopa_hook/sitecustomize.py, generalised: when one of the named modules has been executed, a callback gets the module,
once. A failure in a callback is raised to the importer, so the process stops instead of running unpatched.
"""
from __future__ import annotations

import sys


class _Loader:
    def __init__(self, inner, callback):
        self._inner, self._callback = inner, callback

    def create_module(self, spec):
        create = getattr(self._inner, "create_module", None)
        return create(spec) if create is not None else None

    def exec_module(self, module):
        self._inner.exec_module(module)
        self._callback(module)

    def __getattr__(self, name):
        return getattr(self._inner, name)


class Finder:
    def __init__(self, targets: dict, tag: str):
        self.targets = dict(targets)      # module name -> callback(module)
        self.done = set()
        self.tag = tag

    def find_spec(self, fullname, path=None, target=None):
        if fullname not in self.targets or fullname in self.done:
            return None
        self.done.add(fullname)
        for finder in sys.meta_path:
            if finder is self or not hasattr(finder, "find_spec"):
                continue
            spec = finder.find_spec(fullname, path, target)
            if spec is not None:
                if spec.loader is None or not hasattr(spec.loader, "exec_module"):
                    raise ImportError(f"[{self.tag}] unexpected loader for {fullname}: {spec.loader!r}")
                spec.loader = _Loader(spec.loader, self.targets[fullname])
                return spec
        return None


def arm(targets: dict, tag: str) -> Finder:
    """Put a finder for 'targets' first on sys.meta_path. Refuses when a target is already imported."""
    already = [m for m in targets if m in sys.modules]
    if already:
        raise RuntimeError(f"[{tag}] imported before the hook: {already}")
    f = Finder(targets, tag)
    sys.meta_path.insert(0, f)
    return f
