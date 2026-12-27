"""Stop A's start-up hook (ours; route A check 2's sitecustomize pattern). PYTHONPATH points at this folder, so
Python imports this file at start-up in every process of the run. It imports neither torch nor WNM-3D here and does
nothing unless LOCAL_RANK is set (torch.distributed.run sets it in the training process); with LOCAL_RANK set and
STOPA_CONFIG empty it ends the process (exit 3), since this folder on PYTHONPATH means a stop A run was meant.
Then it puts an import finder first on sys.meta_path: when WNM-3D's experiment base module or its LeRobot dataset
module has been imported, it hands the module to ../stopa_runtime.py (on_base, on_lerobot). Any failure there is
raised, so the run stops instead of training the released model unnoticed (RUN-stopa.md checks the "[stopa]" lines).
A problem found here, at start-up, ends the process with os._exit: Python's site module would print and swallow an
exception raised from sitecustomize, and the release would then train unchanged.
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.dirname(_HERE)
_TARGETS = {"gammanav.vln.experiment.base": "on_base", "gammanav.vln.data.dataset.lerobot": "on_lerobot",
            "gammanav.vln.data.dataset.lerobot_sharded": "on_sharded"}


class _Loader:
    def __init__(self, inner, hook):
        self._inner, self._hook = inner, hook

    def create_module(self, spec):
        create = getattr(self._inner, "create_module", None)
        return create(spec) if create is not None else None

    def exec_module(self, module):
        self._inner.exec_module(module)
        if _SRC not in sys.path:
            sys.path.insert(0, _SRC)
        import stopa_runtime
        getattr(stopa_runtime, self._hook)(module)

    def __getattr__(self, name):
        return getattr(self._inner, name)


class _Finder:
    def __init__(self):
        self.done = set()

    def find_spec(self, fullname, path=None, target=None):
        if fullname not in _TARGETS or fullname in self.done:
            return None
        self.done.add(fullname)
        for finder in sys.meta_path:
            if finder is self or not hasattr(finder, "find_spec"):
                continue
            spec = finder.find_spec(fullname, path, target)
            if spec is not None:
                if spec.loader is None or not hasattr(spec.loader, "exec_module"):
                    raise ImportError("[stopa] unexpected loader for %s: %r" % (fullname, spec.loader))
                spec.loader = _Loader(spec.loader, _TARGETS[fullname])
                return spec
        return None


def _fatal(msg):
    sys.stderr.write("[stopa] FATAL: %s\n" % msg)
    sys.stderr.flush()
    os._exit(3)


def _install():
    if os.environ.get("LOCAL_RANK") is None:
        return None
    if not os.environ.get("STOPA_CONFIG"):
        _fatal("stopa_hook is on PYTHONPATH in a training process but STOPA_CONFIG is empty (pid %d)" % os.getpid())
    already = [m for m in _TARGETS if m in sys.modules]
    if already:
        _fatal("imported before the hook: %s" % already)
    f = _Finder()
    sys.meta_path.insert(0, f)
    sys.stderr.write("[stopa] hook armed (pid %d)\n" % os.getpid())
    return f


_STOPA_FINDER = _install()
