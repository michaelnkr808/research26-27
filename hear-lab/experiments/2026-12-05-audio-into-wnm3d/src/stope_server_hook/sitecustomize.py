"""Stop E's start-up hook for the WNM-3D server (wnm_3d environment). stope_run.sh puts this folder on PYTHONPATH for
the server of an audio variant (Z0, Z); the released wnm_3d_server.sh keeps it (it prepends the WNM-3D root). Only the
torchrun child (LOCAL_RANK set) is hooked; there, without STOPE_CONFIG the process ends (exit 3), and with a world
size other than 1 too (the audio is kept on rank 0 only; Step 1 runs one GPU per replica). Any failure ends the
process at once, never a server that runs the release while an audio run was meant. The hooked process names itself in
STOPE_HOOKED_PID, and a Python process it starts (which inherits its environment, e.g. torch's compile worker) is not
hooked: in eval-fs1-r3 such a second install wrote an empty stope_server_checkpoint.json over the server's own (LOG
2026-12-23).
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.dirname(_HERE)


def _fatal(msg):
    sys.stderr.write("[stope server] FATAL: %s\n" % msg)
    sys.stderr.flush()
    os._exit(3)


def _install():
    if os.environ.get("LOCAL_RANK") is None:
        return
    if not os.environ.get("STOPE_CONFIG"):
        _fatal("stope_server_hook is on PYTHONPATH but STOPE_CONFIG is empty (pid %d)" % os.getpid())
    parent = os.environ.get("STOPE_HOOKED_PID")
    if parent and parent != str(os.getpid()):
        sys.stderr.write("[stope server] pid %d started by the hooked server %s: not hooked\n" % (os.getpid(), parent))
        return
    os.environ["STOPE_HOOKED_PID"] = str(os.getpid())
    if os.environ.get("WORLD_SIZE", "1") != "1":
        _fatal("WORLD_SIZE is %s; stop E serves one GPU per replica" % os.environ.get("WORLD_SIZE"))
    if _SRC not in sys.path:
        sys.path.insert(0, _SRC)
    try:
        import stope_server
        stope_server.install(stope_server.runtime_from_env())
    except BaseException as exc:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        _fatal("hook failed to attach: %r" % (exc,))
    sys.stderr.write("[stope server] hook armed (pid %d)\n" % os.getpid())


_install()
