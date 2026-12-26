"""Stop E's start-up hook for the GN0 client (bae environment). stope_run.sh puts this folder on PYTHONPATH for the one
eval_remote.sh call of an audio variant (Z0, Z). It first attaches Step 1's episode filter and per-episode timer
(../../../2026-11-21-rung1-wnm3d-baseline/src/rung1_hook/rung1_filter.py, imported unchanged), then arms stop E's
client hook (../stope_client.py). Without STOPE_CONFIG it ends the process (this folder on PYTHONPATH means an audio
run was meant). Any failure ends the process at once (exit 97, as Step 1's hook), never an unpatched run.
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.dirname(_HERE)
_RUNG1 = os.path.join(os.path.dirname(os.path.dirname(_SRC)), "2026-11-21-rung1-wnm3d-baseline", "src", "rung1_hook")


def _fatal(msg):
    sys.stderr.write("[stope client] FATAL: %s\n" % msg)
    sys.stderr.flush()
    os._exit(97)


def _install():
    if not os.environ.get("STOPE_CONFIG"):
        _fatal("stope_client_hook is on PYTHONPATH but STOPE_CONFIG is empty")
    if not os.environ.get("RUNG1_EPISODE_IDS"):
        _fatal("RUNG1_EPISODE_IDS is empty: Step 1's episode filter would not attach")
    for p in (_SRC, _RUNG1):
        if p not in sys.path:
            sys.path.insert(0, p)
    try:
        import rung1_filter
        rung1_filter.install()
        import stope_client
        session = stope_client.session_from_env()
        if os.environ.get("WALK_CAP"):
            import walk_cap
            walk_cap.install(session)
        stope_client.install(session)
        if os.environ.get("DAGGER_ROOT"):
            import dagger_client
            dagger_client.install(session)
    except BaseException as exc:  # noqa: BLE001 - any failure must stop the client
        import traceback
        traceback.print_exc()
        _fatal("hook failed to attach: %r" % (exc,))
    sys.stderr.write("[stope client] hook armed (pid %d)\n" % os.getpid())


_install()
