"""The local link between stop E's processes (standard library only, so it imports in every environment: GN0's bae,
Step 2's step2audio, the encoder check's midasheng). Ours.

Each audio service listens on 127.0.0.1 with multiprocessing.connection (pickled messages, an authentication key read
from a mode-600 file the run writes). A request is (op, args); the reply is a dict, or {"error": text} when the
service failed on that request (the caller raises, so a failure stops the run instead of feeding the model silence).
"""
from __future__ import annotations

import os
import stat
import time
import traceback
from multiprocessing.connection import Client, Listener
from pathlib import Path


def read_authkey(path) -> bytes:
    p = Path(path)
    mode = stat.S_IMODE(p.stat().st_mode)
    if mode & 0o077:
        raise PermissionError(f"{p}: mode {oct(mode)}; the key file must be readable by its owner only (600)")
    key = p.read_bytes().strip()
    if len(key) < 16:
        raise ValueError(f"{p}: key shorter than 16 bytes")
    return key


def write_authkey(path) -> None:
    p = Path(path)
    if p.exists():
        raise FileExistsError(p)
    fd = os.open(str(p), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as fh:
        fh.write(os.urandom(32).hex().encode())


def serve(handler, port: int, authkey: bytes, say=print, ready_file=None) -> None:
    """Serve one connection at a time until a client sends ("shutdown", {}). handler(op, args) -> dict."""
    with Listener(("127.0.0.1", int(port)), authkey=authkey) as ls:
        if ready_file:
            Path(ready_file).write_text(str(os.getpid()) + "\n", encoding="utf-8")
        say(f"listening on 127.0.0.1:{port}")
        while True:
            with ls.accept() as conn:
                say(f"connection from {ls.last_accepted}")
                while True:
                    try:
                        op, args = conn.recv()
                    except EOFError:
                        say("connection closed")
                        break
                    if op == "shutdown":
                        conn.send({"ok": True})
                        say("shutdown requested")
                        return
                    try:
                        conn.send(handler(op, args))
                    except Exception as exc:  # noqa: BLE001 - reported to the caller, which stops the run
                        say(f"request {op} failed: {exc!r}\n{traceback.format_exc()}")
                        conn.send({"error": f"{op}: {exc!r}"})


class ServiceClient:
    def __init__(self, port: int, authkey: bytes, connect_timeout_s: float = 600.0, retry_s: float = 2.0):
        deadline = time.time() + float(connect_timeout_s)
        last = None
        while True:
            try:
                self.conn = Client(("127.0.0.1", int(port)), authkey=authkey)
                return
            except (ConnectionRefusedError, OSError) as exc:
                last = exc
                if time.time() > deadline:
                    raise TimeoutError(f"no audio service on 127.0.0.1:{port} after {connect_timeout_s} s: {last!r}")
                time.sleep(retry_s)

    def call(self, op: str, **args) -> dict:
        self.conn.send((op, args))
        out = self.conn.recv()
        if isinstance(out, dict) and "error" in out:
            raise RuntimeError(f"audio service: {out['error']}")
        return out

    def close(self) -> None:
        try:
            self.conn.close()
        except Exception:  # noqa: BLE001
            pass


if __name__ == "__main__":   # python3 stope_ipc.py shutdown KEYFILE PORT [PORT ...] (stope_run.sh, after the client)
    import sys
    if len(sys.argv) < 4 or sys.argv[1] != "shutdown":
        raise SystemExit("usage: stope_ipc.py shutdown KEYFILE PORT [PORT ...]")
    _key = read_authkey(sys.argv[2])
    for _p in sys.argv[3:]:
        try:
            _c = ServiceClient(int(_p), _key, 30.0)
            _c.call("shutdown")
            _c.close()
        except Exception as _exc:  # noqa: BLE001 - the services are killed by stope_run.sh's cleanup anyway
            print(f"shutdown {_p}: {_exc!r}")
