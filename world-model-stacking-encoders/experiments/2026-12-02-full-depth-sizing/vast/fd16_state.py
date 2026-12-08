"""Read a `vastai show instance --raw` JSON (file path) and exit 0 only if the instance reads as stopped (fd16_timer.sh's
hard-stop confirmation). The field names are RECALLED, not checked against Vast's documentation: actual_status,
cur_state, intended_status; a stopped instance is taken to show actual_status "exited" or "stopped", or cur_state
"stopped". RUN-vast-16.md's day-of checklist reads them from the --check-key output (--print) before the run relies on
them. Unknown or missing fields: exit 1 (not confirmed), so the timer keeps retrying rather than trusting a guess.
usage: python fd16_state.py <file> [--print]"""

import json
import sys

STOPPED_ACTUAL = ("exited", "stopped")


def stopped(d):
    if isinstance(d, list):
        d = d[0] if d else {}
    if isinstance(d, dict) and "instances" in d and isinstance(d["instances"], (dict, list)):
        d = d["instances"][0] if isinstance(d["instances"], list) and d["instances"] else d["instances"]
    if not isinstance(d, dict):
        return False, {}
    fields = {k: d.get(k) for k in ("actual_status", "cur_state", "intended_status", "start_date", "dph_total")}
    return d.get("actual_status") in STOPPED_ACTUAL or d.get("cur_state") == "stopped", fields


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    try:
        with open(argv[0]) as f:
            ok, fields = stopped(json.load(f))
    except Exception as e:      # noqa: BLE001 - unreadable = not confirmed
        print(f"unreadable instance state: {type(e).__name__}: {e}")
        return 1
    print(("STOPPED " if ok else "not stopped ") + json.dumps(fields))
    return 0 if ok or "--print" in argv else 1


if __name__ == "__main__":
    sys.exit(main())
