"""Host rule of the 16-layer sizing check (PLAN amendment 2026-12-08, "Provider and card"; RUN-vast-16.md section 1):
an offer is allowed only if its worst case, hours-in-cap x billed rate + data in at the host's download price + data out
at its upload price, is at most the cap. Arithmetic only, no network.

usage: python3.11 fd16_quote.py --dph <billed $/h at 300 GB> --down-per-tb <$> --up-per-tb <$>
                                [--hours 3] [--gb-in 45] [--gb-out 1] [--cap 5] [--soft-hours 2.5]
Prints the worst case and its parts, the cost at the soft stop, and ALLOWED or NOT ALLOWED (exit 0 / 1).
--gb-in 45: the PLAN's "about 45 GB in" (Wan 20 GB, the slice about 3.8 GB, DINOv3 1.2 GB, pip, with room);
--gb-out 1: the results and logs (JSON and logs; the checkpoints are deleted on the machine) with room.
"""

import argparse
import sys


def worst_case(dph, down_tb, up_tb, hours=3.0, gb_in=45.0, gb_out=1.0):
    parts = {"compute": hours * dph, "in": gb_in / 1000 * down_tb, "out": gb_out / 1000 * up_tb}
    return sum(parts.values()), parts


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--dph", type=float, required=True, help="the offer's billed $/h with the 300 GB disk in the rate")
    p.add_argument("--down-per-tb", type=float, required=True)
    p.add_argument("--up-per-tb", type=float, required=True)
    p.add_argument("--hours", type=float, default=3.0)
    p.add_argument("--soft-hours", type=float, default=2.5)
    p.add_argument("--gb-in", type=float, default=45.0)
    p.add_argument("--gb-out", type=float, default=1.0)
    p.add_argument("--cap", type=float, default=5.0)
    a = p.parse_args(argv)
    if min(a.dph, a.down_per_tb, a.up_per_tb) < 0 or a.dph == 0:
        p.error("prices must be non-negative and the rate above 0")
    total, parts = worst_case(a.dph, a.down_per_tb, a.up_per_tb, a.hours, a.gb_in, a.gb_out)
    soft, _ = worst_case(a.dph, a.down_per_tb, a.up_per_tb, a.soft_hours, a.gb_in, a.gb_out)
    ok = total <= a.cap
    print(f"worst case at {a.hours:g} h: ${total:.2f} = compute ${parts['compute']:.2f} + {a.gb_in:g} GB in "
          f"${parts['in']:.2f} + {a.gb_out:g} GB out ${parts['out']:.2f}; at the soft stop ({a.soft_hours:g} h) "
          f"${soft:.2f}; cap ${a.cap:g}: {'ALLOWED' if ok else 'NOT ALLOWED'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
