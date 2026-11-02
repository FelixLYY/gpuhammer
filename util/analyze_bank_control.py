#!/usr/bin/env python3
"""
analyze_bank_control.py <interference_bank_control output dir>

Cluster rate (consecutive over-threshold probes per ms) for the conditions
idle / samebank / diffbank / samerow written by interference_bank_control.
Threshold = max(p99.9 of pooled idle probe latencies (stalls excluded),
2 x idle median), as in the multi-warp driver's robust mode.

Candidate interference only: a rate difference between conditions is an
observation about bank/row relationships, not proof of REF/RFM or tREFI.
"""
import csv
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from analyze_interference_clusters import analyze_trial, q  # noqa: E402

STALL_NS = 100000
CONDS = ["idle", "samebank", "diffbank", "samerow"]


def lats(path):
    with open(path) as f:
        return [int(x["probe_latency_ns"]) for x in csv.DictReader(f)]


def main():
    d = Path(sys.argv[1])
    s = d / "samples"
    pool = [x for p in sorted(s.glob("idle_*.csv")) for x in lats(p)
            if x < STALL_NS]
    if not pool:
        sys.exit("no idle samples")
    thr = max(q(pool, 0.999), 2 * st.median(pool))
    print(f"threshold_ns={thr:.0f} (idle median {st.median(pool):.0f}, "
          f"n={len(pool)})\n")
    print(f"{'cond':9} {'n':>3} {'ms/trial':>9} "
          f"{'clusters/ms med [p25-p75]':>28} {'stalls/ms':>10}")
    for c in CONDS:
        rows = []
        for p in sorted(s.glob(f"{c}_*.csv")):
            cl, stalls, ms = analyze_trial(p, thr, STALL_NS)
            if ms > 0:
                rows.append((len(cl) / ms, stalls / ms, ms))
        if not rows:
            continue
        cr = [r[0] for r in rows]
        print(f"{c:9} {len(rows):>3} {st.mean(r[2] for r in rows):9.1f} "
              f"{st.median(cr):9.3f} [{q(cr, .25):.3f}-{q(cr, .75):.3f}]"
              f"{'':6}{st.mean(r[1] for r in rows):10.4f}")
    lay = d / "layout.txt"
    if lay.exists():
        print()
        for line in lay.read_text().splitlines():
            if ("pair_check" in line or line.startswith("mapping")):
                print(line)


if __name__ == "__main__":
    main()
