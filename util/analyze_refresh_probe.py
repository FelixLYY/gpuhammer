#!/usr/bin/env python3
"""
Analyze raw per-access latency samples produced by `refresh_probe` to
empirically estimate tREFI (and flag any coarser secondary periodicity that
could indicate RFM/TRR-style intervention) WITHOUT assuming a datasheet
value.

Input: a text file with one latency sample (nanoseconds) per line, in the
order the accesses were issued (produced by `refresh_probe`).

Method:
  1. Build a cumulative-time axis from the raw per-access latencies (each
     sample IS the duration of that single access), so real elapsed time
     between any two accesses is just a prefix-sum difference - this stays
     accurate even though individual accesses jitter a little.
  2. Flag "spike" accesses whose latency is far above the typical access
     time (robust median + k * MAD), which is what a REF/RFM command
     stalling the memory controller looks like.
  3. Merge consecutive flagged samples into clusters (one stall usually
     spans a couple of samples), then look at the spacing between cluster
     midpoints in real elapsed time - this spacing is the tREFI estimate.
  4. Report the distribution of spacings; a single tight mode = plain
     periodic refresh; a bimodal distribution (an occasional much longer
     gap at some multiple of the main period) is a red flag for
     coarser-granularity refresh management (RFM) riding on top of tREFI.
"""
import argparse
import statistics
import sys


def load_samples(path):
    with open(path) as f:
        return [int(line) for line in f if line.strip()]


def mad(values, med):
    deviations = [abs(v - med) for v in values]
    return statistics.median(deviations)


def find_clusters(samples, cum_time, threshold):
    clusters = []
    current = []
    for i, v in enumerate(samples):
        if v >= threshold:
            current.append(i)
        else:
            if current:
                clusters.append(current)
                current = []
    if current:
        clusters.append(current)

    # Midpoint of each cluster, in elapsed-time terms.
    midpoints = []
    for cluster in clusters:
        idxs = cluster
        mid_idx = idxs[len(idxs) // 2]
        midpoints.append(cum_time[mid_idx])
    return clusters, midpoints


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file", help="raw latency samples, one ns value per line")
    ap.add_argument("--k", type=float, default=4.0,
                     help="spike threshold = median + k * MAD (default 4), "
                          "ignored if --mult is given")
    ap.add_argument("--mult", type=float, default=None,
                     help="spike threshold = mult * median (overrides --k); "
                          "use this when the baseline is too tight for MAD "
                          "to give a useful threshold")
    args = ap.parse_args()

    samples = load_samples(args.file)
    n = len(samples)
    if n < 100:
        print("not enough samples", file=sys.stderr)
        sys.exit(1)

    med = statistics.median(samples)
    m = mad(samples, med)
    if args.mult is not None:
        threshold = med * args.mult
    else:
        # MAD can be 0 (or tiny relative to normal jitter) if the baseline
        # is extremely tight; fall back to a multiplicative threshold in
        # that case so normal jitter isn't mistaken for refresh spikes.
        threshold = med + args.k * m if m > 0.02 * med else med * 2.0

    cum_time = [0] * n
    total = 0
    for i, v in enumerate(samples):
        total += v
        cum_time[i] = total

    clusters, midpoints = find_clusters(samples, cum_time, threshold)

    print(f"samples:            {n}")
    print(f"total elapsed time: {total / 1000.0:.1f} us ({total / 1e6:.3f} ms)")
    print(f"baseline median:    {med} ns   MAD: {m} ns")
    print(f"spike threshold:    {threshold:.1f} ns")
    print(f"spike clusters:     {len(clusters)}")
    print(f"spiked samples:     {sum(len(c) for c in clusters)} "
          f"({100.0 * sum(len(c) for c in clusters) / n:.3f}% of all samples)")

    if len(midpoints) < 3:
        print("too few clusters to estimate a period - lower --k or "
              "collect more samples", file=sys.stderr)
        sys.exit(1)

    spacings = [b - a for a, b in zip(midpoints[:-1], midpoints[1:])]
    spacings_sorted = sorted(spacings)
    med_spacing = statistics.median(spacings)
    mean_spacing = statistics.mean(spacings)

    print()
    print("--- inter-cluster spacing (candidate tREFI) ---")
    print(f"median spacing: {med_spacing} ns ({med_spacing / 1000.0:.3f} us)")
    print(f"mean spacing:   {mean_spacing:.1f} ns ({mean_spacing / 1000.0:.3f} us)")
    print(f"min spacing:    {min(spacings)} ns")
    print(f"max spacing:    {max(spacings)} ns")

    # Rough histogram (log-scaled buckets) to spot a bimodal distribution,
    # which would suggest a second, coarser periodicity (RFM-like).
    print()
    print("--- spacing histogram (to spot a second/coarser period) ---")
    buckets = {}
    for s in spacings:
        # bucket to nearest 10% of the median spacing
        bucket = round(s / max(med_spacing, 1) * 10) / 10.0
        buckets[bucket] = buckets.get(bucket, 0) + 1
    for bucket in sorted(buckets):
        count = buckets[bucket]
        bar = "#" * min(count, 60)
        print(f"{bucket:5.1f}x median  n={count:6d}  {bar}")

    # Flag candidate secondary period: spacings that are a near-integer
    # multiple (>=3x) of the median AND occur with some regularity.
    multiples = [round(s / med_spacing) for s in spacings if s / med_spacing >= 2.5]
    if multiples:
        from collections import Counter
        counter = Counter(multiples)
        top = counter.most_common(3)
        print()
        print("--- possible coarser periodicity (candidate RFM) ---")
        for mult, cnt in top:
            print(f"~{mult}x the median tREFI spacing occurred {cnt} times "
                  f"(~{mult * med_spacing / 1000.0:.2f} us)")
    else:
        print()
        print("No spacings found at >=2.5x the median - no evidence of a "
              "coarser secondary refresh period in this sample.")


if __name__ == "__main__":
    main()
