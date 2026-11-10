#!/usr/bin/env python3
"""Exploratory saved-row timing, not a physical sub-bank or RFM-counter decoder."""
import argparse
import csv
import hashlib
import itertools
import json
import random
import statistics
import subprocess
from collections import defaultdict
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def quantile(values, fraction):
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def summary(values):
    median = statistics.median(values)
    return dict(median=median, mad=statistics.median(abs(x - median) for x in values),
                p95=quantile(values, .95), p99=quantile(values, .99),
                minimum=min(values), maximum=max(values))


def repeat_ci(values):
    rng = random.Random(42)
    means = [statistics.mean(rng.choices(values, k=len(values))) for _ in range(1000)]
    return quantile(means, .025), quantile(means, .975)


def clusters(samples, threshold):
    """Consecutive above-threshold loads; a deliberate pause breaks a cluster."""
    events = []
    current = []
    for sample in samples:
        if sample["pause_elapsed_ns"] or sample["load_cycles"] <= threshold:
            if current:
                events.append(current)
                current = []
        if sample["load_cycles"] > threshold:
            current.append(sample)
    if current:
        events.append(current)
    return events


def classify_pairs(aggregate):
    """Label each unordered row pair against its matched saved-same-row controls
    (or probe_only controls when same-row controls are omitted).

    Uses held-out repeat-median CIs at zero pause. "elevated" requires both
    ordered directions to lie entirely above both rows' control intervals;
    "not_elevated" requires both to lie entirely at or below them. Anything
    else (overlap, direction disagreement, missing data) is "inconclusive".
    """
    controls, probe_controls, pairs = {}, {}, {}
    for r in aggregate:
        if r["pause_every"] or r["pause_ns"]:
            continue
        if r["mode"] == "saved_same_row":
            controls[r["row_a"]] = r
        elif r["mode"] == "probe_only":
            probe_controls[r["row_a"]] = r
        elif r["mode"] == "saved_different_row":
            pairs[(r["row_a"], r["row_b"])] = r
    if not controls:
        controls = probe_controls
    results = []
    for a, b in sorted({tuple(sorted(k)) for k in pairs}):
        forward, backward = pairs.get((a, b)), pairs.get((b, a))
        ctrl = [controls.get(a), controls.get(b)]
        if forward is None or backward is None or None in ctrl:
            label, reason = "inconclusive", "missing direction or control"
        else:
            ctrl_high = max(c["ci95_high"] for c in ctrl)
            directions = (forward, backward)
            if all(d["ci95_low"] > ctrl_high for d in directions):
                label, reason = "elevated", "both directions above both controls"
            elif all(d["ci95_high"] <= ctrl_high for d in directions):
                label, reason = "not_elevated", "both directions within/below controls"
            else:
                label, reason = "inconclusive", "CI overlap or direction disagreement"
        results.append(dict(row_a=a, row_b=b, label=label, reason=reason,
                            forward_median=forward["mean_repeat_median"] if forward else "",
                            backward_median=backward["mean_repeat_median"] if backward else "",
                            control_ci95_high=max(c["ci95_high"] for c in ctrl)
                            if None not in ctrl else ""))
    return results


def candidate_groups(ids, pair_labels):
    """Group rows whose pairs are all mutually "elevated"; never force a partition.

    Components of the "elevated" graph are reported as candidate groups only
    if fully connected and free of inconclusive internal pairs. Otherwise the
    component is reported as inconsistent. Rows with no elevated pair are
    singletons. If every pair shares one label, the result is uninformative.
    """
    label = {(p["row_a"], p["row_b"]): p["label"] for p in pair_labels}
    neighbours = {i: set() for i in ids}
    for (a, b), value in label.items():
        if value == "elevated":
            neighbours[a].add(b)
            neighbours[b].add(a)
    seen, groups = set(), []
    for start in ids:
        if start in seen:
            continue
        stack, component = [start], set()
        while stack:
            node = stack.pop()
            if node not in component:
                component.add(node)
                stack.extend(neighbours[node] - component)
        seen |= component
        members = sorted(component)
        internal = [label.get(p, "inconclusive") for p in itertools.combinations(members, 2)]
        if len(members) == 1:
            status = "singleton_no_elevated_pair"
        elif all(v == "elevated" for v in internal):
            status = "candidate_group"
        else:
            status = "inconsistent_not_a_group"
        groups.append(dict(rows=members, status=status))
    labels = set(label.values())
    informative = len(labels) > 1 and "elevated" in labels
    if not informative:
        for group in groups:
            if group["status"] == "candidate_group":
                group["status"] = "uniform_elevation_no_contrast"
    return dict(groups=groups, informative=informative,
                label_counts={v: list(label.values()).count(v) for v in sorted(labels)},
                interpretation="Candidate interference groups from timing only; "
                               "not verified physical sub-banks")


def prepare(args):
    if args.repeats < 3 or not 2 <= args.samples <= 1000000:
        raise ValueError("use at least three repeats and 2..1000000 samples")
    if args.size_gib < 1:
        raise ValueError("allocation must be at least 1 GiB")
    rows_path = args.row_set.resolve()
    rows = [[int(x) for x in line.split()] for line in rows_path.read_text().splitlines()]
    ids = list(dict.fromkeys(args.rows))
    if len(ids) < 2:
        raise ValueError("select at least two distinct row IDs")
    size = args.size_gib * 2**30
    for row_id in ids:
        if row_id < 0 or row_id >= len(rows) or len(rows[row_id]) < 2:
            raise ValueError(f"row {row_id} missing or has fewer than two members")
        for offset in rows[row_id]:
            if offset < 0 or offset % 128 or offset + 128 > size:
                raise ValueError(f"row {row_id}: offset not aligned or outside allocation")
        if len(set(rows[row_id])) != len(rows[row_id]):
            raise ValueError(f"row {row_id} contains duplicate offsets")
    representatives = [rows[row_id][0] for row_id in ids]
    if len(set(representatives)) != len(representatives):
        raise ValueError("different saved rows share a representative offset")
    pairs = list(itertools.permutations(ids, 2))
    if args.stage == "recovery":
        if len(ids) != 2:
            raise ValueError("recovery requires exactly two manually selected candidate rows")
        if any(x < 2 or x % 2 for x in args.budgets):
            raise ValueError("pause budgets must be positive even numbers >= 2")
        if any(x < 0 or x > 10000000 for x in args.wait_ns):
            raise ValueError("waits must be between 0 and 10000000 ns")
        if not args.budgets or max(args.budgets) >= args.samples:
            raise ValueError("each pause budget must be smaller than samples")
    conditions = [(0, 0)] if args.stage == "pairs" else [
        (budget, wait) for budget in args.budgets for wait in sorted(set([0] + args.wait_ns))]
    jobs = []
    for repeat in range(args.repeats):
        batch = []
        for budget, wait in conditions:
            for row_id in ids:
                for mode in ("probe_only", "saved_same_row"):
                    batch.append(dict(mode=mode, row_a=row_id, row_b=row_id,
                                      a=rows[row_id][0],
                                      b=rows[row_id][0 if mode == "probe_only" else 1],
                                      repeat=repeat, pause_every=budget, pause_ns=wait))
            for a, b in pairs:
                batch.append(dict(mode="saved_different_row", row_a=a, row_b=b,
                                  a=rows[a][0], b=rows[b][0], repeat=repeat,
                                  pause_every=budget, pause_ns=wait))
        random.Random(args.seed + repeat).shuffle(batch)
        jobs.extend(batch)
    for index, job in enumerate(jobs):
        job.update(id=index, samples=args.samples)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "row_set.txt").write_bytes(rows_path.read_bytes())
    manifest = dict(stage=args.stage, allocation_bytes=size, seed=args.seed,
                    row_set_source=str(rows_path),
                    row_set_sha256=hashlib.sha256(rows_path.read_bytes()).hexdigest(),
                    placement="unverified_saved_offsets", jobs=jobs,
                    protocol="serial_alternating_loads",
                    interpretation="No verified sub-banks, ACT counts, MAX, or decrement",
                    threshold_rule="max(control median + 6*MAD, 1.5*median), repeat 0 only")
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    with (args.out / "jobs.txt").open("w") as stream:
        for job in jobs:
            stream.write(" ".join(str(job[key]) for key in
                                 ("id", "a", "b", "samples", "pause_every", "pause_ns")) + "\n")
    print(f"Prepared {len(jobs)} jobs; {len(jobs)*args.samples} requested loads.")
    print(f"Allocation: {args.size_gib} GiB. No GPU work performed.")
    print(f"Output directory: {args.out}")


def run(args):
    manifest = json.loads((args.out / "manifest.json").read_text())
    binary = ROOT / "src" / "out" / "build" / "row_interference_trace"
    if not binary.is_file():
        raise FileNotFoundError(f"build {binary} first")
    if (args.out / "samples.csv").exists() or (args.out / "run.log").exists():
        raise FileExistsError("run output already exists; prepare a new directory")
    with (args.out / "run.log").open("x") as log:
        subprocess.run([str(binary), str(manifest["allocation_bytes"]),
                        str(args.out / "jobs.txt"), str(args.out / "samples.csv"),
                        str(args.out / "device.txt")], stdout=log, stderr=subprocess.STDOUT,
                       check=True)
    analyze(args)


def analyze(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    manifest = json.loads((args.out / "manifest.json").read_text())
    jobs = manifest["jobs"]
    data = defaultdict(list)
    with (args.out / "samples.csv").open() as stream:
        for raw in csv.DictReader(stream):
            sample = {key: int(value) for key, value in raw.items()}
            if not 0 <= sample["job"] < len(jobs):
                raise ValueError("unknown job ID in raw samples")
            data[sample["job"]].append(sample)
    for job in jobs:
        samples = data[job["id"]]
        if len(samples) != job["samples"]:
            raise ValueError(f"incomplete job {job['id']}; raw data preserved")
        if [s["sample"] for s in samples] != list(range(job["samples"])):
            raise ValueError(f"unordered/duplicate samples in job {job['id']}")
    training = defaultdict(list)
    for job in jobs:
        if job["mode"] == "probe_only" and job["repeat"] == 0:
            training[job["row_a"]].extend(s["load_cycles"] for s in data[job["id"]])
    thresholds = {}
    for row_id, values in training.items():
        stats = summary(values)
        thresholds[row_id] = max(stats["median"] + 6 * stats["mad"], 1.5 * stats["median"])
    reports, events, recovery = [], [], []
    grouped = defaultdict(list)
    for job in jobs:
        samples = data[job["id"]]
        threshold = max(thresholds[job["row_a"]], thresholds[job["row_b"]])
        values = [s["load_cycles"] for s in samples]
        detected = clusters(samples, threshold)
        stats = summary(values)
        report = dict(job=job["id"], mode=job["mode"], row_a=job["row_a"],
                      row_b=job["row_b"], repeat=job["repeat"],
                      pause_every=job["pause_every"], pause_ns=job["pause_ns"],
                      threshold_cycles=threshold, **stats,
                      fraction_above=sum(x > threshold for x in values)/len(values),
                      clusters=len(detected),
                      right_censored_loads=len(samples) - (detected[-1][0]["sample"] + 1)
                      if detected else len(samples))
        reports.append(report)
        boundaries = [0] + [s["sample"] for s in samples if s["pause_elapsed_ns"]]
        for segment, begin in enumerate(boundaries):
            end = boundaries[segment + 1] if segment + 1 < len(boundaries) else len(samples)
            first = next((s for s in samples[begin:end] if s["load_cycles"] > threshold), None)
            recovery.append(dict(job=job["id"], segment=segment,
                                 mode=job["mode"], pause_ns=job["pause_ns"],
                                 pause_every=job["pause_every"],
                                 actual_pause_ns=samples[begin]["pause_elapsed_ns"],
                                 first_exceedance_requested_loads=first["sample"]-begin+1
                                 if first else "",
                                 observed_loads=end-begin,
                                 right_censored=int(first is None)))
        key = (job["mode"], job["row_a"], job["row_b"],
               job["pause_every"], job["pause_ns"])
        if job["repeat"] != 0:
            grouped[key].append(report)
        previous = None
        for event in detected:
            first, last = event[0], event[-1]
            uninterrupted = previous is not None and not any(
                s["pause_elapsed_ns"] for s in samples[previous["sample"] + 1:first["sample"] + 1])
            events.append(dict(job=job["id"], first_sample=first["sample"],
                               duration_ns=last["end_ns"] - first["start_ns"],
                               observed_cluster_samples=len(event),
                               requested_loads_since_previous=first["sample"] - previous["sample"]
                               if uninterrupted else "",
                               elapsed_ns_since_previous=first["start_ns"] - previous["start_ns"]
                               if uninterrupted else ""))
            previous = first
    for name, records in (("summary.csv", reports), ("clusters.csv", events),
                          ("recovery.csv", recovery)):
        with (args.out / name).open("w", newline="") as stream:
            columns = list(records[0]) if records else ["job", "first_sample"]
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(records)
    aggregate = []
    for key, records in grouped.items():
        low, high = repeat_ci([r["median"] for r in records])
        aggregate.append(dict(mode=key[0], row_a=key[1], row_b=key[2],
                              pause_every=key[3], pause_ns=key[4],
                              mean_repeat_median=statistics.mean(r["median"] for r in records),
                              ci95_low=low, ci95_high=high,
                              held_out_repeats=len(records)))
    (args.out / "aggregate.json").write_text(json.dumps(aggregate, indent=2))
    ids = sorted(thresholds)
    pair_labels = classify_pairs(aggregate)
    if manifest["stage"] == "pairs":
        with (args.out / "pair_classification.csv").open("w", newline="") as stream:
            columns = ["row_a", "row_b", "label", "reason", "forward_median",
                       "backward_median", "control_ci95_high"]
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(pair_labels)
        grouping = candidate_groups(ids, pair_labels)
        (args.out / "candidate_groups.json").write_text(json.dumps(grouping, indent=2))
        print("Candidate interference groups (timing only, unverified placement):")
        for group in grouping["groups"]:
            print(f"  {group['status']}: rows {group['rows']}")
        print(f"  pair labels: {grouping['label_counts']}"
              + ("" if grouping["informative"] else " -> UNINFORMATIVE/INCONCLUSIVE"))
    short = {"elevated": "E", "not_elevated": "N", "inconclusive": "?"}
    label_of = {(p["row_a"], p["row_b"]): short[p["label"]] for p in pair_labels}
    matrix = np.full((len(ids), len(ids)), np.nan)
    for result in aggregate:
        if result["mode"] == "saved_different_row" and result["pause_ns"] == 0:
            matrix[ids.index(result["row_a"]), ids.index(result["row_b"])] = result["mean_repeat_median"]
    fig, ax = plt.subplots()
    image = ax.imshow(matrix)
    ax.set_xticks(range(len(ids)), ids)
    ax.set_yticks(range(len(ids)), ids)
    for i, a in enumerate(ids):
        for j, b in enumerate(ids):
            mark = label_of.get(tuple(sorted((a, b))))
            if mark and i != j:
                ax.text(j, i, mark, ha="center", va="center", color="white")
    ax.set(xlabel="Saved row B", ylabel="Saved row A",
           title="Alternating-pair median latency (cycles); E/N/? = elevated/"
                 "not/inconclusive vs same-row controls\nSub-bank membership unverified")
    fig.colorbar(image, ax=ax)
    fig.savefig(args.out / "pair_matrix.png", bbox_inches="tight")
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for mode in ("probe_only", "saved_same_row", "saved_different_row"):
        values = sorted(s["load_cycles"] for j in jobs if j["mode"] == mode
                        and j["repeat"] != 0 for s in data[j["id"]])
        axes[0].hist(values, bins=100, histtype="step", density=True, label=mode)
        axes[1].plot(values, np.arange(1, len(values)+1)/len(values), label=mode)
    for ax in axes:
        ax.set_xlabel("Load latency (cycles)")
        ax.legend()
    axes[0].set_ylabel("Density")
    axes[1].set_ylabel("ECDF")
    fig.savefig(args.out / "distributions.png", bbox_inches="tight")
    plt.close(fig)
    example = next(j for j in jobs if j["mode"] == "saved_different_row" and j["repeat"] == 1)
    samples = data[example["id"]]
    fig, ax = plt.subplots()
    ax.plot([(s["start_ns"]-samples[0]["start_ns"])/1000 for s in samples],
            [s["load_cycles"] for s in samples], linewidth=.5)
    ax.axhline(max(thresholds[example["row_a"]], thresholds[example["row_b"]]),
               color="red", linestyle="--", label="Control-derived threshold")
    ax.set(xlabel="Elapsed globaltimer time (us)", ylabel="Latency (cycles)",
           title=f"Example pair {example['row_a']}, {example['row_b']}; not proof of RFM")
    ax.legend()
    fig.savefig(args.out / "trace.png", bbox_inches="tight")
    plt.close(fig)
    fig, ax = plt.subplots()
    for key, records in grouped.items():
        if key[0] == "saved_different_row":
            ax.scatter([key[4]]*len(records), [r["fraction_above"] for r in records],
                       label=f"{key[1:3]}, budget={key[3]}", s=12)
    ax.set(xlabel="Requested pause (ns)", ylabel="Fraction above control threshold",
           title="Pause response; not a counter-decrement measurement")
    fig.savefig(args.out / "pause_response.png", bbox_inches="tight")
    plt.close(fig)
    fig, ax = plt.subplots()
    for mode in ("probe_only", "saved_same_row", "saved_different_row"):
        selected = [event for event in events if
                    jobs[event["job"]]["mode"] == mode and
                    jobs[event["job"]]["repeat"] != 0 and
                    event["requested_loads_since_previous"] != ""]
        ax.scatter([event["elapsed_ns_since_previous"]/1000 for event in selected],
                   [event["requested_loads_since_previous"] for event in selected],
                   s=5, label=mode)
    ax.legend()
    ax.set(xlabel="Time between cluster starts (us)", ylabel="Requested loads between starts",
           title="Observed recurrence, excluding gaps crossing deliberate pauses\nNot ACT counts or MAX")
    fig.savefig(args.out / "recurrence.png", bbox_inches="tight")
    plt.close(fig)
    fig, ax = plt.subplots()
    for record in recovery:
        if record["mode"] == "saved_different_row" and record["segment"]:
            censored = record["right_censored"]
            ax.scatter(record["actual_pause_ns"],
                       record["observed_loads"] if censored else
                       record["first_exceedance_requested_loads"],
                       marker="x" if censored else "o", s=10, color="gray" if censored else "blue")
    ax.set(xlabel="Measured pause (globaltimer ns)", ylabel="Requested loads to first exceedance",
           title="After-pause re-pressure (x = no exceedance within observation)\nNo known MAX or counter reset")
    fig.savefig(args.out / "repressure.png", bbox_inches="tight")
    plt.close(fig)
    print(f"Analysis saved in {args.out}; no physical sub-bank or RFM parameters inferred.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="prepare jobs only; no CUDA execution")
    prep.add_argument("--row-set", type=Path, default=ROOT / "results/row_sets/ROW_SET_0.txt")
    prep.add_argument("--out", type=Path, default=ROOT / "results" /
                      datetime.now().strftime("row_interference_%Y%m%d_%H%M%S_%f"))
    prep.add_argument("--stage", choices=("pairs", "recovery"), default="pairs")
    prep.add_argument("--rows", nargs="+", type=int, required=True)
    prep.add_argument("--size-gib", type=int, default=6)
    prep.add_argument("--samples", type=int, default=4096)
    prep.add_argument("--repeats", type=int, default=5)
    prep.add_argument("--seed", type=int, default=42)
    prep.add_argument("--budgets", nargs="+", type=int, default=[128, 512])
    prep.add_argument("--wait-ns", nargs="+", type=int, default=[1000, 4000, 16000])
    prep.set_defaults(action=prepare)
    for name, action in (("run", run), ("analyze", analyze)):
        command = commands.add_parser(name)
        command.add_argument("out", type=Path)
        command.set_defaults(action=action)
    args = parser.parse_args()
    try:
        args.action(args)
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"row-interference: {error}\n")


if __name__ == "__main__":
    main()
