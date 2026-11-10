#!/usr/bin/env python3
"""Analyze concurrent pairs; never infer physical sub-banks or hidden counters."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from run_row_interference import (
    candidate_groups, classify_pairs, repeat_ci, summary,
)


def read_jobs(path):
    jobs = defaultdict(list)
    with path.open() as stream:
        for raw in csv.DictReader(stream):
            job = int(raw["job"])
            record = {k: (v if k == "mode" else int(v)) for k, v in raw.items()}
            if record["mode"] not in ("probe_only", "same_row", "different_row"):
                raise ValueError("unknown mode")
            if ((record["mode"] == "different_row") == (record["row_a"] == record["row_b"])
                    or record["row_a"] < 0 or record["row_b"] < 0
                    or record["start_ns"] < 0 or record["end_ns"] < record["start_ns"]
                    or record["load_cycles"] < 0):
                raise ValueError("invalid row relationship or sample timing")
            jobs[job].append(record)
    if not jobs:
        raise ValueError("empty raw data")
    lengths = set()
    for records in jobs.values():
        lengths.add(len(records))
        if [r["sample"] for r in records] != list(range(len(records))):
            raise ValueError("unordered or duplicate samples")
        for r in records:
            if any(r[k] != records[0][k] for k in ("repeat", "mode", "row_a", "row_b")):
                raise ValueError("inconsistent job metadata")
        if any(b["start_ns"] < a["end_ns"] for a, b in zip(records, records[1:])):
            raise ValueError("nonmonotonic probe trace")
    if len(lengths) != 1 or min(lengths) < 2:
        raise ValueError("incomplete jobs; raw data preserved")
    if sorted(jobs) != list(range(len(jobs))):
        raise ValueError("missing or nonsequential job IDs")
    conditions = defaultdict(list)
    for records in jobs.values():
        first = records[0]
        conditions[(first["mode"], first["row_a"], first["row_b"])].append(first["repeat"])
    repeats = sorted(next(iter(conditions.values())))
    if (repeats != list(range(len(repeats))) or len(repeats) < 3
            or any(sorted(values) != repeats for values in conditions.values())):
        raise ValueError("missing or duplicate condition repeats; raw data preserved")
    return jobs


def read_protocol(directory, jobs):
    path = directory / "protocol.txt"
    protocol = dict(line.split("=", 1) for line in path.read_text().splitlines()) if path.exists() else {}
    name = protocol.get("protocol", "two_warps_one_block_barrier_per_pair")
    if name not in ("two_warps_one_block_barrier_per_pair", "two_warps_one_block_sustained", "rfm_leakage_two_blocks"):
        raise ValueError(f"unknown protocol: {name}")
    if "samples" in protocol and any(len(records) != int(protocol["samples"]) for records in jobs.values()):
        raise ValueError("sample count differs from protocol")
    if "repeats" in protocol and len({records[0]["repeat"] for records in jobs.values()}) != int(protocol["repeats"]):
        raise ValueError("repeat count differs from protocol")
    if "rows" in protocol and len({records[0]["row_a"] for records in jobs.values()}) != int(protocol["rows"]):
        raise ValueError("row count differs from protocol")
    if name != "two_warps_one_block_sustained":
        return name, {}
    max_ns = int(protocol["max_trial_ns"])
    if not 100000 <= max_ns <= 100000000:
        raise ValueError("invalid sustained deadline")
    trials = {}
    with (directory / "trials.csv").open() as stream:
        for raw in csv.DictReader(stream):
            trial = {k: (v if k == "mode" else int(v)) for k, v in raw.items()}
            job = trial["job"]
            if job in trials or job not in jobs:
                raise ValueError("duplicate or unknown trial")
            records = jobs[job]
            first, last = records[0], records[-1]
            if (any(trial[k] != first[k] for k in ("repeat", "mode", "row_a", "row_b"))
                    or trial["timed_out"] != 0
                    or trial["requested_samples"] != len(records)
                    or trial["observed_samples"] != len(records)
                    or not trial["begin_ns"] <= first["start_ns"] <= last["end_ns"] <= trial["probe_end_ns"]
                    or not 0 < trial["probe_end_ns"] - trial["begin_ns"] < max_ns
                    or trial["pressure_begin_ns"] > first["start_ns"]
                    or trial["pressure_end_ns"] < last["end_ns"]
                    or trial["pressure_end_ns"] <= trial["pressure_begin_ns"]
                    or (trial["mode"] != "probe_only" and trial["pressure_loads"] <= 0)
                    or (trial["mode"] == "probe_only" and trial["pressure_loads"] != 0)):
                raise ValueError("incomplete sustained trial or insufficient pressure coverage; raw data preserved")
            trials[job] = trial
    if trials.keys() != jobs.keys():
        raise ValueError("missing sustained trials")
    return name, trials


def analyze(directory):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    jobs = read_jobs(directory / "samples.csv")
    protocol, trials = read_protocol(directory, jobs)
    present_modes = {records[0]["mode"] for records in jobs.values()}
    control_mode = "same_row" if "same_row" in present_modes else "probe_only"
    thresholds = {}
    for records in jobs.values():
        first = records[0]
        if first["mode"] == control_mode and first["repeat"] == 0:
            stats = summary([r["load_cycles"] for r in records])
            thresholds[first["row_a"]] = max(stats["median"] + 6 * stats["mad"],
                                             1.5 * stats["median"])
    ids = sorted({records[0]["row_a"] for records in jobs.values()})
    if set(thresholds) != set(ids):
        raise ValueError(f"missing training {control_mode} controls")
    grouped = defaultdict(list)
    summaries = []
    aliases = dict(probe_only="probe_only", same_row="saved_same_row",
                   different_row="saved_different_row")
    for job, records in jobs.items():
        first = records[0]
        stats = summary([r["load_cycles"] for r in records])
        stats["exceedance_fraction"] = sum(
            r["load_cycles"] > thresholds[first["row_a"]] for r in records) / len(records)
        if trials:
            trial = trials[job]
            stats["pressure_loads"] = trial["pressure_loads"]
            stats["pressure_requests_per_us"] = (
                trial["pressure_loads"] * 1000 /
                (trial["pressure_end_ns"] - trial["pressure_begin_ns"]))
        summaries.append(dict(job=job, repeat=first["repeat"], mode=first["mode"],
                              row_a=first["row_a"], row_b=first["row_b"], **stats))
        if first["repeat"] > 0:
            grouped[(aliases[first["mode"]], first["row_a"], first["row_b"])].append(stats["median"])
    aggregates = []
    for (mode, a, b), values in grouped.items():
        low, high = repeat_ci(values)
        aggregates.append(dict(mode=mode, row_a=a, row_b=b, pause_every=0,
                               pause_ns=0, mean_repeat_median=sum(values)/len(values),
                               ci95_low=low, ci95_high=high, held_out_repeats=len(values)))
    diag_modes = ("probe_only", "saved_same_row") if control_mode == "same_row" else ("probe_only",)
    expected = {(mode, a, b) for a in ids for b in ids
                for mode in (diag_modes if a == b else ("saved_different_row",))}
    if set(grouped) != expected or any(len(v) < 2 for v in grouped.values()):
        raise ValueError("missing conditions or held-out repeats")
    labels = classify_pairs(aggregates)
    groups = candidate_groups(ids, labels)
    groups["limitation"] = ("Elevated concurrent latency can reflect ordinary row-buffer "
                            "contention, SM scheduling, cache/interconnect or controller queues; "
                            "not a physical sub-bank partition or evidence of RFM.")
    groups["protocol"] = protocol
    for name, value in (("candidate_groups.json", groups), ("aggregate.json", aggregates),
                        ("pair_classification.json", labels)):
        (directory / name).write_text(json.dumps(value, indent=2))
    with (directory / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    (directory / "event_thresholds.json").write_text(json.dumps({
        "source": f"{control_mode} repeat 0; max(median+6*MAD, 1.5*median)",
        "unit": "clock cycles", "thresholds_by_probe_row": thresholds,
        "interpretation": "Control-relative exceedances, not identified RFM events",
    }, indent=2))
    matrix = np.full((len(ids), len(ids)), np.nan)
    for row in aggregates:
        if row["mode"] == "saved_different_row":
            matrix[ids.index(row["row_a"]), ids.index(row["row_b"])] = row["mean_repeat_median"]
    fig, ax = plt.subplots()
    image = ax.imshow(matrix)
    ax.set_xticks(range(len(ids)), ids)
    ax.set_yticks(range(len(ids)), ids)
    ax.set(xlabel="Stressor candidate row", ylabel="Probe candidate row",
           title="Concurrent pair latency (cycles)\nNot verified sub-banks")
    fig.colorbar(image, ax=ax)
    fig.savefig(directory / "pair_matrix.png", bbox_inches="tight")
    plt.close(fig)
    held_out = {(r["mode"], r["row_a"], r["row_b"], r["repeat"]): r
                for r in summaries if r["repeat"] > 0}
    repeat_ids = sorted({r["repeat"] for r in summaries if r["repeat"] > 0})
    contrast = np.full_like(matrix, np.nan)
    tail = np.full_like(matrix, np.nan)
    annotations = {(p["row_a"], p["row_b"]): p["label"] for p in labels}
    contrasts = []
    for a in ids:
        for b in ids:
            mode = control_mode if a == b else "different_row"
            differences = [held_out[(mode, a, b, r)]["median"] -
                           held_out[(control_mode, a, a, r)]["median"] for r in repeat_ids]
            low, high = repeat_ci(differences)
            mean = sum(differences) / len(differences)
            contrasts.append(dict(row_a=a, row_b=b, mean_delta_cycles=mean,
                                  ci95_low=low, ci95_high=high))
            contrast[ids.index(a), ids.index(b)] = mean
            tail[ids.index(a), ids.index(b)] = sum(
                held_out[(mode, a, b, r)]["p99"] for r in repeat_ids) / len(repeat_ids)
    with (directory / "contrasts.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(contrasts[0]))
        writer.writeheader()
        writer.writerows(contrasts)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    limit = max(1, float(np.nanmax(np.abs(contrast))))
    for ax, data, title in zip(axes, (contrast, tail),
                              (f"Median difference from matched {control_mode} control (cycles)",
                               f"Mean repeat p99 (cycles); diagonal = {control_mode} control")):
        image = ax.imshow(data, cmap="coolwarm" if ax == axes[0] else "viridis",
                          **(dict(vmin=-limit, vmax=limit) if ax == axes[0] else {}))
        ax.set_xticks(range(len(ids)), ids)
        ax.set_yticks(range(len(ids)), ids)
        ax.set(xlabel="Stressor candidate row", ylabel="Probe candidate row", title=title)
        fig.colorbar(image, ax=ax)
    if len(ids) <= 16:
        for i, a in enumerate(ids):
            for j, b in enumerate(ids):
                label = "C" if a == b else {"elevated": "E", "not_elevated": "N",
                                            "inconclusive": "?"}[annotations[tuple(sorted((a, b)))]]
                axes[0].text(j, i, label, ha="center", va="center",
                             bbox=dict(facecolor="white", alpha=.7, edgecolor="none"))
    fig.suptitle("Timing contrasts, not physical sub-banks; E/N/? = median-CI classification")
    fig.tight_layout()
    fig.savefig(directory / "pair_contrasts.png", bbox_inches="tight")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(12, 5))
    for i, row in enumerate(aggregates):
        mode = {"probe_only": "probe_only", "saved_same_row": "same_row",
                "saved_different_row": "different_row"}[row["mode"]]
        values = [held_out[(mode, row["row_a"], row["row_b"], r)]["exceedance_fraction"]
                  for r in repeat_ids]
        low, high = repeat_ci(values)
        mean = sum(values) / len(values)
        ax.errorbar(i, mean, yerr=[[max(0, mean-low)], [max(0, high-mean)]], fmt="o")
    ax.set_xticks(range(len(aggregates)),
                  [f"{r['mode'].replace('saved_', '')} {r['row_a']}:{r['row_b']}"
                   for r in aggregates], rotation=90)
    ax.set(ylabel=f"Fraction above frozen {control_mode} control threshold",
           title="Held-out exceedances with 95% repeat-bootstrap intervals; not RFM events",
           ylim=(-.02, 1.02))
    fig.savefig(directory / "tail_exceedances.png", bbox_inches="tight")
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for mode in [m for m in aliases if m in present_modes]:
        values = sorted(r["load_cycles"] for records in jobs.values()
                        for r in records if r["mode"] == mode and r["repeat"] > 0)
        axes[0].hist(values, bins=100, histtype="step", density=True, label=mode)
        axes[1].plot(values, np.arange(1, len(values)+1)/len(values), label=mode)
    for ax in axes:
        ax.set_xlabel("Probe latency (cycles)")
        ax.legend()
    axes[0].set_ylabel("Density")
    axes[1].set_ylabel("ECDF")
    fig.savefig(directory / "distributions.png", bbox_inches="tight")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(12, 5))
    for i, row in enumerate(aggregates):
        ax.errorbar(i, row["mean_repeat_median"],
                    yerr=[[row["mean_repeat_median"]-row["ci95_low"]],
                          [row["ci95_high"]-row["mean_repeat_median"]]], fmt="o")
    ax.set_xticks(range(len(aggregates)),
                  [f"{r['mode'].replace('saved_', '')} {r['row_a']}:{r['row_b']}"
                   for r in aggregates], rotation=90)
    ax.set(ylabel="Mean repeat median (cycles)", title="95% repeat-bootstrap intervals; one allocation")
    fig.savefig(directory / "repeat_intervals.png", bbox_inches="tight")
    plt.close(fig)
    fig, ax = plt.subplots()
    example = next(r for r in jobs.values()
                   if r[0]["mode"] == "different_row" and r[0]["repeat"] == 1)
    ax.plot([(r["start_ns"]-example[0]["start_ns"])/1000 for r in example],
            [r["load_cycles"] for r in example], linewidth=.5)
    ax.set(xlabel="Elapsed globaltimer time (us)", ylabel="Probe latency (cycles)",
           title="Concurrent different-row example; not proof of RFM")
    fig.savefig(directory / "trace.png", bbox_inches="tight")
    plt.close(fig)
    print(json.dumps(groups, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    analyze(parser.parse_args().directory)
