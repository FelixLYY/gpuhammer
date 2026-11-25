#!/usr/bin/env python3
"""Plot and summarize the same-bank RFM set probe (same_allocation_map RFM_SET_* mode).

Reads every <result>/rfm_set_<reference>/ directory and writes, into
<result>/rfm_set_graphs/<reference>/:

  runs/<series>_n<NNNN>_rep<RR>.png   per-trial latency trace (plot_rfm.py, the same
                                      graph run_rfm.py makes); repeat 1 only unless
                                      --all-repeats
  traces.png                          one trace per (series, N): baseline, same-bank
                                      sets of growing N, the minimal reduced set, and
                                      the other-bank control
  summary.png                         spikes and median latency against N
  reduction.png                       set size through the chunked reduction

and prints a text summary (also saved as summary.txt).
"""
import argparse
import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plot_rfm import plot_rfm

SERIES_STYLE = {
    "baseline": ("baseline (no secondary)", "#555555"),
    "same_bank": ("same bank", "#c44e52"),
    "other_bank": ("other bank (control)", "#4c72b0"),
    "reduced": ("reduced set", "#55a868"),
}


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_protocol(path: Path) -> dict[str, str]:
    values = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            values[key] = value
    return values


def read_latencies(path: Path) -> list[int]:
    return [int(x) for x in path.read_text(encoding="utf-8").split()]


def majority(votes: int, repeats: int) -> bool:
    return votes * 2 > repeats


class Bank:
    """Everything the probe wrote for one bank."""

    def __init__(self, directory: Path):
        self.directory = directory
        self.protocol = read_protocol(directory / "protocol.txt")
        self.reference = self.protocol["bank_reference"]
        self.threshold = int(self.protocol["threshold_cycles"])
        self.min_spikes = int(self.protocol["min_spikes"])
        self.shift_percent = int(self.protocol.get("shift_percent", "0"))
        self.trials = read_csv(directory / "trials.csv")
        self.reduction = (read_csv(directory / "reduction.csv")
                          if (directory / "reduction.csv").is_file() else [])
        self.minimal = (read_csv(directory / "minimal_set.csv")
                        if (directory / "minimal_set.csv").is_file() else [])
        cells: dict[tuple[str, int], list[dict]] = defaultdict(list)
        for trial in self.trials:
            cells[trial["series"], int(trial["n"])].append(trial)
        self.cells = cells

    def votes(self, series: str, n: int) -> tuple[int, int]:
        trials = self.cells.get((series, n), [])
        return sum(int(t["triggered"]) for t in trials), len(trials)

    def ns(self, series: str) -> list[int]:
        return sorted(n for s, n in self.cells if s == series)

    def run_latencies(self, trial: dict) -> list[int]:
        return read_latencies(self.directory / "runs" / trial["run"] / "RFM_Leakage_data.txt")


def plot_runs(bank: Bank, out_dir: Path, all_repeats: bool) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for trial in bank.trials:
        if not all_repeats and int(trial["repeat"]) != 1:
            continue
        data = bank.directory / "runs" / trial["run"] / "RFM_Leakage_data.txt"
        label = SERIES_STYLE[trial["series"]][0]
        plot_rfm(data, out_dir / f"{trial['run']}.png",
                 f"RFM set, bank {bank.reference}: {label}, N={trial['n']} warps, "
                 f"repeat {int(trial['repeat'])}  ({trial['spikes']} samples > "
                 f"{bank.threshold})")
        count += 1
    return count


def plot_traces(bank: Bank, out_png: Path) -> None:
    panels = [("baseline", 0)]
    panels += [("same_bank", n) for n in bank.ns("same_bank")]
    panels += [("reduced", n) for n in bank.ns("reduced")]
    panels += [("other_bank", n) for n in bank.ns("other_bank")]
    columns = min(4, len(panels))
    rows = (len(panels) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(4.2 * columns, 2.6 * rows),
                             sharey=True, squeeze=False)
    top = 0
    traces = {}
    for series, n in panels:
        trial = sorted(bank.cells[series, n], key=lambda t: int(t["repeat"]))[0]
        traces[series, n] = (trial, bank.run_latencies(trial))
        top = max(top, max(traces[series, n][1]))
    for ax, (series, n) in zip(axes.flat, panels):
        trial, values = traces[series, n]
        label, color = SERIES_STYLE[series]
        ax.plot(range(len(values)), values, lw=0.5, color=color)
        ax.axhline(bank.threshold, color="black", ls=":", lw=0.8)
        votes, repeats = bank.votes(series, n)
        ax.set_title(f"{label}, N={n}\n{trial['spikes']} spikes (rep 1), "
                     f"{votes}/{repeats} repeats trigger", fontsize=8)
        ax.set_ylim(0, top * 1.05)
        ax.grid(alpha=0.3)
    for ax in list(axes.flat)[len(panels):]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("sample index")
    for ax in axes[:, 0]:
        ax.set_ylabel("latency (cycles)")
    fig.suptitle(f"Primary-load latency, bank {bank.reference} "
                 f"(dotted line = spike threshold {bank.threshold})", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


def plot_summary(bank: Bank, out_png: Path) -> None:
    series_list = [s for s in ("baseline", "same_bank", "other_bank", "reduced")
                   if bank.ns(s)]
    positions = sorted({n for s in series_list for n in bank.ns(s)})
    index = {n: i for i, n in enumerate(positions)}
    fig, (ax_spikes, ax_median) = plt.subplots(1, 2, figsize=(12, 4.5))
    for series in series_list:
        label, color = SERIES_STYLE[series]
        for ax, field in ((ax_spikes, "spikes"), (ax_median, "median")):
            xs, ys = [], []
            for n in bank.ns(series):
                for trial in bank.cells[series, n]:
                    xs.append(index[n])
                    ys.append(int(trial[field]))
            ax.scatter(xs, ys, s=14, color=color, alpha=0.5)
            medians = [(index[n], statistics.median(
                int(t[field]) for t in bank.cells[series, n])) for n in bank.ns(series)]
            ax.plot(*zip(*medians), marker="o", color=color, label=label, lw=1.4)
    ax_spikes.axhline(bank.min_spikes, color="black", ls="--", lw=1,
                      label=f"spike rule ({bank.min_spikes} spikes)")
    baseline_median = float(bank.protocol["baseline_median"])
    if bank.shift_percent:
        ax_median.axhline(baseline_median * bank.shift_percent / 100, color="black", ls="--",
                          lw=1, label=f"shift rule ({bank.shift_percent}% of baseline)")
    for ax in (ax_spikes, ax_median):
        ax.set_xticks(range(len(positions)))
        ax.set_xticklabels(positions)
        ax.set_xlabel("N: secondary rows loaded by one-thread warps")
        ax.grid(alpha=0.3)
    ax_spikes.set_ylabel(f"primary samples above {bank.threshold} cycles")
    ax_median.set_ylabel("median primary latency (cycles)")
    ax_spikes.set_title(f"Spikes vs N, bank {bank.reference}")
    ax_median.set_title("Median latency vs N")
    ax_spikes.legend(fontsize=8)
    ax_median.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


def plot_reduction(bank: Bank, out_png: Path) -> None:
    steps = [s for s in bank.reduction if int(s["executed"])]
    if not steps:
        return
    full = int(bank.protocol["full_set_n"])
    current = full
    kept_sizes = [full]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, step in enumerate(steps, start=1):
        accepted = int(step["accepted"])
        if accepted:
            current = int(step["candidate_size"])
        kept_sizes.append(current)
        ax.scatter(i, int(step["candidate_size"]), s=50,
                   color="#55a868" if accepted else "#c44e52", zorder=3)
        ax.annotate(f"{step['votes']}/{bank.protocol['repeats']}",
                    (i, int(step["candidate_size"])), textcoords="offset points",
                    xytext=(0, 7), ha="center", fontsize=7)
    ax.step(range(len(kept_sizes)), kept_sizes, where="post", color="black", lw=1)
    ax.scatter([], [], color="#55a868", label="candidate still triggers: removal kept")
    ax.scatter([], [], color="#c44e52", label="candidate stops triggering: rows kept")
    ax.set_xlabel("reduction test")
    ax.set_ylabel("rows in the set")
    ax.set_title(f"Reduction of the full set, bank {bank.reference} "
                 f"(labels: repeats that triggered)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


def describe(bank: Bank) -> str:
    lines = [f"=== bank {bank.reference}: primary offset {bank.protocol['primary_offset']}, "
             f"trigger = (>= {bank.min_spikes} samples above {bank.threshold} cycles"
             + (f" OR median >= {bank.shift_percent}% of baseline {bank.protocol['baseline_median']}"
                if bank.shift_percent else "")
             + f") in a strict majority of {bank.protocol['repeats']} repeats ==="]
    lo, hi = bank.protocol.get("sm_mhz_min"), bank.protocol.get("sm_mhz_max")
    if lo and hi:
        unstable = int(hi) > 1.1 * int(lo)
        lines.append(f"SM clock over all trials: {lo}..{hi} MHz"
                     + ("  <-- WARNING: varies >10%; cycle counts are not comparable across "
                        "trials (idle gaps let the GPU downclock)" if unstable else " (stable)"))
    lines.append(f"{'series':<11} {'N':>4} {'votes':>7} {'spikes per repeat':<26} "
                 f"{'median latency':>14}")
    for series in ("baseline", "same_bank", "other_bank", "reduced"):
        for n in bank.ns(series):
            votes, repeats = bank.votes(series, n)
            trials = bank.cells[series, n]
            spikes = ",".join(t["spikes"] for t in trials)
            median = statistics.median(int(t["median"]) for t in trials)
            lines.append(f"{series:<11} {n:>4} {votes:>3}/{repeats:<3} {spikes:<26} "
                         f"{median:>14.0f}")
    control = [(n, bank.votes("other_bank", n)) for n in bank.ns("other_bank")]
    if control:
        hits = sum(1 for _, (v, r) in control if majority(v, r))
        lines.append(f"control (rows of another bank): {hits}/{len(control)} N values "
                     f"trigger" + ("" if hits == 0 else "  <-- NOT bank specific"))
    full = int(bank.protocol["full_set_n"])
    if majority(*bank.votes("same_bank", full)):
        reduced = bank.ns("reduced")
        if reduced:
            n = reduced[0]
            votes, repeats = bank.votes("reduced", n)
            needed = sum(int(m["needed"]) for m in bank.minimal)
            lines.append(f"minimal set: {full} rows -> {n} rows (confirmed {votes}/{repeats}; "
                         f"{needed}/{len(bank.minimal)} members needed on retest)")
            if votes * 4 < repeats * 3:
                lines.append("  WARNING: marginal - the reduced set triggers inconsistently, "
                             "so this size is an upper bound on borderline behaviour")
            lines.append("  rows: " + ", ".join(
                f"group_row {m['group_row']} (offset {m['offset']})" for m in bank.minimal))
        else:
            lines.append("full set triggers; no reduction data")
    else:
        lines.append(f"the full set (N={full}) did not trigger; nothing to reduce")
    return "\n".join(lines)


def process(result_dir: Path, all_repeats: bool, per_run: bool = True) -> str:
    banks = sorted(p for p in result_dir.glob("rfm_set_*") if (p / "trials.csv").is_file())
    if not banks:
        raise SystemExit(f"No rfm_set_* results under {result_dir}")
    graphs = result_dir / "rfm_set_graphs"
    report = []
    for directory in banks:
        bank = Bank(directory)
        out = graphs / bank.reference
        out.mkdir(parents=True, exist_ok=True)
        if per_run:
            plot_runs(bank, out / "runs", all_repeats)
        plot_traces(bank, out / "traces.png")
        plot_summary(bank, out / "summary.png")
        plot_reduction(bank, out / "reduction.png")
        report.append(describe(bank))
    text = "\n\n".join(report)
    (result_dir / "rfm_set_summary.txt").write_text(text + "\n", encoding="utf-8")
    return text


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("result_dir", type=Path,
                        help="same_allocation_map output directory (holds rfm_set_*)")
    parser.add_argument("--all-repeats", action="store_true",
                        help="per-trial graphs for every repeat, not just repeat 1")
    parser.add_argument("--no-per-run", action="store_true",
                        help="skip the per-trial graphs")
    args = parser.parse_args()
    print(process(args.result_dir, args.all_repeats, not args.no_per_run))
    print(f"\nGraphs: {args.result_dir / 'rfm_set_graphs'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
