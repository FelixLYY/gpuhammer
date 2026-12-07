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
  idle_sweep.png                      (idle sweep only) spikes, median latency and load
                                      rate of the reduced set against the idle cycles added
                                      after each secondary load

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
        # Results from before the separate reduction rule used one rule everywhere.
        self.reduce_shift_percent = int(self.protocol.get("reduce_shift_percent",
                                                          self.shift_percent))
        self.trials = read_csv(directory / "trials.csv")
        self.reduction = (read_csv(directory / "reduction.csv")
                          if (directory / "reduction.csv").is_file() else [])
        self.minimal = (read_csv(directory / "minimal_set.csv")
                        if (directory / "minimal_set.csv").is_file() else [])
        cells: dict[tuple[str, int], list[dict]] = defaultdict(list)
        for trial in self.trials:
            cells[trial["series"], int(trial["n"])].append(trial)
        self.cells = cells
        idle_trials = directory / "idle_trials.csv"
        self.idle_trials = read_csv(idle_trials) if idle_trials.is_file() else []
        idle_result = directory / "idle_result.txt"
        self.idle_result = read_protocol(idle_result) if idle_result.is_file() else {}

    def votes(self, series: str, n: int) -> tuple[int, int]:
        trials = self.cells.get((series, n), [])
        return sum(int(t["triggered"]) for t in trials), len(trials)

    def ns(self, series: str) -> list[int]:
        return sorted(n for s, n in self.cells if s == series)

    def run_latencies(self, trial: dict) -> list[int]:
        return read_latencies(self.directory / "runs" / trial["run"] / "RFM_Leakage_data.txt")

    def idle_cells(self) -> dict[int, list[dict]]:
        """Reduced-set idle-sweep trials grouped by idle cycles (unloaded baseline excluded)."""
        cells: dict[int, list[dict]] = defaultdict(list)
        for trial in self.idle_trials:
            if trial["series"] == "reduced_idle":
                cells[int(trial["idle_cycles"])].append(trial)
        return dict(sorted(cells.items()))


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
    if (bank.reduce_shift_percent and bank.reduce_shift_percent != bank.shift_percent
            and bank.ns("reduced")):
        ax_median.axhline(baseline_median * bank.reduce_shift_percent / 100,
                          color=SERIES_STYLE["reduced"][1], ls="-.", lw=1,
                          label=f"reduction shift rule ({bank.reduce_shift_percent}% of baseline)")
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


def plot_idle(bank: Bank, out_png: Path) -> None:
    cells = bank.idle_cells()
    if not cells:
        return
    baseline = [t for t in bank.idle_trials if t["series"] == "baseline"]
    result = bank.idle_result
    reduced_n = result.get("reduced_n", "?")
    last, clear = result.get("last_triggering_idle", "none"), result.get("first_clear_idle", "none")
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
    panels = (("spikes", f"primary samples above {bank.threshold} cycles"),
              ("median", "median primary latency (cycles)"),
              ("cycles_per_load_per_row", "SM cycles between loads of one secondary row"))
    positive_idles = [idle for idle in cells if idle > 0]
    linthresh = max(1, min(positive_idles)) if positive_idles else 1
    for ax, (field, label) in zip(axes, panels):
        for idle, trials in cells.items():
            for trial in trials:
                triggered = int(trial["triggered"])
                ax.scatter(idle, int(trial[field]), s=22, alpha=0.7, zorder=3,
                           marker="o" if trial["phase"] == "coarse" else "D",
                           color="#c44e52" if triggered else "#55a868")
        ax.plot(list(cells), [statistics.median(int(t[field]) for t in trials)
                              for trials in cells.values()],
                color="black", lw=1, zorder=2)
        if field != "cycles_per_load_per_row" and baseline:
            ax.axhline(statistics.median(int(t[field]) for t in baseline), color="#555555",
                       ls=":", lw=1, label="unloaded baseline (median)")
        if field == "spikes":
            ax.axhline(bank.min_spikes, color="black", ls="--", lw=1,
                       label=f"spike rule ({bank.min_spikes} spikes)")
        if field == "median" and bank.reduce_shift_percent:
            ax.axhline(float(bank.protocol["baseline_median"]) * bank.reduce_shift_percent / 100,
                       color="black", ls="--", lw=1,
                       label=f"reduction shift rule ({bank.reduce_shift_percent}% of baseline)")
        if last != "none" and clear != "none":
            ax.axvspan(int(last), int(clear), color="#dd8452", alpha=0.35,
                       label=f"cutoff between {last} and {clear}")
        ax.set_xscale("symlog", linthresh=linthresh)
        ax.set_xlabel("idle SM cycles after each secondary load")
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
    axes[0].scatter([], [], color="#c44e52", label="trial triggers")
    axes[0].scatter([], [], color="#55a868", label="trial does not trigger")
    axes[0].scatter([], [], marker="D", color="#999999", label="refinement trial")
    axes[0].legend(fontsize=7)
    axes[1].legend(fontsize=7)
    axes[2].set_yscale("log")
    fig.suptitle(f"Idle sweep of the reduced set ({reduced_n} rows), bank {bank.reference}",
                 fontsize=10)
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
            lines.append(f"  reduction trigger: >= {bank.min_spikes} samples above "
                         f"{bank.threshold} cycles"
                         + (f" OR median >= {bank.reduce_shift_percent}% of baseline "
                            f"{bank.protocol['baseline_median']}"
                            if bank.reduce_shift_percent else ""))
            if votes * 4 < repeats * 3:
                lines.append("  WARNING: marginal - the reduced set triggers inconsistently, "
                             "so this size is an upper bound on borderline behaviour")
            lines.append("  rows: " + ", ".join(
                f"group_row {m['group_row']} (offset {m['offset']})" for m in bank.minimal))
        else:
            lines.append("full set triggers; no reduction data"
                         + (f" (the full set must also meet the reduction rule: median >= "
                            f"{bank.reduce_shift_percent}% of baseline, or the spike rule)"
                            if bank.reduce_shift_percent != bank.shift_percent else ""))
    else:
        lines.append(f"the full set (N={full}) did not trigger; nothing to reduce")
    lines.extend(describe_idle(bank))
    return "\n".join(lines)


def describe_idle(bank: Bank) -> list[str]:
    cells = bank.idle_cells()
    if not cells:
        return []
    result = bank.idle_result
    lines = [f"idle sweep of the reduced set ({result.get('reduced_n', '?')} rows): idle SM "
             "cycles added after every secondary load",
             f"{'idle':>9} {'votes':>7} {'spikes per repeat':<26} {'median latency':>14} "
             f"{'cycles/load/row':>16} {'SM MHz':>7}"]
    for idle, trials in cells.items():
        votes = sum(int(t["triggered"]) for t in trials)
        spikes = ",".join(t["spikes"] for t in trials)
        median = statistics.median(int(t["median"]) for t in trials)
        per_load = statistics.median(int(t["cycles_per_load_per_row"]) for t in trials)
        mhz = statistics.median(int(t["sm_mhz"]) for t in trials)
        lines.append(f"{idle:>9} {votes:>3}/{len(trials):<3} {spikes:<26} {median:>14.0f} "
                     f"{per_load:>16.0f} {mhz:>7.0f}")
    if result.get("reference_triggers") == "0":
        lines.append("the idle kernel with 0 idle cycles does not trigger: no cutoff can be found")
    elif result.get("stops_triggering") == "1":
        lines.append(f"RFM-like trigger stops between {result['last_triggering_idle']} (still "
                     f"triggers) and {result['first_clear_idle']} (does not) idle cycles per "
                     "load")
        if result.get("monotone") == "0":
            lines.append("  WARNING: a larger idle value triggers again, so this cutoff is not clean")
    else:
        lines.append(f"still triggers at the largest idle value "
                     f"({max(cells)} cycles): raise --idle-max")
    if result.get("baseline_triggers") == "1":
        lines.append("  WARNING: the unloaded baseline triggered during the idle sweep")
    lo, hi = result.get("sm_mhz_min"), result.get("sm_mhz_max")
    if lo and hi and int(hi) > 1.1 * int(lo):
        lines.append(f"  WARNING: SM clock varied {lo}..{hi} MHz during the idle sweep; "
                     "cycles are not comparable")
    return lines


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
        plot_idle(bank, out / "idle_sweep.png")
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
