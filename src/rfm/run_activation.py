#!/usr/bin/env python3
"""Drive the RFM activation-burst experiment end to end.

Pipeline (mirrors the four requested steps):

  1. Run the RFM_leakage sweep over a range of secondary cache-block indices to
     find which addresses interfere with the primary address -- i.e. which ones
     live in the same DRAM sub-bank. Same-sub-bank secondaries cause sparse
     multi-thousand-cycle spikes in the primary load latency, so by default a
     secondary is classified by how many primary samples exceed a threshold.

  2. Treat those classified indices as the unique row addresses inside the
     primary's sub-bank. (Alternatively, supply them directly with
     --subbank-rows, or read them from a same_allocation_map result with
     --subbank-rows-from.)

  3. For each requested activation count N, launch RFM_activation: N warps, one
     thread each, every warp activating one unique sub-bank row, then one warp
     times a primary-address load after all activations. That latency reveals
     whether the burst tripped an RFM refresh.

  4. Sweep N and plot primary-load latency vs. number of activations.

Writes summary.csv in the output directory, with one row per sweep or
activation repeat. Columns match run_rfm.py, plus stage, num_activations,
and latency_cycles. Paths are relative to the output directory; blank graph
fields indicate runs without a plot. Sweep rows survive early termination
when no candidates are found.
"""
from __future__ import annotations

import argparse
import csv
import statistics
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


SUMMARY_FIELDS = [
    "primary", "secondary", "secondary_loads", "repeat", "returncode", "status",
    "samples", "data", "graph", "timestamps", "stdout", "stderr", "error",
    "stage", "num_activations", "latency_cycles",
    "spikes", "primary_smid", "secondary_smid",
]


def read_smids(path: Path) -> tuple[str, str]:
    """Return the (primary, secondary) SM IDs from an RFM_access_timestamps.csv."""
    found: dict[str, str] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            found.setdefault(row["role"], row["smid"])
            if len(found) == 2:
                break
    return found.get("primary", ""), found.get("secondary", "")


def append_summary(output_dir: Path, records: list[dict]) -> None:
    with (output_dir / "summary.csv").open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
        for record in records:
            writer.writerow(record)
            handle.flush()


def run_logged(cmd: list[str], output_dir: Path, stage: str) -> int:
    stdout = output_dir / f"{stage}_stdout.txt"
    stderr = output_dir / f"{stage}_stderr.txt"
    with stdout.open("w", encoding="utf-8") as log, stderr.open("w", encoding="utf-8") as errors:
        try:
            result = subprocess.run(cmd, check=False, stdout=log, stderr=errors, text=True)
        except OSError as error:
            errors.write(f"Could not launch {stage}: {error}\n")
            print(f"Could not launch {stage}: {error}", file=sys.stderr)
            return -1
    if result.returncode:
        print(f"{stage} exited with status {result.returncode}; see {stderr}.",
              file=sys.stderr)
    return result.returncode


def summarize_sweep(args, output_dir: Path, returncode: int) -> list[dict]:
    progress = {}
    for line in (output_dir / "sweep_stdout.txt").read_text(encoding="utf-8").splitlines():
        parts = line.split("\t", 4)
        if len(parts) != 5:
            raise ValueError(f"Invalid sweep progress: {line!r}")
        secondary, loads, repeat, code = map(int, parts[:4])
        progress[secondary, loads, repeat] = code, parts[4]
    records = []
    for secondary in range(args.secondary_start, args.secondary_end + 1):
        for repeat in range(1, args.sweep_repeats + 1):
            name = (f"primary_{args.primary:05d}_secondary_{secondary:05d}"
                    f"_loads_{args.sweep_loads:05d}_repeat_{repeat:02d}")
            directory = output_dir / "sweep" / name
            data = directory / "RFM_Leakage_data.txt"
            code, error = progress.get(
                (secondary, args.sweep_loads, repeat),
                (returncode or -1, "Sweep did not report this run."),
            )
            errors = [error] if error else []
            if code:
                errors.append(f"Experiment exited with status {code}.")
            samples = None
            spikes = None
            if data.is_file():
                try:
                    values = read_latency_samples(data)
                    samples = len(values)
                    spikes = sum(1 for v in values if v > args.spike_threshold)
                    if samples != args.time_elements:
                        errors.append(
                            f"Expected {args.time_elements} latency samples, found {samples}.")
                except (OSError, ValueError) as error:
                    errors.append(f"Cannot read latency data: {error}")
            else:
                errors.append("Experiment did not produce RFM_Leakage_data.txt.")
            timestamps = directory / "RFM_access_timestamps.csv"
            primary_smid = secondary_smid = ""
            if args.log_timestamps:
                if timestamps.is_file():
                    try:
                        primary_smid, secondary_smid = read_smids(timestamps)
                    except (OSError, KeyError, csv.Error) as error:
                        errors.append(f"Cannot read access timestamps: {error}")
                else:
                    errors.append("Experiment did not produce RFM_access_timestamps.csv.")
            records.append({
                "stage": "sweep", "primary": args.primary, "secondary": secondary,
                "secondary_loads": args.sweep_loads, "repeat": repeat,
                "returncode": code, "status": "failed" if errors else "ok",
                "samples": samples, "spikes": spikes,
                "primary_smid": primary_smid, "secondary_smid": secondary_smid,
                "data": str(data.relative_to(output_dir)) if data.is_file() else "",
                "timestamps": str(timestamps.relative_to(output_dir))
                              if timestamps.is_file() else "",
                "stdout": str((directory / "stdout.txt").relative_to(output_dir))
                          if (directory / "stdout.txt").is_file() else "sweep_stdout.txt",
                "stderr": str((directory / "stderr.txt").relative_to(output_dir))
                          if (directory / "stderr.txt").is_file() else "sweep_stderr.txt",
                "error": " ".join(errors),
            })
    return records


def summarize_activations(
    output_dir: Path, primary: int, counts: list[int], repeats: int, returncode: int,
) -> bool:
    data = output_dir / "activation_latency.csv"
    samples = {}
    if data.is_file():
        with data.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                count, repeat = int(row["num_activations"]), int(row["repeat"])
                key = count, repeat
                latency = int(row["latency_cycles"])
                if (int(row["primary"]) != primary or count not in counts or
                        not 1 <= repeat <= repeats or latency < 0 or key in samples):
                    raise ValueError(f"Invalid or duplicate activation sample: {row}")
                samples[key] = latency
    records = []
    for count in counts:
        for repeat in range(1, repeats + 1):
            latency = samples.get((count, repeat))
            errors = []
            if returncode:
                errors.append(f"Activation burst exited with status {returncode}.")
            if latency is None:
                errors.append("Experiment did not produce this latency sample.")
            records.append({
                "stage": "activation", "primary": primary, "num_activations": count,
                "repeat": repeat, "returncode": returncode,
                "status": "failed" if errors else "ok", "samples": int(latency is not None),
                "latency_cycles": latency,
                "data": data.name if data.is_file() else "",
                "stdout": "activation_stdout.txt", "stderr": "activation_stderr.txt",
                "error": " ".join(errors),
            })
    append_summary(output_dir, records)
    failed = any(record["status"] == "failed" for record in records)
    if failed:
        print("Activation runs failed or are incomplete; see summary.csv.", file=sys.stderr)
    return failed


def update_summary_graphs(output_dir: Path, graphs: dict[tuple, Path]) -> None:
    path = output_dir / "summary.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        records = list(csv.DictReader(handle))
    for record in records:
        key = (record["stage"], record["secondary"], record["repeat"])
        graph = graphs.get(key)
        if graph is not None:
            record["graph"] = str(graph.relative_to(output_dir))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(records)


# ---------------------------------------------------------------------------
# Step 1 / 2: sub-bank discovery from the sweep output
# ---------------------------------------------------------------------------
def read_latency_samples(path: Path) -> list[int]:
    """Read one RFM_Leakage_data.txt (one integer latency per line)."""
    with path.open(encoding="utf-8") as handle:
        return [int(line) for line in handle if line.strip()]


def run_metric(values: list[int], metric: str, spike_threshold: float = 1500) -> float:
    """Collapse a run's latency samples to a single comparable number.

    ``spikes`` counts samples above ``spike_threshold``: RFM stalls show up as
    a few sparse multi-thousand-cycle spikes, which percentiles hide.
    """
    if not values:
        raise ValueError("empty latency sample set")
    if metric == "spikes":
        return float(sum(1 for v in values if v > spike_threshold))
    if metric == "median":
        return float(statistics.median(values))
    if metric == "mean":
        return float(statistics.fmean(values))
    if metric == "max":
        return float(max(values))
    if metric.startswith("p"):
        q = float(metric[1:])
        if not 0 < q < 100:
            raise ValueError(f"percentile out of range: {metric}")
        ordered = sorted(values)
        rank = min(len(ordered) - 1, int(round(q / 100.0 * (len(ordered) - 1))))
        return float(ordered[rank])
    raise ValueError(f"unknown metric: {metric}")


def sweep_run_dirs(sweep_dir: Path, primary: int, loads: int) -> dict[int, list[Path]]:
    """Map each secondary index to its sweep run directories (one per repeat)."""
    runs: dict[int, list[Path]] = {}
    pattern = f"primary_{primary:05d}_secondary_*_loads_{loads:05d}_repeat_*"
    for run_dir in sorted(sweep_dir.glob(pattern)):
        if (run_dir / "RFM_Leakage_data.txt").is_file():
            secondary = int(run_dir.name.split("_secondary_")[1][:5])
            runs.setdefault(secondary, []).append(run_dir)
    return runs


def collect_secondary_metrics(
    sweep_dir: Path, primary: int, loads: int, metric: str,
    spike_threshold: float = 1500,
) -> dict[int, float]:
    """Map each secondary index to its latency metric (median across repeats)."""
    return {
        sec: statistics.median(
            run_metric(read_latency_samples(d / "RFM_Leakage_data.txt"), metric,
                       spike_threshold)
            for d in dirs
        )
        for sec, dirs in sweep_run_dirs(sweep_dir, primary, loads).items()
    }


def plot_subbank_latencies(
    sweep_dir: Path, primary: int, loads: int, rows: list[int], graphs_dir: Path
) -> list[Path]:
    """Plot the primary-address latency trace of every sweep run whose
    secondary was classified as same-sub-bank."""
    from plot_rfm import plot_rfm

    graphs_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    runs = sweep_run_dirs(sweep_dir, primary, loads)
    for secondary in rows:
        for run_dir in runs.get(secondary, []):
            png = graphs_dir / f"{run_dir.name}.png"
            plot_rfm(
                run_dir / "RFM_Leakage_data.txt", png,
                f"Primary {primary} latency, same-sub-bank secondary {secondary} "
                f"({loads} loads, repeat {int(run_dir.name.rsplit('_', 1)[-1])})",
            )
            written.append(png)
    return written


def plot_subbank_overview(
    metrics: dict[int, float], rows: list[int], cutoff: float, metric: str,
    primary: int, out_png: Path,
) -> None:
    """Bar chart of each secondary's primary-latency metric vs. the cutoff."""
    secondaries = sorted(metrics)
    selected = set(rows)
    fig, ax = plt.subplots(figsize=(max(8, len(secondaries) * 0.15), 4.5))
    ax.bar(
        secondaries, [metrics[s] for s in secondaries],
        color=["#c44e52" if s in selected else "#4c72b0" for s in secondaries],
    )
    ax.axhline(cutoff, color="black", ls="--", lw=1, label=f"cutoff ({cutoff:.0f})")
    ax.bar([], [], color="#c44e52", label="same sub-bank")
    ax.bar([], [], color="#4c72b0", label="other")
    ax.set_xlabel("secondary cache-block index")
    ax.set_ylabel("primary samples above spike threshold" if metric == "spikes"
                  else f"primary-load latency {metric} (cycles)")
    ax.set_title(f"Sub-bank classification for primary {primary}")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


def classify_subbank(
    metrics: dict[int, float], threshold: float | None, factor: float
) -> tuple[list[int], float]:
    """Return the sub-bank row indices and the cutoff used to pick them.

    If ``threshold`` is given it is an absolute latency cutoff; otherwise the
    cutoff is ``factor`` times the lowest observed metric (the non-interfering
    baseline).
    """
    if not metrics:
        return [], 0.0
    baseline = min(metrics.values())
    cutoff = threshold if threshold is not None else baseline * factor
    rows = sorted(sec for sec, value in metrics.items() if value >= cutoff)
    return rows, cutoff


def read_rows_from_file(path: Path) -> list[int]:
    """Read sub-bank row indices from a plain list or a CSV column.

    Accepts one integer per line, or a CSV whose first integer-valued column
    holds the row index (e.g. a same_allocation_map-derived export).
    """
    rows: list[int] = []
    text = path.read_text(encoding="utf-8").splitlines()
    for line in text:
        line = line.strip()
        if not line or line.lstrip("-").lstrip().startswith("#"):
            continue
        token = line.split(",")[0].strip()
        try:
            rows.append(int(token))
        except ValueError:
            continue  # header or non-numeric line
    return sorted(dict.fromkeys(rows))


# ---------------------------------------------------------------------------
# Step 4: aggregate + plot activation-burst results
# ---------------------------------------------------------------------------
def aggregate_activation_csv(path: Path) -> dict[int, list[int]]:
    """Map num_activations -> list of primary-load latencies across repeats."""
    by_count: dict[int, list[int]] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            by_count.setdefault(int(row["num_activations"]), []).append(
                int(row["latency_cycles"])
            )
    return by_count


def plot_activation(by_count: dict[int, list[int]], out_png: Path, title: str) -> None:
    counts = sorted(by_count)
    medians = [statistics.median(by_count[c]) for c in counts]
    lows = [min(by_count[c]) for c in counts]
    highs = [max(by_count[c]) for c in counts]
    yerr_low = [m - lo for m, lo in zip(medians, lows)]
    yerr_high = [hi - m for m, hi in zip(medians, highs)]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.errorbar(
        counts, medians, yerr=[yerr_low, yerr_high], marker="o", capsize=3,
        color="#c44e52", ecolor="#999999", lw=1.5, label="median (min-max range)",
    )
    ax.set_xlabel("number of sub-bank row activations")
    ax.set_ylabel("primary-load latency (SM clock cycles)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def address_index(value: str) -> int:
    index = int(value)
    if not 0 <= index <= 16383:
        raise argparse.ArgumentTypeError("Address index must be between 0 and 16383.")
    return index


def positive_integer(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Value must be at least 1.")
    return number


def default_activation_counts(num_rows: int) -> list[int]:
    counts: list[int] = []
    value = 1
    while value < num_rows:
        counts.append(value)
        value *= 2
    if num_rows >= 1 and (not counts or counts[-1] != num_rows):
        counts.append(num_rows)
    return counts


def print_sm_diagnostic(records: list[dict], min_spikes: float) -> None:
    """Show whether spiking runs correlate with where the two blocks ran.

    If the primary and secondary blocks share an SM, the secondary's burst of
    loads can queue the primary's load without any DRAM sub-bank involvement.
    """
    from collections import Counter

    flagged = [r for r in records if r["spikes"] is not None and r["spikes"] >= min_spikes]
    quiet = [r for r in records if r["spikes"] == 0]
    print(f"[step 1] SM check: {len(flagged)} spiking runs, {len(quiet)} spike-free runs")
    for label, group in (("spiking", flagged), ("spike-free", quiet)):
        pairs = Counter((r["primary_smid"], r["secondary_smid"]) for r in group)
        shared = sum(count for (p, s), count in pairs.items() if p == s)
        print(f"  {label}: {shared}/{len(group)} runs had primary and secondary on the same SM; "
              f"(primary_smid, secondary_smid) -> runs: {dict(pairs.most_common(8))}")


def run_sweep(args, sweep_dir: Path) -> dict[int, float]:
    sweep_dir.mkdir(parents=True, exist_ok=False)
    cmd = [
        str(args.sweep_executable), str(args.primary), str(args.secondary_start),
        str(args.secondary_end), str(args.sweep_repeats), str(args.sweep_loads),
        str(sweep_dir), "--time-elements", str(args.time_elements),
    ]
    if args.sweep_pause_ms:
        cmd += ["--pause-ms", str(args.sweep_pause_ms)]
    if args.log_timestamps:
        cmd.append("--log-timestamps")
    print(f"[step 1] running sweep: {' '.join(cmd)}", flush=True)
    code = run_logged(cmd, sweep_dir.parent, "sweep")
    records = summarize_sweep(args, sweep_dir.parent, code)
    append_summary(sweep_dir.parent, records)
    if args.log_timestamps:
        print_sm_diagnostic(records, args.min_spikes)
    if code or any(record["status"] == "failed" for record in records):
        raise RuntimeError("Sweep failed or is incomplete; see summary.csv.")
    return collect_secondary_metrics(sweep_dir, args.primary, args.sweep_loads, args.metric,
                                     args.spike_threshold)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--primary", type=address_index, default=0)
    # Step 1 (sweep) options.
    parser.add_argument("--secondary-start", type=address_index, default=1)
    parser.add_argument("--secondary-end", type=address_index, default=64)
    parser.add_argument("--sweep-repeats", type=positive_integer, default=3)
    parser.add_argument("--sweep-loads", type=positive_integer, default=1000)
    parser.add_argument("--time-elements", type=positive_integer, default=1000,
                        help="Primary-address latency samples recorded per sweep run. "
                             "--min-spikes counts spikes per run, so scale it with this.")
    parser.add_argument("--sweep-pause-ms", type=int, default=0,
                        help="Idle gap after each sweep run. run_rfm.py leaves ~100-300 ms "
                             "between runs while it plots; back-to-back runs here may not "
                             "reproduce the same behaviour.")
    parser.add_argument("--log-timestamps", action="store_true",
                        help="Also log the SM IDs of the primary and secondary blocks "
                             "(recorded in summary.csv) and report whether spiking runs "
                             "share an SM. Uses the RFM_PrimaryTiming kernel variant.")
    parser.add_argument("--metric", default="spikes",
                        help="Per-run metric for sub-bank detection: spikes "
                             "(count of samples above --spike-threshold), "
                             "median, mean, max, or pNN like p95.")
    parser.add_argument("--spike-threshold", type=float, default=1500,
                        help="Latency (cycles) above which a primary sample is an "
                             "RFM spike (used by --metric spikes).")
    parser.add_argument("--min-spikes", type=float, default=1,
                        help="With --metric spikes: a secondary is same-sub-bank "
                             "if its median spike count across repeats is >= this.")
    parser.add_argument("--subbank-threshold", type=float, default=None,
                        help="Absolute cutoff on the metric for same-sub-bank "
                             "classification. Overrides --min-spikes/--subbank-factor.")
    parser.add_argument("--subbank-factor", type=float, default=1.5,
                        help="Latency metrics only: cutoff = factor * lowest "
                             "observed metric (baseline).")
    # Alternative row sources (skip the sweep).
    parser.add_argument("--subbank-rows", type=str, default=None,
                        help="Comma-separated sub-bank row indices; skips the sweep.")
    parser.add_argument("--subbank-rows-from", type=Path, default=None,
                        help="File of sub-bank row indices (one per line or first "
                             "CSV column); e.g. a same_allocation_map export.")
    # Step 3 (activation burst) options.
    parser.add_argument("--activations", type=str, default=None,
                        help="Comma-separated activation counts to sweep "
                             "(default: powers of two up to the row count).")
    parser.add_argument("--activation-repeats", type=positive_integer, default=20)
    # Executables / output.
    here = Path(__file__).resolve().parent
    parser.add_argument("--sweep-executable", type=Path,
                        default=here / "RFM_leakage_sweep")
    parser.add_argument("--activation-executable", type=Path,
                        default=here / "RFM_activation")
    parser.add_argument("--output-dir", type=Path,
                        default=Path("rfm_activation_results") /
                        datetime.now().strftime("%Y%m%d_%H%M%S"))
    args = parser.parse_args()

    if args.secondary_start > args.secondary_end:
        parser.error("--secondary-start must not exceed --secondary-end.")
    if not 0 <= args.sweep_pause_ms <= 600000:
        parser.error("--sweep-pause-ms must be between 0 and 600000.")

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "summary.csv").open("x", newline="", encoding="utf-8") as handle:
        csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS).writeheader()

    # --- Steps 1 & 2: determine the unique sub-bank row addresses ------------
    if args.subbank_rows is not None:
        rows = sorted(dict.fromkeys(int(x) for x in args.subbank_rows.split(",")))
        print(f"[step 2] using provided sub-bank rows: {rows}")
    elif args.subbank_rows_from is not None:
        rows = read_rows_from_file(args.subbank_rows_from)
        print(f"[step 2] loaded {len(rows)} sub-bank rows from "
              f"{args.subbank_rows_from}: {rows}")
    else:
        if not args.sweep_executable.is_file():
            parser.error(f"Sweep executable not found: {args.sweep_executable}. "
                         "Build it with 'make RFM_leakage_sweep' in src/rfm.")
        try:
            metrics = run_sweep(args, output_dir / "sweep")
        except (OSError, ValueError, RuntimeError) as error:
            print(f"Sweep failed: {error}", file=sys.stderr)
            return 1
        if not metrics:
            parser.error("Sweep produced no latency data; cannot classify sub-bank.")
        threshold = args.subbank_threshold
        if threshold is None and args.metric == "spikes":
            threshold = args.min_spikes
        rows, cutoff = classify_subbank(metrics, threshold, args.subbank_factor)
        if args.metric == "spikes":
            print(f"[step 1] metric=spikes (samples > {args.spike_threshold:.0f} cycles) "
                  f"cutoff={cutoff:g} spikes")
        else:
            print(f"[step 1] metric={args.metric} baseline={min(metrics.values()):.0f} "
                  f"cutoff={cutoff:.0f} cycles")
        print(f"{'secondary':>10} {'metric':>10} {'same_subbank':>13}")
        for sec in sorted(metrics):
            print(f"{sec:>10} {metrics[sec]:>10.0f} "
                  f"{'yes' if sec in rows else '':>13}")
        with (output_dir / "subbank_metrics.csv").open(
                "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["secondary", "metric", "same_subbank"])
            for sec in sorted(metrics):
                writer.writerow([sec, f"{metrics[sec]:.3f}", int(sec in rows)])
        graphs_dir = output_dir / "graphs"
        graphs_dir.mkdir(exist_ok=True)
        overview = graphs_dir / "subbank_classification.png"
        plot_subbank_overview(metrics, rows, cutoff, args.metric, args.primary, overview)
        traces = plot_subbank_latencies(output_dir / "sweep", args.primary,
                                        args.sweep_loads, rows,
                                        graphs_dir / "subbank_primary_latency")
        update_summary_graphs(output_dir, {
            ("sweep", str(int(path.stem.split("_secondary_")[1][:5])),
             str(int(path.stem.rsplit("_", 1)[-1]))): path
            for path in traces
        })
        print(f"[step 1] wrote {overview} and {len(traces)} same-sub-bank "
              f"primary-latency plots to {graphs_dir / 'subbank_primary_latency'}")

    rows = [r for r in rows if r != args.primary]
    if not rows:
        parser.error("No sub-bank rows identified (none met the cutoff). Check "
                     "subbank_metrics.csv / graphs; if no secondary shows latency "
                     "spikes, confirm the binaries were built with this Makefile's "
                     "flags, or lower --spike-threshold / --min-spikes.")
    with (output_dir / "subbank_rows.txt").open("w", encoding="utf-8") as handle:
        handle.write("\n".join(str(r) for r in rows) + "\n")
    print(f"[step 2] {len(rows)} unique sub-bank row addresses: {rows}")

    # --- Step 3: run the activation-burst sweep ------------------------------
    if args.activations is not None:
        counts = sorted(dict.fromkeys(int(x) for x in args.activations.split(",")))
    else:
        counts = default_activation_counts(len(rows))
    counts = [c for c in counts if 1 <= c <= len(rows)]
    if not counts:
        parser.error("No valid activation counts (must be between 1 and row count).")

    if not args.activation_executable.is_file():
        parser.error(f"Activation executable not found: {args.activation_executable}. "
                     "Build it with 'make RFM_activation' in src/rfm.")
    activation_csv = output_dir / "activation_latency.csv"
    cmd = [
        str(args.activation_executable), str(args.primary),
        ",".join(str(r) for r in rows), str(activation_csv),
        ",".join(str(c) for c in counts), str(args.activation_repeats),
    ]
    print(f"[step 3] running activation burst: {' '.join(cmd)}", flush=True)
    code = run_logged(cmd, output_dir, "activation")
    try:
        failed = summarize_activations(
            output_dir, args.primary, counts, args.activation_repeats, code)
    except (OSError, ValueError, KeyError) as error:
        print(f"Cannot summarize activation results: {error}", file=sys.stderr)
        return 1
    if not activation_csv.is_file():
        parser.error("Activation burst produced no CSV output.")

    # --- Step 4: aggregate + plot --------------------------------------------
    by_count = aggregate_activation_csv(activation_csv)
    if not by_count:
        parser.error("Activation CSV contained no samples.")
    plot_png = output_dir / "activation_latency.png"
    title = (f"RFM activation burst: primary {args.primary}, "
             f"{len(rows)} sub-bank rows")
    plot_activation(by_count, plot_png, title)
    update_summary_graphs(output_dir, {
        ("activation", "", str(repeat)): plot_png
        for repeat in range(1, args.activation_repeats + 1)
    })
    print(f"[step 4] wrote plot: {plot_png}")
    print(f"{'activations':>12} {'median_cycles':>14} {'min':>8} {'max':>8}")
    for count in sorted(by_count):
        vals = by_count[count]
        print(f"{count:>12} {statistics.median(vals):>14.0f} "
              f"{min(vals):>8} {max(vals):>8}")
    print(f"Results: {output_dir}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
