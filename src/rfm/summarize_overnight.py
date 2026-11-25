#!/usr/bin/env python3
"""Summarize a directory of run_activation.py runs (one sub-directory each).

Reads every <root>/<config>/summary.csv and writes, into <root>:
  overall_summary.csv      one row per configuration
  activation_by_config.csv median activation latency per (configuration, count)
  activation_overlay.png   latency vs. number of activations, one line per config

"first_count_over_2x" is the first activation count whose median primary-load
latency exceeds twice the median at the smallest count: a candidate RFM trigger,
not proof of one.
"""
import argparse
import csv
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def activation_medians(path: Path) -> dict[int, float]:
    by_count: dict[int, list[int]] = {}
    for row in read_rows(path):
        by_count.setdefault(int(row["num_activations"]), []).append(int(row["latency_cycles"]))
    return {count: statistics.median(values) for count, values in sorted(by_count.items())}


def first_count_over(medians: dict[int, float], factor: float = 2.0):
    if not medians:
        return ""
    counts = sorted(medians)
    baseline = medians[counts[0]]
    for count in counts[1:]:
        if medians[count] > factor * baseline:
            return count
    return ""


def summarize_config(directory: Path) -> tuple[dict, dict[int, float]]:
    rows = read_rows(directory / "summary.csv")
    sweep = [r for r in rows if r.get("stage") == "sweep"]
    spiking = [r for r in sweep if r.get("spikes") not in (None, "") and int(r["spikes"]) > 0]
    rows_file = directory / "subbank_rows.txt"
    subbank = rows_file.read_text().split() if rows_file.is_file() else []
    activation_csv = directory / "activation_latency.csv"
    medians = activation_medians(activation_csv) if activation_csv.is_file() else {}
    with_sm = [r for r in spiking if r.get("primary_smid") not in (None, "")]
    shared = sum(1 for r in with_sm if r["primary_smid"] == r["secondary_smid"])
    counts = sorted(medians)
    summary = {
        "config": directory.name,
        "sweep_runs": len(sweep),
        "sweep_failed": sum(1 for r in sweep if r["status"] != "ok"),
        "spiking_runs": len(spiking),
        "spiking_secondaries": len({int(r["secondary"]) for r in spiking}),
        "spiking_runs_same_sm": f"{shared}/{len(with_sm)}" if with_sm else "",
        "subbank_rows": len(subbank),
        "activation_counts": f"{counts[0]}-{counts[-1]}" if counts else "",
        "median_at_min": f"{medians[counts[0]]:.0f}" if counts else "",
        "median_at_max": f"{medians[counts[-1]]:.0f}" if counts else "",
        "first_count_over_2x": first_count_over(medians),
    }
    return summary, medians


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path, help="directory holding one sub-directory per run")
    args = parser.parse_args()

    summaries, curves = [], {}
    for directory in sorted(p for p in args.root.iterdir()
                            if (p / "summary.csv").is_file() and p.name != "smoke"):
        try:
            summary, medians = summarize_config(directory)
        except (OSError, ValueError, KeyError) as error:
            print(f"{directory.name}: cannot summarize ({error})")
            continue
        summaries.append(summary)
        if medians:
            curves[directory.name] = medians
    if not summaries:
        print(f"No run_activation results found under {args.root}")
        return 1

    fields = list(summaries[0])
    with (args.root / "overall_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summaries)
    with (args.root / "activation_by_config.csv").open(
            "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["config", "num_activations", "median_latency_cycles"])
        for config, medians in curves.items():
            for count, value in medians.items():
                writer.writerow([config, count, f"{value:.1f}"])
    if curves:
        fig, ax = plt.subplots(figsize=(10, 6))
        for config, medians in curves.items():
            ax.plot(list(medians), list(medians.values()), marker="o", lw=1, label=config)
        ax.set_xlabel("number of sub-bank row activations")
        ax.set_ylabel("median primary-load latency (SM clock cycles)")
        ax.set_title("Activation burst latency across configurations")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=6)
        fig.tight_layout()
        fig.savefig(args.root / "activation_overlay.png", dpi=130)
        plt.close(fig)

    widths = {f: max(len(f), *(len(str(s[f])) for s in summaries)) for f in fields}
    print("  ".join(f.ljust(widths[f]) for f in fields))
    for summary in summaries:
        print("  ".join(str(summary[f]).ljust(widths[f]) for f in fields))
    print(f"\nWrote overall_summary.csv, activation_by_config.csv"
          f"{', activation_overlay.png' if curves else ''} in {args.root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
