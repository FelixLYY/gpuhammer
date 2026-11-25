import argparse
import csv
from datetime import datetime
from pathlib import Path
import subprocess
import sys

from plot_rfm import plot_rfm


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


def main() -> int:
    parser = argparse.ArgumentParser(description="Run and plot sequential RFM experiments.")
    parser.add_argument("--primary", type=address_index, default=0)
    parser.add_argument("--secondary-start", type=address_index, default=1)
    parser.add_argument("--secondary-end", type=address_index, default=30)
    parser.add_argument("--repeats", type=positive_integer, default=1)
    parser.add_argument(
        "--secondary-loads", type=positive_integer, nargs="+", default=[1000],
        help="One or more secondary load counts to sweep over (e.g. 100 500 1000).",
    )
    parser.add_argument(
        "--time-elements", type=positive_integer, default=1000,
        help="Primary-address latency samples recorded per run (default 1000).",
    )
    parser.add_argument(
        "--threshold", type=positive_integer, default=1500,
        help="Latency (cycles) above which a primary sample counts as high. After the "
             "sweep, every secondary address with a sample above it is printed "
             "(default 1500).",
    )
    parser.add_argument(
        "--log-timestamps", action="store_true",
        help="Log primary timed regions and secondary load-issue clocks and SM IDs.",
    )
    parser.add_argument(
        "--executable", type=Path,
        default=Path(__file__).resolve().with_name("RFM_leakage_sweep"),
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("rfm_results") / datetime.now().strftime("%Y%m%d_%H%M%S_%f"),
    )
    args = parser.parse_args()
    if args.secondary_start > args.secondary_end:
        parser.error("--secondary-start must not exceed --secondary-end.")
    executable = args.executable.resolve()
    if not executable.is_file():
        parser.error(f"Executable not found: {executable}. Build it with make -B RFM_leakage_sweep.")
    output_dir = args.output_dir.resolve()
    try:
        output_dir.mkdir(parents=True, exist_ok=False)
    except OSError as error:
        parser.error(f"Cannot create new output directory {output_dir}: {error}")
    graphs_dir = output_dir / "graphs"
    graphs_dir.mkdir()

    total = (args.secondary_end - args.secondary_start + 1) * len(args.secondary_loads) * args.repeats
    failures = 0
    completed = 0
    fields = [
        "primary", "secondary", "secondary_loads", "repeat", "returncode", "status",
        "samples", "data", "graph", "timestamps", "stdout", "stderr", "error",
    ]
    with (output_dir / "summary.csv").open("x", newline="", encoding="utf-8") as summary:
        writer = csv.DictWriter(summary, fieldnames=fields)
        writer.writeheader()
        summary.flush()
        with (output_dir / "sweep_stderr.txt").open("x", encoding="utf-8") as sweep_errors:
            try:
                process = subprocess.Popen(
                    [str(executable), str(args.primary), str(args.secondary_start),
                     str(args.secondary_end), str(args.repeats),
                     ",".join(str(loads) for loads in args.secondary_loads),
                     str(output_dir),
                     "--interactive", "--time-elements", str(args.time_elements)]
                    + (["--log-timestamps"] if args.log_timestamps else []),
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=sweep_errors,
                    text=True, bufsize=1,
                )
            except OSError as error:
                print(f"Could not launch sweep: {error}", file=sys.stderr)
                sweep_errors.write(f"Could not launch sweep: {error}\n")
                return 1
            assert process.stdout is not None
            assert process.stdin is not None
            expected = (
                (secondary, loads, repeat)
                for secondary in range(args.secondary_start, args.secondary_end + 1)
                for loads in args.secondary_loads
                for repeat in range(1, args.repeats + 1)
            )
            try:
                for line in process.stdout:
                    parts = line.rstrip("\n").split("\t", 4)
                    if len(parts) != 5:
                        raise ValueError(f"Invalid sweep progress: {line!r}")
                    secondary, loads, repeat, returncode = map(int, parts[:4])
                    if (secondary, loads, repeat) != next(expected, None):
                        raise ValueError(
                            f"Unexpected sweep run: {secondary}, {loads}, {repeat}")
                    completed, failures = record_run(
                        args.primary, secondary, loads, repeat, returncode, parts[4],
                        output_dir, graphs_dir, writer, summary,
                        completed, failures, total,
                        args.log_timestamps, args.time_elements,
                    )
                    try:
                        process.stdin.write("next\n")
                        process.stdin.flush()
                    except BrokenPipeError:
                        print("Sweep exited before acknowledging the next run.", file=sys.stderr)
                        break
            except (ValueError, OSError) as error:
                print(f"Sweep processing failed: {error}", file=sys.stderr)
                failures += 1
            finally:
                process.stdin.close()
                process.stdout.close()
                exitcode = process.wait()
            if exitcode != 0:
                print(f"Sweep exited with status {exitcode}; see sweep_stderr.txt.",
                      file=sys.stderr)
                failures = max(failures, 1)
            if completed != total:
                print(f"Sweep incomplete: received {completed}/{total} runs.", file=sys.stderr)
                failures = max(failures, 1)
    print(f"Finished {completed} runs; {failures} failure(s).")
    print(f"Results: {output_dir}")
    print(f"Graphs: {graphs_dir}")
    print_above_threshold(output_dir, args.threshold)
    return 1 if failures else 0


def find_above_threshold(output_dir: Path, threshold: int) -> dict[tuple[int, int], dict]:
    """Group sweep runs by (secondary, loads), keeping those with samples above threshold."""
    groups: dict[tuple[int, int], dict] = {}
    with (output_dir / "summary.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if not row["data"]:
                continue
            values = [int(v) for v in (output_dir / row["data"]).read_text().split()]
            key = int(row["secondary"]), int(row["secondary_loads"])
            group = groups.setdefault(key, {"runs": 0, "runs_above": 0, "samples_above": 0,
                                            "max": 0})
            above = sum(1 for v in values if v > threshold)
            group["runs"] += 1
            group["runs_above"] += above > 0
            group["samples_above"] += above
            group["max"] = max(group["max"], max(values, default=0))
    return {key: group for key, group in groups.items() if group["runs_above"]}


def print_above_threshold(output_dir: Path, threshold: int) -> None:
    try:
        flagged = find_above_threshold(output_dir, threshold)
    except (OSError, ValueError, KeyError) as error:
        print(f"Cannot apply threshold filter: {error}", file=sys.stderr)
        return
    print(f"\nSecondary addresses with a primary latency above {threshold} cycles:")
    if not flagged:
        print("  none")
        return
    print(f"  {'secondary':>9} {'loads':>9} {'runs_above':>11} {'samples_above':>14} {'max':>8}")
    for (secondary, loads), group in sorted(flagged.items()):
        print(f"  {secondary:>9} {loads:>9} {group['runs_above']:>5}/{group['runs']:<5}"
              f" {group['samples_above']:>14} {group['max']:>8}")
    print("  addresses: " + " ".join(str(s) for s in sorted({s for s, _ in flagged})))


def record_run(
    primary: int, secondary: int, loads: int, repeat: int, returncode: int,
    experiment_error: str, output_dir: Path, graphs_dir: Path, writer, summary,
    completed: int, failures: int, total: int,
    log_timestamps: bool = False,
    time_elements: int = 1000,
) -> tuple[int, int]:
    name = (f"primary_{primary:05d}_secondary_{secondary:05d}"
            f"_loads_{loads:05d}_repeat_{repeat:02d}")
    run_dir = output_dir / name
    data = run_dir / "RFM_Leakage_data.txt"
    graph = graphs_dir / f"{name}.png"
    timestamps = run_dir / "RFM_access_timestamps.csv"
    errors = []
    samples = None
    print(f"[{completed + 1}/{total}] {name}", flush=True)
    if returncode != 0:
        errors.append(f"Experiment exited with status {returncode}: {experiment_error}")
    if log_timestamps and not timestamps.is_file():
        errors.append("Experiment did not produce RFM_access_timestamps.csv.")
    if data.is_file():
        try:
            samples = plot_rfm(
                data, graph,
                f"RFM latency: primary {primary}, secondary {secondary}, "
                f"loads {loads}, repeat {repeat}",
            )
            if samples != time_elements:
                errors.append(f"Expected {time_elements} latency samples, found {samples}.")
        except (OSError, ValueError, RuntimeError, ImportError) as error:
            errors.append(f"Plot failed: {error}")
    else:
        errors.append("Experiment did not produce RFM_Leakage_data.txt.")
    if errors:
        failures += 1
        print(f"{name}: {' '.join(errors)}", file=sys.stderr, flush=True)
    writer.writerow({
        "primary": primary, "secondary": secondary, "secondary_loads": loads,
        "repeat": repeat, "returncode": returncode,
        "status": "failed" if errors else "ok",
        "samples": samples,
        "data": str(data.relative_to(output_dir)) if data.is_file() else "",
        "graph": str(graph.relative_to(output_dir)) if graph.is_file() else "",
        "timestamps": str(timestamps.relative_to(output_dir)) if timestamps.is_file() else "",
        "stdout": str((run_dir / "stdout.txt").relative_to(output_dir)),
        "stderr": str((run_dir / "stderr.txt").relative_to(output_dir)),
        "error": " ".join(errors),
    })
    summary.flush()
    return completed + 1, failures


if __name__ == "__main__":
    sys.exit(main())
