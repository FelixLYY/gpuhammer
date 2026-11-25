import argparse
from pathlib import Path
import re

DEFAULT_TITLE = "Primary-address latency during secondary-address accesses"


def read_latencies(input_path: Path) -> list[int]:
    latencies = []
    for line_number, line in enumerate(
        input_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            value = int(line)
        except ValueError as error:
            raise ValueError(f"Invalid latency at line {line_number}: {line!r}") from error
        if value < 0:
            raise ValueError(f"Negative latency at line {line_number}")
        latencies.append(value)
    if not latencies:
        raise ValueError("Input contains no latency samples.")
    return latencies


def plot_rfm(
    input_path: Path, output_path: Path, title: str = DEFAULT_TITLE
) -> int:
    latencies = read_latencies(input_path)
    log_path = input_path.with_name("stdout.txt")
    if log_path.is_file():
        addresses = re.findall(
            r"^primary_virtual_address=(0x[0-9a-fA-F]+)$",
            log_path.read_text(encoding="utf-8"), re.MULTILINE,
        )
        if len(addresses) != 1:
            raise ValueError(f"Expected one primary virtual address in {log_path}")
        title = f"{title}\nPrimary virtual address: {addresses[0]}"
    import matplotlib

    matplotlib.use("Agg")  # Works in WSL without a graphical display.
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(12, 4))
    try:
        ax.plot(range(len(latencies)), latencies, linewidth=0.8)
        ax.set(
            xlabel="Sample index",
            ylabel="Access latency (GPU clock cycles)",
            title=title,
        )
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(output_path, dpi=200)
    finally:
        plt.close(fig)
    return len(latencies)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot RFM access latencies.")
    parser.add_argument("input", nargs="?", type=Path, default=Path("RFM_Leakage_data.txt"))
    parser.add_argument("-o", "--output", type=Path, default=Path("rfm_latency.png"))
    parser.add_argument("--title", default=DEFAULT_TITLE)
    args = parser.parse_args()
    count = plot_rfm(args.input, args.output, args.title)
    print(f"Saved {count} samples to {args.output}")


if __name__ == "__main__":
    main()