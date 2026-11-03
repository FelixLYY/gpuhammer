#!/usr/bin/env python3
"""Plot the RTX 4060 Fig. 10-style delay sweeps without overwriting old plots."""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


LABELS = {
    "8w_1t": "8 warps x 1 thread",
    "12w_1t": "12 warps x 1 thread",
    "16w_1t": "16 warps x 1 thread",
    "24w_1t": "24 warps x 1 thread",
    "12w_2t": "12 warps x 2 threads",
    "8w_3t": "8 warps x 3 threads",
    "6w_4t": "6 warps x 4 threads",
}
ITERATIONS = 10000


def main():
    if len(sys.argv) != 2:
        raise SystemExit(f"Usage: {Path(sys.argv[0]).name} <output_dir>")
    out_dir = Path(sys.argv[1])
    groups = {
        "1thread": ("Multi-warp, 1 thread per warp", ["8w_1t", "12w_1t", "16w_1t", "24w_1t"]),
        "kwarps_mthreads": ("k warps x m threads per warp", ["12w_2t", "8w_3t", "6w_4t"]),
    }

    for name, (title, stems) in groups.items():
        fig, ax = plt.subplots(figsize=(10, 4.5))
        for stem in stems:
            path = out_dir / f"delay_{stem}.txt"
            if not path.is_file():
                raise SystemExit(f"Missing delay data: {path}")
            values = [float(line.strip()) / ITERATIONS for line in path.read_text().splitlines()
                      if line.strip()]
            if not values:
                raise SystemExit(f"No delay measurements in {path}")
            ax.plot(range(len(values)), values, linewidth=1.8, label=LABELS[stem])
        ax.set_xlabel("Inserted dependent additions per hammering round (0–64)")
        ax.set_ylabel("Elapsed time per round (ns)")
        ax.set_title(f"RTX 4060 Laptop GPU: {title}")
        ax.grid(axis="y", alpha=0.35)
        ax.legend()
        fig.tight_layout()
        for suffix in ("pdf", "png"):
            fig.savefig(out_dir / f"fig10_4060_{name}.{suffix}",
                        dpi=160 if suffix == "png" else None)
        plt.close(fig)
    print(f"Saved plots in {out_dir}")


if __name__ == "__main__":
    main()
