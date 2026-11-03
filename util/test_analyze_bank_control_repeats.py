import contextlib
import csv
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent))
from analyze_bank_control_repeats import main


class AnalyzeBankControlRepeatsTest(unittest.TestCase):
    def test_same_allocation_names_in_different_sessions_remain_distinct(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for session in ("runA", "runB"):
                samples = root / session / "alloc1" / "samples"
                samples.mkdir(parents=True)
                for condition, latency in (
                    ("idle", 300),
                    ("samebank", 1000),
                    ("diffbank", 300),
                    ("samerow", 700),
                ):
                    path = samples / f"{condition}_0.csv"
                    with path.open("w", newline="") as f:
                        writer = csv.writer(f)
                        writer.writerow(
                            ("probe_latency_ns", "cumulative_elapsed_ns")
                        )
                        writer.writerow((latency, 1_000_000))

            output = io.StringIO()
            with patch(
                "sys.argv",
                [
                    "analyze_bank_control_repeats.py",
                    str(root / "runA" / "alloc1"),
                    str(root / "runB" / "alloc1"),
                    "--expected-allocations",
                    "2",
                    "--expected-trials",
                    "1",
                ],
            ), contextlib.redirect_stdout(output):
                main()

            report = output.getvalue()
            self.assertIn("runA/alloc1", report)
            self.assertIn("runB/alloc1", report)
            self.assertRegex(report, r"(?m)^idle\s+n=2\b")
            self.assertIn(
                "samebank > idle and diffbank: 2/2 comparable allocations",
                report,
            )
            self.assertIn("complete allocation summaries: 2/2", report)


if __name__ == "__main__":
    unittest.main()
