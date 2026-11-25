import contextlib
import csv
import io
from pathlib import Path
import tempfile
import unittest

from run_rfm import find_above_threshold, print_above_threshold, record_run


class RecordRunTests(unittest.TestCase):
    def record(self, samples, time_elements):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            name = "primary_00000_secondary_00001_loads_00010_repeat_01"
            (root / name).mkdir()
            (root / "graphs").mkdir()
            (root / name / "RFM_Leakage_data.txt").write_text(
                "500\n" * samples, encoding="utf-8")
            output = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(
                io.StringIO()
            ):
                writer = csv.DictWriter(output, fieldnames=[
                    "primary", "secondary", "secondary_loads", "repeat", "returncode",
                    "status", "samples", "data", "graph", "timestamps", "stdout",
                    "stderr", "error",
                ])
                _, failures = record_run(
                    0, 1, 10, 1, 0, "", root, root / "graphs", writer, io.StringIO(),
                    0, 0, 1, False, time_elements,
                )
            return failures, output.getvalue()

    def test_matching_sample_count_succeeds(self):
        failures, row = self.record(samples=100000, time_elements=100000)
        self.assertEqual(failures, 0)
        self.assertIn(",ok,100000,", row)

    def test_mismatched_sample_count_fails(self):
        failures, row = self.record(samples=1000, time_elements=100000)
        self.assertEqual(failures, 1)
        self.assertIn("Expected 100000 latency samples, found 1000", row)

    def test_threshold_report_lists_only_secondaries_above_threshold(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with (root / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=["secondary", "secondary_loads", "data"])
                writer.writeheader()
                for secondary, repeat, values in (
                    (5, 1, [500, 2000, 3000]), (5, 2, [500, 600, 700]),
                    (6, 1, [500, 1500, 700]), (7, 1, [9000, 500, 500]),
                ):
                    name = f"s{secondary}_r{repeat}.txt"
                    (root / name).write_text("\n".join(map(str, values)), encoding="utf-8")
                    writer.writerow({"secondary": secondary, "secondary_loads": 10, "data": name})
                writer.writerow({"secondary": 8, "secondary_loads": 10, "data": ""})
            flagged = find_above_threshold(root, 1500)
            self.assertEqual(sorted(flagged), [(5, 10), (7, 10)])
            self.assertEqual(flagged[(5, 10)], {"runs": 2, "runs_above": 1,
                                                "samples_above": 2, "max": 3000})
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                print_above_threshold(root, 1500)
            self.assertIn("addresses: 5 7", buffer.getvalue())
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                print_above_threshold(root, 10000)
            self.assertIn("none", buffer.getvalue())


if __name__ == "__main__":
    unittest.main()
