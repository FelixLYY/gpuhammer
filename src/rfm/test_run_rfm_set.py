import csv
import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import plot_rfm_set
import run_rfm_set


def write_bank(root: Path, reference: str, series: dict, reduced_votes: int = 6):
    """Create one rfm_set_<ref> directory shaped like the C++ output."""
    directory = root / f"rfm_set_{reference}"
    (directory / "runs").mkdir(parents=True)
    (directory / "protocol.txt").write_text(
        f"bank_reference={reference}\nprimary_offset=4096\nfull_set_n=8\nrepeats=3\n"
        "baseline_median=500\nthreshold_cycles=1500\nmin_spikes=10\nshift_percent=200\n",
        encoding="utf-8")
    fields = ["series", "n", "repeat", "spikes", "median", "p99", "max", "secondary_loads",
              "observer_sm", "secondary_blocks", "secondary_blocks_on_observer_sm",
              "barrier_ok", "triggered", "run"]
    with (directory / "trials.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for (name, n), (median, triggered, repeats) in series.items():
            for repeat in range(1, repeats + 1):
                run = f"{name}_n{n:04d}_rep{repeat:02d}"
                (directory / "runs" / run).mkdir()
                (directory / "runs" / run / "RFM_Leakage_data.txt").write_text(
                    "\n".join([str(median)] * 20), encoding="utf-8")
                (directory / "runs" / run / "stdout.txt").write_text(
                    "primary_virtual_address=0x1000\n", encoding="utf-8")
                writer.writerow({
                    "series": name, "n": n, "repeat": repeat,
                    "spikes": 20 if triggered else 0, "median": median, "p99": median,
                    "max": median, "secondary_loads": 100, "observer_sm": 0,
                    "secondary_blocks": 1, "secondary_blocks_on_observer_sm": 0,
                    "barrier_ok": 1, "triggered": int(triggered), "run": run})
    (directory / "reduction.csv").write_text(
        "step,chunk,executed,accepted,candidate_size,removed_members,votes,spikes\n"
        "0,4,1,1,4,0;1;2;3,3,20;20;20\n1,2,1,0,2,2;3,0,0;0;0\n", encoding="utf-8")
    (directory / "minimal_set.csv").write_text(
        "member,group_row,offset,votes_without,repeats,needed\n4,10,8192,0,6,1\n"
        "5,11,12288,0,6,1\n", encoding="utf-8")
    return directory


SERIES = {
    ("baseline", 0): (500, False, 3),
    ("same_bank", 1): (520, False, 3), ("same_bank", 8): (1500, True, 3),
    ("other_bank", 1): (505, False, 3), ("other_bank", 8): (510, False, 3),
    ("reduced", 2): (1400, True, 6),
}


class PlotTests(unittest.TestCase):
    def test_process_writes_graphs_and_summary(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_bank(root, "0", SERIES)
            with redirect_stdout(io.StringIO()):
                text = plot_rfm_set.process(root, all_repeats=False)
            graphs = root / "rfm_set_graphs" / "0"
            for name in ("traces.png", "summary.png", "reduction.png"):
                self.assertTrue((graphs / name).stat().st_size > 1000, name)
            # repeat 1 of every (series, N) cell gets a per-run graph
            self.assertEqual(len(list((graphs / "runs").glob("*.png"))), len(SERIES))
            self.assertIn("minimal set: 8 rows -> 2 rows (confirmed 6/6", text)
            self.assertIn("control (rows of another bank): 0/2 N values trigger", text)
            self.assertTrue((root / "rfm_set_summary.txt").is_file())

    def test_control_that_triggers_is_called_out_and_marginal_is_warned(self):
        series = dict(SERIES)
        series[("other_bank", 8)] = (1600, True, 3)
        series[("reduced", 2)] = (1400, True, 6)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory = write_bank(root, "0", series)
            with (directory / "trials.csv").open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            for row in rows:
                if row["series"] == "reduced" and int(row["repeat"]) > 2:
                    row["triggered"] = "0"
            with (directory / "trials.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            bank = plot_rfm_set.Bank(directory)
            text = plot_rfm_set.describe(bank)
            self.assertIn("NOT bank specific", text)
            self.assertIn("WARNING: marginal", text)

    def test_unreduced_when_full_set_does_not_trigger(self):
        series = {k: v for k, v in SERIES.items() if k[0] != "reduced"}
        series[("same_bank", 8)] = (520, False, 3)
        with tempfile.TemporaryDirectory() as temporary:
            bank = plot_rfm_set.Bank(write_bank(Path(temporary), "0", series))
            self.assertIn("did not trigger; nothing to reduce", plot_rfm_set.describe(bank))

    def test_missing_results_exit(self):
        with tempfile.TemporaryDirectory() as temporary, self.assertRaises(SystemExit):
            plot_rfm_set.process(Path(temporary), False)


class LauncherTests(unittest.TestCase):
    def parse(self, *argv):
        original_command = run_rfm_set.build_command
        captured = {}

        def capture(args, mapping):
            captured["command"] = original_command(args, mapping)
            captured["env"] = run_rfm_set.build_environment(args)
            return captured["command"]

        with patch("sys.argv", ["run_rfm_set.py", *argv]), \
                patch.object(run_rfm_set, "build_command", capture), \
                redirect_stdout(io.StringIO()):
            self.assertEqual(run_rfm_set.main(), 0)
        return captured

    def test_defaults_build_mapper_command_and_environment(self):
        result = self.parse("--dry-run")
        command, env = result["command"], result["env"]
        self.assertEqual(command[1:8], [str(2 * 2**30), str(32 * 2**20), "15", "256", "24", "2",
                                        str(2 * 2**20)])
        self.assertTrue(command[8].endswith("mapping"))
        self.assertEqual(env["RFM_SET_MAX_N"], "16")
        self.assertEqual(env["RFM_SET_REDUCE"], "1")
        self.assertEqual(env["RFM_SET_CONTROL"], "1")
        self.assertNotIn("RFM_SET_N_LIST", env)
        self.assertNotIn("RFM_SET_PRIMARY_ROW", env)

    def test_options_reach_the_environment(self):
        env = self.parse("--dry-run", "--max-n", "32", "--n-list", "1,4,8", "--repeats", "7",
                         "--no-reduce", "--no-control", "--primary-row", "0",
                         "--shift-percent", "150", "--max-banks", "1")["env"]
        self.assertEqual(env["RFM_SET_MAX_N"], "32")
        self.assertEqual(env["RFM_SET_N_LIST"], "1,4,8")
        self.assertEqual(env["RFM_SET_REPEATS"], "7")
        self.assertEqual(env["RFM_SET_REDUCE"], "0")
        self.assertEqual(env["RFM_SET_CONTROL"], "0")
        self.assertEqual(env["RFM_SET_PRIMARY_ROW"], "0")
        self.assertEqual(env["RFM_SET_SHIFT_PERCENT"], "150")

    def test_discovery_range_never_exceeds_scan(self):
        with patch("sys.argv", ["x", "--scan-mib", "1", "--discovery-mib", "8"]):
            args = run_rfm_set.argparse.Namespace(
                size_gib=2, scan_mib=1, discovery_mib=8, max_banks=2, latency_threshold=24,
                executable=Path("x"))
            self.assertEqual(run_rfm_set.build_command(args, Path("m"))[7], str(2**20))

    def test_plot_only_does_not_launch_the_mapper(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_bank(root, "0", SERIES)
            with patch("sys.argv", ["x", "--plot-only", str(root)]), \
                    patch.object(run_rfm_set.subprocess, "Popen") as popen, \
                    redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.assertEqual(run_rfm_set.main(), 0)
            popen.assert_not_called()


if __name__ == "__main__":
    unittest.main()
