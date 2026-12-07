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


def write_idle(directory: Path, cells: dict, **result):
    """Create idle_trials.csv / idle_result.txt shaped like the C++ idle sweep output.

    cells maps idle cycles to (median latency, triggered, repeats); idle -1 is the
    unloaded baseline.
    """
    fields = ["series", "idle_cycles", "n", "repeat", "phase", "spikes", "median", "p99", "max",
              "secondary_loads", "secondary_cycles", "cycles_per_load_per_row", "barrier_ok",
              "triggered", "sm_mhz", "run"]
    with (directory / "idle_trials.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for idle, (median, triggered, repeats) in cells.items():
            for repeat in range(1, repeats + 1):
                writer.writerow({
                    "series": "baseline" if idle < 0 else "reduced_idle", "idle_cycles": idle,
                    "n": 0 if idle < 0 else 2, "repeat": repeat,
                    "phase": "refine" if idle in result.get("refine", ()) else "coarse",
                    "spikes": 20 if triggered else 0, "median": median, "p99": median,
                    "max": median, "secondary_loads": 300, "secondary_cycles": 300 * (900 + idle),
                    "cycles_per_load_per_row": 0 if idle < 0 else 900 + idle, "barrier_ok": 1,
                    "triggered": int(triggered), "sm_mhz": 1500,
                    "run": f"idle_{idle}_rep{repeat:02d}"})
    values = {"reduced_n": "2", "reference_triggers": "1", "baseline_triggers": "0",
              "stops_triggering": "1", "last_triggering_idle": "64", "first_clear_idle": "128",
              "monotone": "1", "sm_mhz_min": "1500", "sm_mhz_max": "1500"}
    values.update({k: v for k, v in result.items() if k != "refine"})
    (directory / "idle_result.txt").write_text(
        "".join(f"{k}={v}\n" for k, v in values.items()), encoding="utf-8")


IDLE = {-1: (500, False, 3), 0: (1400, True, 3), 64: (1300, True, 3),
        128: (700, False, 3), 4096: (505, False, 3)}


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

    def test_reduction_rule_is_reported_and_old_results_fall_back(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = write_bank(Path(temporary), "0", SERIES)
            old = plot_rfm_set.Bank(directory)
            self.assertEqual(old.reduce_shift_percent, 200)
            self.assertIn("reduction trigger: >= 10 samples above 1500 cycles OR median >= "
                          "200% of baseline 500", plot_rfm_set.describe(old))
            protocol = directory / "protocol.txt"
            protocol.write_text(protocol.read_text(encoding="utf-8") + "reduce_shift_percent=300\n",
                                encoding="utf-8")
            new = plot_rfm_set.Bank(directory)
            self.assertEqual(new.reduce_shift_percent, 300)
            self.assertIn("reduction trigger: >= 10 samples above 1500 cycles OR median >= "
                          "300% of baseline 500", plot_rfm_set.describe(new))
            with redirect_stdout(io.StringIO()):
                plot_rfm_set.process(Path(temporary), all_repeats=False, per_run=False)

    def test_unreduced_when_full_set_does_not_trigger(self):
        series = {k: v for k, v in SERIES.items() if k[0] != "reduced"}
        series[("same_bank", 8)] = (520, False, 3)
        with tempfile.TemporaryDirectory() as temporary:
            bank = plot_rfm_set.Bank(write_bank(Path(temporary), "0", series))
            self.assertIn("did not trigger; nothing to reduce", plot_rfm_set.describe(bank))

    def test_missing_results_exit(self):
        with tempfile.TemporaryDirectory() as temporary, self.assertRaises(SystemExit):
            plot_rfm_set.process(Path(temporary), False)

    def test_idle_sweep_is_plotted_and_summarized(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_idle(write_bank(root, "0", SERIES), IDLE, refine=(64,))
            with redirect_stdout(io.StringIO()):
                text = plot_rfm_set.process(root, all_repeats=False, per_run=False)
            self.assertTrue((root / "rfm_set_graphs" / "0" / "idle_sweep.png")
                            .stat().st_size > 1000)
            self.assertIn("idle sweep of the reduced set (2 rows)", text)
            self.assertIn("trigger stops between 64 (still triggers) and 128 (does not)", text)
            self.assertIn("   4096   0/3", text)
            self.assertNotIn("WARNING", text.split("idle sweep")[1])

    def test_idle_sweep_warnings(self):
        cases = {
            "reference_triggers": ("0", "does not trigger: no cutoff"),
            "baseline_triggers": ("1", "unloaded baseline triggered during the idle sweep"),
            "monotone": ("0", "a larger idle value triggers again"),
            "sm_mhz_max": ("1900", "SM clock varied 1500..1900"),
            "stops_triggering": ("0", "still triggers at the largest idle value"),
        }
        for key, (value, expected) in cases.items():
            with self.subTest(key=key), tempfile.TemporaryDirectory() as temporary:
                directory = write_bank(Path(temporary), "0", SERIES)
                write_idle(directory, IDLE, **{key: value})
                text = plot_rfm_set.describe(plot_rfm_set.Bank(directory))
                self.assertIn(expected, text)

    def test_no_idle_files_means_no_idle_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_bank(root, "0", SERIES)
            with redirect_stdout(io.StringIO()):
                text = plot_rfm_set.process(root, all_repeats=False, per_run=False)
            self.assertNotIn("idle sweep", text)
            self.assertFalse((root / "rfm_set_graphs" / "0" / "idle_sweep.png").exists())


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
        self.assertEqual(env["RFM_SET_SHIFT_PERCENT"], "300")
        self.assertEqual(env["RFM_SET_REDUCE_SHIFT_PERCENT"], "300")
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
        # one rule everywhere unless the reduction override is given
        self.assertEqual(env["RFM_SET_REDUCE_SHIFT_PERCENT"], "150")
        env = self.parse("--dry-run", "--reduce-shift-percent", "400")["env"]
        self.assertEqual(env["RFM_SET_REDUCE_SHIFT_PERCENT"], "400")
        self.assertEqual(env["RFM_SET_SHIFT_PERCENT"], "300")

    def test_idle_sweep_is_off_by_default_and_options_reach_the_environment(self):
        env = self.parse("--dry-run")["env"]
        self.assertFalse([key for key in env if key.startswith("RFM_SET_IDLE")])
        env = self.parse("--dry-run", "--idle-max", "65536", "--idle-start", "128",
                         "--idle-refine", "2")["env"]
        self.assertEqual(env["RFM_SET_IDLE_MAX"], "65536")
        self.assertEqual(env["RFM_SET_IDLE_START"], "128")
        self.assertEqual(env["RFM_SET_IDLE_REFINE"], "2")
        self.assertNotIn("RFM_SET_IDLE_LIST", env)
        env = self.parse("--dry-run", "--idle-list", "0,100,1000")["env"]
        self.assertEqual(env["RFM_SET_IDLE_LIST"], "0,100,1000")
        self.assertNotIn("RFM_SET_IDLE_MAX", env)

    def test_discovery_range_never_exceeds_scan(self):
        with patch("sys.argv", ["x", "--scan-mib", "1", "--discovery-mib", "8"]):
            args = run_rfm_set.argparse.Namespace(
                size_gib=2, scan_mib=1, discovery_mib=8, max_banks=2, latency_threshold=24,
                executable=Path("x"))
            self.assertEqual(run_rfm_set.build_command(args, Path("m"))[7], str(2**20))

    def test_unusable_mapping_returns_3_without_plotting(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            executable = root / "mapper"
            executable.touch()

            class FakeProcess:
                stdout = iter(["rfm_set reference=0 skipped\n"])

                def __init__(self, command, **kwargs):
                    (Path(command[8]) / "rfm_set_0" / "runs").mkdir(parents=True)

                def wait(self):
                    return 0

            with patch("sys.argv", ["x", "--executable", str(executable),
                                    "--output-dir", str(root / "out")]), \
                    patch.object(run_rfm_set.subprocess, "Popen", FakeProcess), \
                    patch.object(run_rfm_set, "process") as plot, \
                    redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.assertEqual(run_rfm_set.main(), 3)
            plot.assert_not_called()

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
