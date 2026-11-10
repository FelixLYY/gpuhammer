import argparse
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from analyze_concurrent_rows import analyze, read_jobs, read_protocol
from run_concurrent_rows import command, main


class ConcurrentRowsTests(unittest.TestCase):
    def arguments(self):
        return argparse.Namespace(size_gib=6, scan_mib=32, rows=4, samples=4096,
                                  repeats=5, protocol="paired", max_trial_us=10000)

    def test_mapper_arguments_and_no_hammering(self):
        args = self.arguments()
        cmd = command(args, Path("output"))
        self.assertEqual(len(cmd), 20)
        self.assertEqual(cmd[1], str(6 * 2**30))
        self.assertEqual(cmd[9], "0")
        self.assertEqual(cmd[17:], ["4", "4096", "5"])
        args.scan_mib = 7000
        with self.assertRaises(ValueError):
            command(args, Path("output"))

    def test_sustained_arguments_and_limits(self):
        args = self.arguments()
        args.protocol = "sustained"
        cmd = command(args, Path("output"))
        self.assertEqual(len(cmd), 21)
        self.assertEqual(cmd[9], "0")
        self.assertEqual(cmd[17:], ["4", "4096", "5", "10000000"])
        args.protocol = "rfm_leakage"
        cmd_rfm = command(args, Path("output"))
        self.assertEqual(len(cmd_rfm), 21)
        self.assertEqual(cmd_rfm[17:], ["4", "4096", "5", "1"])
        args.protocol = "sustained"
        for value in (0, 99, 100001):
            args.max_trial_us = value
            with self.assertRaises(ValueError):
                command(args, Path("output"))

    def fixture(self, path, rows=2, elevated=False, include_same_row=True):
        with path.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow("job repeat mode row_a row_b sample start_ns end_ns load_cycles".split())
            job = 0
            for repeat in range(3):
                for a in range(rows):
                    conditions = [("probe_only", a)]
                    if include_same_row:
                        conditions.append(("same_row", a))
                    conditions += [("different_row", b) for b in range(rows) if b != a]
                    for mode, b in conditions:
                        for sample in range(8):
                            latency = 200 if elevated and {a, b} == {0, 1} else 100
                            start = job*100000 + 1000 + sample*1000
                            writer.writerow([job, repeat, mode, a, b, sample,
                                             start, start+100, latency])
                        job += 1

    def test_rfm_leakage_without_same_row(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            self.fixture(directory / "samples.csv", rows=3, elevated=True, include_same_row=False)
            (directory / "protocol.txt").write_text(
                "protocol=rfm_leakage_two_blocks\nmax_trial_ns=0\nsamples=8\nrepeats=3\nrows=3\n")
            analyze(directory)
            result = json.loads((directory / "candidate_groups.json").read_text())
            self.assertTrue(result["informative"])
            self.assertEqual(result["protocol"], "rfm_leakage_two_blocks")
            self.assertEqual(result["groups"][0], dict(rows=[0, 1], status="candidate_group"))

    def sustained_fixture(self, directory):
        self.fixture(directory / "samples.csv")
        (directory / "protocol.txt").write_text(
            "protocol=two_warps_one_block_sustained\nmax_trial_ns=10000000\n"
            "samples=8\nrepeats=3\n")
        jobs = read_jobs(directory / "samples.csv")
        trials = []
        for job, records in jobs.items():
            first, last = records[0], records[-1]
            trials.append(dict(
                job=job, repeat=first["repeat"], mode=first["mode"],
                row_a=first["row_a"], row_b=first["row_b"],
                requested_samples=8, observed_samples=8, timed_out=0,
                begin_ns=first["start_ns"]-100, probe_end_ns=last["end_ns"]+10,
                pressure_begin_ns=first["start_ns"]-50,
                pressure_end_ns=last["end_ns"]+50,
                pressure_loads=0 if first["mode"] == "probe_only" else 32))
        self.write_trials(directory, trials)
        return jobs, trials

    def write_trials(self, directory, trials):
        with (directory / "trials.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(trials[0]))
            writer.writeheader()
            writer.writerows(trials)

    def test_negative_result_and_plots(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            self.fixture(directory / "samples.csv")
            analyze(directory)
            result = json.loads((directory / "candidate_groups.json").read_text())
            self.assertFalse(result["informative"])
            for name in ("pair_matrix", "distributions", "repeat_intervals", "trace",
                         "pair_contrasts", "tail_exceedances"):
                self.assertTrue((directory / f"{name}.png").is_file())
            thresholds = json.loads((directory / "event_thresholds.json").read_text())
            self.assertEqual(thresholds["thresholds_by_probe_row"], {"0": 150, "1": 150})

    def test_sustained_analysis_and_pressure_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            self.sustained_fixture(directory)
            analyze(directory)
            with (directory / "summary.csv").open() as stream:
                stats = list(csv.DictReader(stream))
            self.assertEqual({int(s["pressure_loads"]) for s in stats}, {0, 32})
            result = json.loads((directory / "candidate_groups.json").read_text())
            self.assertFalse(result["informative"])
            self.assertEqual(result["protocol"], "two_warps_one_block_sustained")

    def test_elevated_pairs_remain_candidates_and_plot_contrasts(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            self.fixture(directory / "samples.csv", rows=3, elevated=True)
            analyze(directory)
            result = json.loads((directory / "candidate_groups.json").read_text())
            self.assertTrue(result["informative"])
            self.assertEqual(result["groups"][0], dict(rows=[0, 1], status="candidate_group"))
            with (directory / "contrasts.csv").open() as stream:
                contrasts = {(int(r["row_a"]), int(r["row_b"])): float(r["mean_delta_cycles"])
                             for r in csv.DictReader(stream)}
            self.assertEqual(contrasts[(0, 1)], 100)
            self.assertEqual(contrasts[(0, 2)], 0)

    def test_bad_sustained_trials_are_rejected(self):
        changes = (("timed_out", 1), ("pressure_loads", 0), ("pressure_begin_ns", 999999999),
                   ("pressure_end_ns", 0), ("observed_samples", 7), ("requested_samples", 9),
                   ("mode", "same_row"))
        for field, value in changes:
            with self.subTest(field=field), tempfile.TemporaryDirectory() as tmp:
                directory = Path(tmp)
                jobs, trials = self.sustained_fixture(directory)
                trial = next(t for t in trials if t["mode"] == "different_row")
                trial[field] = value
                self.write_trials(directory, trials)
                with self.assertRaises(ValueError):
                    read_protocol(directory, jobs)

    def test_missing_and_duplicate_trial_metadata(self):
        for duplicate in (False, True):
            with self.subTest(duplicate=duplicate), tempfile.TemporaryDirectory() as tmp:
                directory = Path(tmp)
                jobs, trials = self.sustained_fixture(directory)
                self.write_trials(directory, trials + trials[:1] if duplicate else trials[:-1])
                with self.assertRaises(ValueError):
                    read_protocol(directory, jobs)

    def test_missing_whole_repeat_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            jobs, _ = self.sustained_fixture(directory)
            path = directory / "samples.csv"
            lines = path.read_text().splitlines()
            path.write_text("\n".join(lines[:1] + lines[1:-8]) + "\n")
            with self.assertRaises(ValueError):
                read_jobs(path)
            self.assertEqual(len(jobs), 18)

    def test_missing_plot_dependency_prevents_gpu_launch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch("run_concurrent_rows.ROOT", root), \
                    patch("sys.argv", ["run_concurrent_rows.py", "--run", "--protocol", "sustained"]), \
                    patch("run_concurrent_rows.subprocess.run") as run, \
                    patch("run_concurrent_rows.importlib.import_module",
                          side_effect=ModuleNotFoundError("missing", name="matplotlib")):
                with self.assertRaisesRegex(SystemExit, "matplotlib"):
                    main()
                run.assert_not_called()
                self.assertFalse((root / "results").exists())

    def test_partial_raw_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "samples.csv"
            self.fixture(path)
            lines = path.read_text().splitlines()
            path.write_text("\n".join(lines[:-1]) + "\n")
            with self.assertRaises(ValueError):
                read_jobs(path)


if __name__ == "__main__":
    unittest.main()
