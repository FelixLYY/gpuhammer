import contextlib
import csv
import io
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent))
from analyze_bank_control_repeats import (
    CONDITION_ORDER,
    check_condition_order,
    main,
)


class AnalyzeBankControlRepeatsTest(unittest.TestCase):
    @unittest.skipUnless(os.name == "posix" and shutil.which("bash"), "requires Bash on Linux/WSL")
    def test_runner_preflight_stops_before_build_and_gpu_work(self):
        for dependency_status in (0, 7):
            with self.subTest(dependency_status=dependency_status), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                util = root / "util"
                util.mkdir()
                runner = util / "run_bank_control_repeats.sh"
                shutil.copyfile(Path(__file__).with_name(runner.name), runner)
                bin_dir = root / "bin"
                bin_dir.mkdir()
                calls = root / "calls.txt"
                for name, status in (("python3", dependency_status), ("cmake", 9),
                                     ("nvidia-smi", 0), ("interference_bank_control", 0)):
                    executable = bin_dir / name
                    executable.write_text(
                        f'#!/bin/sh\nprintf "%s\\n" "{name}" >> "$CALLS"\nexit {status}\n')
                    executable.chmod(0o755)
                env = dict(os.environ, PATH=str(bin_dir) + os.pathsep + os.environ["PATH"],
                           CALLS=str(calls))
                result = subprocess.run(["bash", str(runner), "4", "12", "24"],
                                        env=env, capture_output=True, text=True, timeout=15)
                self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                actual = calls.read_text().splitlines()
                if dependency_status:
                    self.assertEqual(actual, ["python3"])
                    self.assertIn("analysis preflight failed", result.stderr)
                    self.assertFalse((root / "results").exists())
                else:
                    self.assertEqual(actual, ["python3", "cmake"])
                    self.assertIn("build failed; no GPU allocations were started", result.stdout)

    def test_condition_order_matches_cuda_williams_schedule(self):
        self.assertEqual(
            CONDITION_ORDER,
            (
                ("idle", "samebank", "samerow", "diffbank"),
                ("samebank", "diffbank", "idle", "samerow"),
                ("diffbank", "samerow", "samebank", "idle"),
                ("samerow", "idle", "diffbank", "samebank"),
            ),
        )

    def create_session(self, root, session):
        self.create_allocation(root / session / "alloc1")

    def create_allocation(self, allocation):
        samples = allocation / "samples"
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
                writer.writerow(("probe_latency_ns", "cumulative_elapsed_ns"))
                writer.writerow((latency, 1_000_000))

    def write_order_manifest(self, allocation):
        manifest = allocation / "condition_order.csv"
        condition_order = (
            "idle",
            "samebank",
            "samerow",
            "diffbank",
        )
        with manifest.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(("trial", "position", "condition", "sample_file"))
            for position, condition in enumerate(condition_order):
                writer.writerow(
                    (0, position, condition, f"{condition}_0.csv")
                )

    def run_analyzer(self, *args):
        output = io.StringIO()
        with patch(
            "sys.argv",
            [
                "analyze_bank_control_repeats.py",
                *map(str, args),
                "--expected-allocations",
                "2",
                "--expected-trials",
                "1",
            ],
        ), contextlib.redirect_stdout(output):
            main()
        return output.getvalue()

    def run_analyzer_status(
        self, *args, expected_allocations=1, expected_trials=1,
        require_order_manifest=False
    ):
        option_args = (
            ["--require-order-manifest"]
            if require_order_manifest else []
        )
        output = io.StringIO()
        with patch(
            "sys.argv",
            [
                "analyze_bank_control_repeats.py",
                *map(str, args),
                *option_args,
                "--expected-allocations",
                str(expected_allocations),
                "--expected-trials",
                str(expected_trials),
            ],
        ), contextlib.redirect_stdout(output):
            return main(), output.getvalue()

    def assert_both_allocations_counted(self, report):
        self.assertIn("runA/alloc1", report)
        self.assertIn("runB/alloc1", report)
        self.assertRegex(report, r"(?m)^idle\s+n=2\b")
        self.assertIn(
            "samebank > idle and diffbank: 2/2 comparable allocations",
            report,
        )
        self.assertIn("complete allocation summaries: 2/2", report)

    def test_explicit_allocation_dirs_with_duplicate_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for session in ("runA", "runB"):
                self.create_session(root, session)

            report = self.run_analyzer(
                root / "runA" / "alloc1",
                root / "runB" / "alloc1",
            )
            self.assert_both_allocations_counted(report)

    def test_session_dirs_discover_duplicate_allocation_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for session in ("runA", "runB"):
                self.create_session(root, session)

            report = self.run_analyzer(root / "runA", root / "runB")
            self.assert_both_allocations_counted(report)

    def test_colliding_session_labels_fall_back_to_full_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            allocation_a = root / "hostA" / "session" / "alloc1"
            allocation_b = root / "hostB" / "session" / "alloc1"
            self.create_allocation(allocation_a)
            self.create_allocation(allocation_b)

            report = self.run_analyzer(allocation_a, allocation_b)

            self.assertIn(str(allocation_a.resolve()), report)
            self.assertIn(str(allocation_b.resolve()), report)
            self.assertIn(
                "samebank > idle and diffbank: 2/2 comparable allocations",
                report,
            )

    def test_condition_order_manifest_matches_sample_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            allocation = Path(tmp) / "alloc1"
            self.create_allocation(allocation)
            self.write_order_manifest(allocation)

            self.assertEqual(
                check_condition_order(allocation),
                "planned samples present",
            )

    def test_condition_order_manifest_flags_missing_samples(self):
        with tempfile.TemporaryDirectory() as tmp:
            allocation = Path(tmp) / "alloc1"
            self.create_allocation(allocation)
            self.write_order_manifest(allocation)
            (allocation / "samples" / "diffbank_0.csv").unlink()

            self.assertEqual(
                check_condition_order(allocation),
                "sample mismatch (missing=1, unexpected=0)",
            )

    def test_condition_order_manifest_does_not_count_directory_as_sample(self):
        with tempfile.TemporaryDirectory() as tmp:
            allocation = Path(tmp) / "alloc1"
            self.create_allocation(allocation)
            self.write_order_manifest(allocation)
            sample = allocation / "samples" / "diffbank_0.csv"
            sample.unlink()
            sample.mkdir()

            self.assertEqual(
                check_condition_order(allocation),
                "sample mismatch (missing=1, unexpected=0)",
            )

    def test_condition_order_manifest_flags_missing_trial(self):
        with tempfile.TemporaryDirectory() as tmp:
            allocation = Path(tmp) / "alloc1"
            self.create_allocation(allocation)
            self.write_order_manifest(allocation)

            self.assertEqual(
                check_condition_order(allocation, expected_trials=2),
                "incomplete manifest (trial 1)",
            )

    def test_condition_order_manifest_flags_wrong_sequence(self):
        with tempfile.TemporaryDirectory() as tmp:
            allocation = Path(tmp) / "alloc1"
            self.create_allocation(allocation)
            self.write_order_manifest(allocation)
            manifest = allocation / "condition_order.csv"
            with manifest.open(newline="") as f:
                rows = list(csv.reader(f))
            rows[3][2], rows[4][2] = rows[4][2], rows[3][2]
            rows[3][3], rows[4][3] = rows[4][3], rows[3][3]
            with manifest.open("w", newline="") as f:
                csv.writer(f).writerows(rows)

            self.assertEqual(
                check_condition_order(allocation),
                "unexpected condition order (trial 0)",
            )

    def test_condition_order_manifest_flags_malformed_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            allocation = Path(tmp) / "alloc1"
            self.create_allocation(allocation)
            (allocation / "condition_order.csv").write_text(
                'trial,position,condition,sample_file\n'
                '0,0,"idle, idle_0.csv\n',
                encoding="utf-8",
            )

            self.assertEqual(
                check_condition_order(allocation),
                "invalid manifest",
            )

    def test_condition_order_manifest_flags_extra_columns(self):
        with tempfile.TemporaryDirectory() as tmp:
            allocation = Path(tmp) / "alloc1"
            self.create_allocation(allocation)
            (allocation / "condition_order.csv").write_text(
                "trial,position,condition,sample_file\n"
                "0,0,idle,idle_0.csv,unexpected\n",
                encoding="utf-8",
            )

            self.assertEqual(
                check_condition_order(allocation),
                "invalid manifest",
            )

    def test_directory_named_as_sample_is_reported_without_crashing(self):
        with tempfile.TemporaryDirectory() as tmp:
            allocation = Path(tmp) / "alloc1"
            self.create_allocation(allocation)
            self.write_order_manifest(allocation)
            sample = allocation / "samples" / "diffbank_0.csv"
            sample.unlink()
            sample.mkdir()

            status, report = self.run_analyzer_status(allocation)

            self.assertEqual(status, 1)
            self.assertIn("sample mismatch (missing=1, unexpected=0)", report)
            self.assertIn("INVALID CONDITION-ORDER MANIFESTS", report)

    def test_invalid_manifest_makes_analyzer_exit_nonzero(self):
        with tempfile.TemporaryDirectory() as tmp:
            allocation = Path(tmp) / "alloc1"
            self.create_allocation(allocation)
            self.write_order_manifest(allocation)
            manifest = allocation / "condition_order.csv"
            with manifest.open(newline="") as f:
                rows = list(csv.reader(f))
            rows[3][2], rows[4][2] = rows[4][2], rows[3][2]
            rows[3][3], rows[4][3] = rows[4][3], rows[3][3]
            with manifest.open("w", newline="") as f:
                csv.writer(f).writerows(rows)

            status, report = self.run_analyzer_status(allocation)

            self.assertEqual(status, 1)
            self.assertIn("INVALID CONDITION-ORDER MANIFESTS", report)

    def test_invalid_manifest_excluded_from_allocation_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            valid = root / "valid" / "alloc1"
            invalid = root / "invalid" / "alloc1"
            self.create_allocation(valid)
            self.write_order_manifest(valid)
            self.create_allocation(invalid)
            self.write_order_manifest(invalid)
            manifest = invalid / "condition_order.csv"
            with manifest.open(newline="") as f:
                rows = list(csv.reader(f))
            rows[1][2], rows[2][2] = rows[2][2], rows[1][2]
            rows[1][3], rows[2][3] = rows[2][3], rows[1][3]
            with manifest.open("w", newline="") as f:
                csv.writer(f).writerows(rows)

            status, report = self.run_analyzer_status(
                valid,
                invalid,
                expected_allocations=2,
                require_order_manifest=True,
            )

            self.assertEqual(status, 1)
            self.assertIn("idle      n=1 median=", report)
            self.assertIn("samebank  n=1 median=", report)
            self.assertRegex(
                report,
                r"invalid/alloc1\s+\d+.*not assessed\s+"
                r"unexpected condition order \(trial 0\)",
            )
            self.assertIn("complete allocation summaries: 1/2", report)
            self.assertIn("INVALID CONDITION-ORDER MANIFESTS", report)

    def test_incomplete_allocation_excluded_from_allocation_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            complete = root / "complete" / "alloc1"
            incomplete = root / "incomplete" / "alloc1"
            self.create_allocation(complete)
            self.create_allocation(incomplete)
            (incomplete / "samples" / "diffbank_0.csv").unlink()

            status, report = self.run_analyzer_status(
                complete,
                incomplete,
                expected_allocations=2,
                expected_trials=1,
            )

            self.assertEqual(status, 1)
            for condition in ("idle", "samebank", "diffbank", "samerow"):
                self.assertRegex(
                    report,
                    rf"(?m)^{condition}\s+n=1 median=",
                )
            self.assertIn("complete allocation summaries: 1/2", report)

    def test_historical_run_without_manifest_does_not_fail_analyzer(self):
        with tempfile.TemporaryDirectory() as tmp:
            allocation = Path(tmp) / "alloc1"
            self.create_allocation(allocation)

            status, report = self.run_analyzer_status(allocation)

            self.assertEqual(status, 0)
            self.assertIn("not recorded", report)

    def test_required_missing_manifest_makes_analyzer_exit_nonzero(self):
        with tempfile.TemporaryDirectory() as tmp:
            allocation = Path(tmp) / "alloc1"
            self.create_allocation(allocation)

            status, report = self.run_analyzer_status(
                allocation, expected_trials=1,
                require_order_manifest=True
            )

            self.assertEqual(status, 1)
            self.assertIn("required manifest missing", report)
            self.assertIn("complete allocation summaries: 0/1", report)
            self.assertIn(
                "samebank > idle and diffbank: 0/0 comparable allocations",
                report,
            )

    def test_incomplete_counterbalance_block_is_warning_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            allocation = Path(tmp) / "alloc1"
            self.create_allocation(allocation)
            self.write_order_manifest(allocation)

            status, report = self.run_analyzer_status(
                allocation, require_order_manifest=True
            )

            self.assertEqual(status, 0)
            self.assertIn("incomplete 4-trial counterbalance block", report)
            self.assertIn("INCOMPLETE COUNTERBALANCE BLOCK", report)

    def test_incomplete_repeat_set_makes_analyzer_exit_nonzero(self):
        with tempfile.TemporaryDirectory() as tmp:
            allocation = Path(tmp) / "alloc1"
            self.create_allocation(allocation)

            status, report = self.run_analyzer_status(
                allocation, expected_allocations=2
            )

            self.assertEqual(status, 1)
            self.assertIn("NOT A COMPLETE REPEAT SET", report)

    def test_short_trial_count_makes_analyzer_exit_nonzero(self):
        with tempfile.TemporaryDirectory() as tmp:
            allocation = Path(tmp) / "alloc1"
            self.create_allocation(allocation)

            status, report = self.run_analyzer_status(
                allocation, expected_trials=2
            )

            self.assertEqual(status, 1)
            self.assertIn("NOT A COMPLETE REPEAT SET", report)

    def test_condition_order_manifest_accepts_complete_williams_block(self):
        with tempfile.TemporaryDirectory() as tmp:
            allocation = Path(tmp) / "alloc1"
            self.create_allocation(allocation)
            samples = allocation / "samples"
            with (samples / "idle_0.csv").open("rb") as source:
                sample_data = source.read()

            manifest = allocation / "condition_order.csv"
            with manifest.open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(("trial", "position", "condition", "sample_file"))
                for trial, order in enumerate(CONDITION_ORDER):
                    for position, condition in enumerate(order):
                        sample_file = f"{condition}_{trial}.csv"
                        writer.writerow(
                            (trial, position, condition, sample_file)
                        )
                        (samples / sample_file).write_bytes(sample_data)

            self.assertEqual(
                check_condition_order(allocation, expected_trials=4),
                "planned samples present",
            )

    def test_condition_order_manifest_flags_incomplete_counterbalance(self):
        with tempfile.TemporaryDirectory() as tmp:
            allocation = Path(tmp) / "alloc1"
            self.create_allocation(allocation)
            self.write_order_manifest(allocation)

            self.assertEqual(
                check_condition_order(allocation, expected_trials=1),
                "planned samples present (incomplete 4-trial "
                "counterbalance block)",
            )


if __name__ == "__main__":
    unittest.main()
