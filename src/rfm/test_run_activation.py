import contextlib
import csv
import io
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import run_activation as runner


class SummaryTests(unittest.TestCase):
    def run_driver(self, root, extra, execute):
        executable = root / "executable"
        executable.touch()
        args = [
            "run_activation.py", "--output-dir", str(root / "output"),
            "--sweep-executable", str(executable),
            "--activation-executable", str(executable),
            "--activation-repeats", "2",
        ] + extra
        with patch("sys.argv", args), patch.object(
            runner.subprocess, "run", side_effect=execute
        ), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            try:
                return runner.main()
            except SystemExit as error:
                return error.code

    def read_summary(self, root):
        with (root / "output" / "summary.csv").open(newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))

    def test_sweep_and_activation_summary(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)

            def execute(cmd, **kwargs):
                if len(cmd) == 9:
                    sweep = Path(cmd[6])
                    for secondary in (1, 2):
                        name = (f"primary_00000_secondary_{secondary:05d}"
                                "_loads_01000_repeat_01")
                        directory = sweep / name
                        directory.mkdir()
                        values = [500] * 999 + [2000 if secondary == 2 else 500]
                        (directory / "RFM_Leakage_data.txt").write_text(
                            "\n".join(map(str, values)), encoding="utf-8")
                        (directory / "stdout.txt").write_text(
                            "primary_virtual_address=0x1000\n", encoding="utf-8")
                        (directory / "stderr.txt").touch()
                        kwargs["stdout"].write(f"{secondary}\t1000\t1\t0\t\n")
                else:
                    Path(cmd[3]).write_text(
                        "primary,num_activations,repeat,latency_cycles\n"
                        "0,1,1,600\n0,1,2,700\n", encoding="utf-8")
                return subprocess.CompletedProcess(cmd, 0)

            code = self.run_driver(root, [
                "--secondary-end", "2", "--sweep-repeats", "1",
            ], execute)
            self.assertEqual(code, 0)
            records = self.read_summary(root)
            self.assertEqual(len(records), 4)
            self.assertEqual([r["stage"] for r in records],
                             ["sweep", "sweep", "activation", "activation"])
            self.assertTrue(all(r["status"] == "ok" for r in records))
            self.assertEqual(records[0]["samples"], "1000")
            self.assertEqual(records[0]["graph"], "")
            self.assertTrue(records[1]["graph"])
            self.assertEqual(records[2]["latency_cycles"], "600")
            self.assertEqual(records[3]["latency_cycles"], "700")
            for record in records:
                for field in ("data", "stdout", "stderr", "graph"):
                    if record[field]:
                        self.assertTrue((root / "output" / record[field]).is_file())
            # Keep the existing runner's schema as a subset.
            self.assertTrue({
                "primary", "secondary", "secondary_loads", "repeat", "returncode",
                "status", "samples", "data", "graph", "timestamps", "stdout",
                "stderr", "error",
            }.issubset(records[0]))

    def test_no_candidates_preserves_sweep_summary(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)

            def execute(cmd, **kwargs):
                directory = Path(cmd[6]) / (
                    "primary_00000_secondary_00001_loads_01000_repeat_01")
                directory.mkdir()
                (directory / "RFM_Leakage_data.txt").write_text(
                    "500\n" * 1000, encoding="utf-8")
                kwargs["stdout"].write("1\t1000\t1\t0\t\n")
                return subprocess.CompletedProcess(cmd, 0)

            self.assertEqual(self.run_driver(root, [
                "--secondary-end", "1", "--sweep-repeats", "1",
            ], execute), 2)
            records = self.read_summary(root)
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["status"], "ok")
            self.assertEqual(records[0]["samples"], "1000")

    def test_partial_activation_failure(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)

            def execute(cmd, **kwargs):
                Path(cmd[3]).write_text(
                    "primary,num_activations,repeat,latency_cycles\n"
                    "0,1,1,600\n", encoding="utf-8")
                kwargs["stderr"].write("CUDA launch failed\n")
                return subprocess.CompletedProcess(cmd, 1)

            self.assertEqual(self.run_driver(root, ["--subbank-rows", "5"], execute), 1)
            records = self.read_summary(root)
            self.assertEqual(len(records), 2)
            self.assertTrue(all(r["status"] == "failed" for r in records))
            self.assertEqual(records[0]["samples"], "1")
            self.assertEqual(records[1]["samples"], "0")
            self.assertIn("did not produce", records[1]["error"])

    def test_launch_failure_records_all_expected_runs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.assertEqual(self.run_driver(
                root, ["--subbank-rows", "5"], OSError("Cannot execute")), 2)
            records = self.read_summary(root)
            self.assertEqual(len(records), 2)
            self.assertTrue(all(r["returncode"] == "-1" for r in records))
            self.assertTrue(all(r["status"] == "failed" for r in records))

    def test_time_elements_is_forwarded_and_validated(self):
        for samples, expected in ((4, "ok"), (3, "failed")):
            with self.subTest(samples=samples), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                commands = []

                def execute(cmd, **kwargs):
                    commands.append(cmd)
                    directory = Path(cmd[6]) / (
                        "primary_00000_secondary_00001_loads_01000_repeat_01")
                    directory.mkdir()
                    (directory / "RFM_Leakage_data.txt").write_text(
                        "500\n" * samples, encoding="utf-8")
                    kwargs["stdout"].write("1\t1000\t1\t0\t\n")
                    return subprocess.CompletedProcess(cmd, 0)

                code = self.run_driver(root, [
                    "--secondary-end", "1", "--sweep-repeats", "1",
                    "--time-elements", "4",
                ], execute)
                self.assertEqual(commands[0][-2:], ["--time-elements", "4"])
                self.assertEqual(code, 1 if expected == "failed" else 2)
                records = self.read_summary(root)
                self.assertEqual(records[0]["status"], expected)
                if expected == "failed":
                    self.assertIn("Expected 4 latency samples, found 3", records[0]["error"])

    def test_pause_and_timestamps_are_forwarded_and_smids_recorded(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            commands = []

            def execute(cmd, **kwargs):
                commands.append(cmd)
                if len(commands) > 1:
                    Path(cmd[3]).write_text(
                        "primary,num_activations,repeat,latency_cycles\n"
                        "0,1,1,600\n0,1,2,700\n", encoding="utf-8")
                    return subprocess.CompletedProcess(cmd, 0)
                for secondary, smids in ((1, (0, 2)), (2, (3, 3))):
                    directory = Path(cmd[6]) / (
                        f"primary_00000_secondary_{secondary:05d}_loads_01000_repeat_01")
                    directory.mkdir()
                    values = [2000] * 6 if secondary == 2 else [500] * 6
                    (directory / "RFM_Leakage_data.txt").write_text(
                        "\n".join(map(str, values)), encoding="utf-8")
                    (directory / "RFM_access_timestamps.csv").write_text(
                        "role,access_index,virtual_address,smid,start_clock,end_clock,"
                        "latency_cycles,interval_kind\n"
                        f"primary,0,0x1,{smids[0]},1,2,1,x\n"
                        f"secondary,0,0x2,{smids[1]},1,2,1,x\n", encoding="utf-8")
                    kwargs["stdout"].write(f"{secondary}\t1000\t1\t0\t\n")
                return subprocess.CompletedProcess(cmd, 0)

            self.run_driver(root, [
                "--secondary-end", "2", "--sweep-repeats", "1", "--time-elements", "6",
                "--sweep-pause-ms", "250", "--log-timestamps",
            ], execute)
            self.assertIn("--pause-ms", commands[0])
            self.assertEqual(commands[0][commands[0].index("--pause-ms") + 1], "250")
            self.assertEqual(commands[0][-1], "--log-timestamps")
            records = self.read_summary(root)
            self.assertEqual([(r["spikes"], r["primary_smid"], r["secondary_smid"])
                              for r in records[:2]], [("0", "0", "2"), ("6", "3", "3")])
            self.assertTrue(records[1]["timestamps"])

    def test_incomplete_sweep_is_not_reported_as_success(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)

            def execute(cmd, **kwargs):
                return subprocess.CompletedProcess(cmd, 0)

            self.assertEqual(self.run_driver(root, [
                "--secondary-end", "2", "--sweep-repeats", "1",
            ], execute), 1)
            records = self.read_summary(root)
            self.assertEqual(len(records), 2)
            self.assertTrue(all(r["status"] == "failed" for r in records))
            self.assertTrue(all("did not report" in r["error"] for r in records))


if __name__ == "__main__":
    unittest.main()
