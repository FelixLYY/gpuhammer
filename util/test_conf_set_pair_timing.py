import contextlib
import ast
import io
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest
import math
import re
from itertools import zip_longest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]


class TimingRunnerTests(unittest.TestCase):
    def run_runner(self, extra):
        process = unittest.mock.Mock()
        process.returncode = 0
        with patch.dict(os.environ, HAMMER_ROOT=str(ROOT)), \
                patch.object(sys, "argv", ["run_timing_task.py", "conf_set", *extra]), \
                patch("subprocess.Popen", return_value=process) as popen, \
                contextlib.redirect_stderr(io.StringIO()), \
                self.assertRaises(SystemExit) as stopped:
            runpy.run_path(str(ROOT / "util" / "run_timing_task.py"), run_name="__main__")
        return stopped.exception.code, popen

    def test_pair_timing_argument_preserves_spaces(self):
        code, popen = self.run_runner(["--pair-timing-file", "output folder/pairs.txt"])
        self.assertEqual(code, 0)
        command = popen.call_args.args[0]
        self.assertEqual(len(command), 15)
        self.assertEqual(command[-1], "output folder/pairs.txt")
        self.assertEqual(command[11:14], ["0", "512", "80"])
        self.assertNotIn("shell", popen.call_args.kwargs)

    def test_existing_invocation_has_no_extra_argument(self):
        code, popen = self.run_runner([])
        self.assertEqual(code, 0)
        self.assertEqual(len(popen.call_args.args[0]), 14)

    def test_self_timing_arguments(self):
        code, popen = self.run_runner(
            ["--pair-timing-file", "pairs.txt", "--self-timing-file", "self.txt"])
        self.assertEqual(code, 0)
        self.assertEqual(popen.call_args.args[0][-2:], ["pairs.txt", "self.txt"])

    def test_self_timing_requires_pairs(self):
        code, popen = self.run_runner(["--self-timing-file", "self.txt"])
        self.assertEqual(code, 2)
        popen.assert_not_called()

    def test_confirmations_rejected_before_launch(self):
        code, popen = self.run_runner(
            ["--pair-timing-file", "pairs.txt", "--confirm-runs", "5"])
        self.assertEqual(code, 2)
        popen.assert_not_called()


@unittest.skipUnless(shutil.which("g++"), "requires a C++ compiler")
class ClassificationTimingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.work = Path(cls.temp.name)
        source = cls.work / "conf_set_main.cu"
        shutil.copyfile(ROOT / "src" / "re_gddr" / source.name, source)
        # Compile the real CLI against deterministic measurements, without CUDA.
        (cls.work / "drama_conflict_prober.cuh").write_text(r"""
#include <cstdint>
#include <fstream>
#include <stdexcept>
inline void cudaDeviceSynchronize() {}
namespace re_gddr {
class ConflictProber {
  uint64_t first = 0, second = 0;
  unsigned candidate_self_calls = 0;
public:
  ConflictProber(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t) {}
  void set_addr_lst_host(uint64_t idx, uint64_t offset) {
    (idx == 0 ? first : second) = offset;
  }
  uint64_t repeat_n_addr_exp() {
    if (first == second) {
      if (first == 512 && ++candidate_self_calls > 1)
        throw std::runtime_error("candidate self timing measured twice");
      if (first == 256) return 280;
      if (first == 512) return 300;
      if (first == 768) return 320;
      if (first == 1024) return 279;
      return 290;
    }
    if (first != 0) throw std::runtime_error("reference not reset");
    switch (second) {
      case 256: return 314;
      case 512: return 330;
      case 768: return 335;
      case 1024: return 280;
      default: throw std::runtime_error("unexpected pair");
    }
  }
  template <typename F> void loop_range(F f) {
    for (uint64_t offset = 0; offset < 1280; offset += 256) f(offset);
  }
};
}
""")
        cls.binary = cls.work / "conf_set"
        subprocess.run(["g++", "-std=c++17", "-Wall", "-Wextra", "-Werror",
                        "-x", "c++", str(source), "-o", str(cls.binary)],
                       check=True, capture_output=True, text=True)

    def run_scan(self, pair_file=None, confirm_runs=0, self_file=None):
        offsets = self.work / "offsets.txt"
        command = [str(self.binary), "2048", "1280", "10", "256", "24", "0",
                   str(offsets), "10", "0", "0", str(confirm_runs), "512", "80"]
        if pair_file is not None:
            command.append(str(pair_file))
        if self_file is not None:
            command.append(str(self_file))
        return subprocess.run(command, capture_output=True, text=True), offsets

    def test_self_trace_reuses_classification_measurement(self):
        pairs, selfs = self.work / "pairs.txt", self.work / "self.txt"
        result, offsets = self.run_scan(pairs, self_file=selfs)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(selfs.read_text().splitlines(), ["290", "280", "300", "320", "279"])
        self.assertEqual(pairs.read_text().splitlines(), ["290", "314", "330", "335", "280"])
        self.assertEqual(offsets.read_text(), "512\n")
        self.assertIn("Self-timing output: classification scan", result.stdout)

    def test_invalid_self_path_fails(self):
        result, _ = self.run_scan(self.work / "pairs.txt",
                                  self_file=self.work / "missing" / "self.txt")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Unable to open self-timing", result.stderr)

    def test_duplicate_self_path_fails(self):
        pairs = self.work / "pairs.txt"
        result, _ = self.run_scan(pairs, self_file=pairs)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("distinct file", result.stderr)

    def test_exact_pair_trace_and_cutoff(self):
        pairs = self.work / "pair timings.txt"
        result, offsets = self.run_scan(pairs)
        self.assertEqual(result.returncode, 0, result.stderr)
        values = [int(x) for x in pairs.read_text().splitlines()]
        accepted = [int(x) for x in offsets.read_text().splitlines()]
        self.assertEqual(values, [290, 314, 330, 335, 280])
        self.assertEqual(accepted, [512])
        self.assertTrue(all(values[offset // 256] > 314 for offset in accepted))
        self.assertIn("Pair-latency candidates: 2", result.stdout)
        self.assertIn("Accepted candidates: 1", result.stdout)

    def test_no_trace_preserves_classification(self):
        result, offsets = self.run_scan()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(offsets.read_text(), "512\n")

    def test_invalid_trace_path_fails(self):
        result, _ = self.run_scan(self.work / "missing" / "pairs.txt")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Unable to open pair-timing output", result.stderr)

    def test_same_output_path_fails(self):
        result, _ = self.run_scan(self.work / "offsets.txt")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("must differ", result.stderr)

    def test_confirmations_with_trace_fail(self):
        result, _ = self.run_scan(self.work / "pairs.txt", confirm_runs=5)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("requires confirm_runs=0", result.stderr)

    @unittest.skipUnless(os.name == "posix" and Path("/dev/full").exists(),
                         "requires /dev/full")
    def test_trace_write_failure_is_reported(self):
        result, _ = self.run_scan("/dev/full")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Failed to write scan output", result.stderr)


@unittest.skipUnless(os.name == "posix" and shutil.which("bash"), "requires Bash on Linux/WSL")
class FigureRunnerTests(unittest.TestCase):
    def test_pipeline_and_failure_propagation(self):
        for root_setting, fail in (("explicit", ""), ("unset", ""), ("empty", ""),
                                   ("unset", "conf_set"), ("unset", "import")):
            with self.subTest(root_setting=root_setting, fail=fail), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp) / "root with spaces"
                script_dir = root / "data_scripts" / "fig5_6_4060"
                script_dir.mkdir(parents=True)
                shutil.copyfile(ROOT / "run_fig5_6_4060.sh", root / "run_fig5_6_4060.sh")
                shutil.copyfile(ROOT / "data_scripts" / "fig5_6_4060" / "execute_fig5_6_4060.sh",
                                script_dir / "execute_fig5_6_4060.sh")
                bin_dir = root / "bin"
                bin_dir.mkdir()
                for name in ("cmake", "sleep", "python3"):
                    executable = bin_dir / name
                    executable.write_text(
                        '#!/bin/bash\nprintf "%s\\n" "$*" >> "$CALLS"\n'
                        'if [[ "$0" == */python3 && -n "$FAIL" && " $* " == *" $FAIL "* ]]; then exit 7; fi\n')
                    executable.chmod(0o755)
                calls = root / "calls.txt"
                env = dict(os.environ, HAMMER_ROOT=str(root), CALLS=str(calls),
                           FAIL=fail, PATH=str(bin_dir) + os.pathsep + os.environ["PATH"])
                if root_setting == "unset":
                    env.pop("HAMMER_ROOT")
                elif root_setting == "empty":
                    env["HAMMER_ROOT"] = ""
                result = subprocess.run(["bash", str(root / "run_fig5_6_4060.sh")],
                                        cwd=tmp, env=env, capture_output=True, text=True, timeout=15)
                commands = calls.read_text().splitlines()
                self.assertIn("import matplotlib.pyplot; import numpy", commands[0])
                if fail == "import":
                    self.assertEqual(result.returncode, 1)
                    self.assertEqual(len(commands), 1)
                    self.assertIn("Activate your plotting environment", result.stderr)
                    self.assertFalse((root / "results").exists())
                    continue
                self.assertIn("--target conf_set", commands[1])
                self.assertIn("--pair-timing-file", commands[2])
                self.assertIn("CONFLICT_TIMING.txt", commands[2])
                self.assertIn("--self-timing-file", commands[2])
                self.assertIn("BASE_TIMING.txt", commands[2])
                if fail:
                    self.assertEqual(result.returncode, 7, result.stdout + result.stderr)
                    self.assertEqual(len(commands), 3)
                else:
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    gt_calls = [c for c in commands if " gt " in c]
                    self.assertEqual(gt_calls, [])
                    self.assertEqual(sum("plot_fig" in c for c in commands), 3)


class FigureFilterTests(unittest.TestCase):
    def setUp(self):
        source = ROOT / "plot_scripts" / "plot_fig5b_4060.py"
        tree = ast.parse(source.read_text())
        functions = ast.Module(body=[node for node in tree.body
                                     if isinstance(node, ast.FunctionDef)], type_ignores=[])
        self.scope = dict(math=math, re=re, zip_longest=zip_longest,
                          all_addresses=[], actual_conflicts=[],
                          max_delay=-1, min_delay=math.inf)
        exec(compile(functions, str(source), "exec"), self.scope)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.work = Path(self.temp.name)

    def test_metadata_uses_initial_baseline_and_tolerance(self):
        log = self.work / "log"
        log.write_text("(conf-set): Self-timing output: classification scan\n"
                       "(conf-set): Base delay: 295 ns\n"
                       "(conf-set): Final base delay: 280 ns\n"
                       "(conf-set): Self-timing tolerance: 7 ns\n")
        read = self.scope["read_classification_reference"]
        self.assertEqual(read(log), (295, 7))
        log.write_text("(conf-set): Base delay: 295 ns\n")
        with self.assertRaisesRegex(ValueError, "rerun"):
            read(log)

    def test_filter_inclusive_boundaries_and_empty_conflict_set(self):
        pairs, selfs, conflicts = (self.work / name for name in ("pairs", "selfs", "conflicts"))
        pairs.write_text("330\n331\n332\n333\n340\n")
        selfs.write_text("285\n305\n284\n306\n295\n")
        conflicts.write_text("")
        self.scope["initialize_data"](pairs, selfs, conflicts, 295, 10)
        self.assertEqual(self.scope["all_addresses"], [330, 331, 340])
        self.assertEqual(self.scope["actual_conflicts"], [])

    def test_classified_entries_and_rejected_high_pair(self):
        pairs, selfs, conflicts = (self.work / name for name in ("pairs", "selfs", "conflicts"))
        pairs.write_text("330\n350\n290\n")
        selfs.write_text("300\n320\n290\n")
        conflicts.write_text("0\n")
        self.scope["initialize_data"](pairs, selfs, conflicts, 290, 10)
        self.assertEqual(self.scope["actual_conflicts"], [330])
        self.assertEqual(self.scope["all_addresses"], [290])

    def test_mismatched_traces_fail(self):
        pairs, selfs, conflicts = (self.work / name for name in ("pairs", "selfs", "conflicts"))
        pairs.write_text("330\n331\n")
        selfs.write_text("290\n")
        conflicts.write_text("")
        with self.assertRaisesRegex(ValueError, "different lengths"):
            self.scope["initialize_data"](pairs, selfs, conflicts, 290, 10)


if __name__ == "__main__":
    unittest.main()
