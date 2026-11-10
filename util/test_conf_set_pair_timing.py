import contextlib
import io
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest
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
public:
  ConflictProber(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t) {}
  void set_addr_lst_host(uint64_t idx, uint64_t offset) {
    (idx == 0 ? first : second) = offset;
  }
  uint64_t repeat_n_addr_exp() {
    if (first == second) return first == 768 ? 320 : 290;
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

    def run_scan(self, pair_file=None, confirm_runs=0):
        offsets = self.work / "offsets.txt"
        command = [str(self.binary), "2048", "1280", "10", "256", "24", "0",
                   str(offsets), "10", "0", "0", str(confirm_runs), "512", "80"]
        if pair_file is not None:
            command.append(str(pair_file))
        return subprocess.run(command, capture_output=True, text=True), offsets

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
                if fail:
                    self.assertEqual(result.returncode, 7, result.stdout + result.stderr)
                    self.assertEqual(len(commands), 3)
                else:
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    gt_calls = [c for c in commands if " gt " in c]
                    self.assertEqual(len(gt_calls), 1)
                    self.assertIn(" gt --same ", gt_calls[0])
                    self.assertEqual(sum("plot_fig" in c for c in commands), 3)


if __name__ == "__main__":
    unittest.main()
