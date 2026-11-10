import argparse
import csv
import json
import tempfile
import unittest
from pathlib import Path

from run_row_interference import (analyze, candidate_groups, classify_pairs, clusters,
                                  prepare, repeat_ci, summary)


def agg(mode, a, b, median, low, high):
    return dict(mode=mode, row_a=a, row_b=b, pause_every=0, pause_ns=0,
                mean_repeat_median=median, ci95_low=low, ci95_high=high, held_out_repeats=4)


class GroupingTests(unittest.TestCase):
    def aggregate(self, high_pairs, overlap_pairs=()):
        records = [agg("saved_same_row", r, r, 100, 95, 105) for r in range(4)]
        for a, b in [(a, b) for a in range(4) for b in range(4) if a != b]:
            key = tuple(sorted((a, b)))
            if key in high_pairs:
                records.append(agg("saved_different_row", a, b, 200, 190, 210))
            elif key in overlap_pairs:
                records.append(agg("saved_different_row", a, b, 104, 100, 130))
            else:
                records.append(agg("saved_different_row", a, b, 100, 96, 104))
        return records

    def test_two_clean_groups(self):
        labels = classify_pairs(self.aggregate({(0, 1), (2, 3)}))
        result = candidate_groups([0, 1, 2, 3], labels)
        self.assertTrue(result["informative"])
        self.assertEqual([g["rows"] for g in result["groups"]
                          if g["status"] == "candidate_group"], [[0, 1], [2, 3]])

    def test_non_clique_is_not_forced_into_group(self):
        labels = classify_pairs(self.aggregate({(0, 1), (1, 2)}, overlap_pairs={(0, 2)}))
        self.assertEqual({p["label"] for p in labels if (p["row_a"], p["row_b"]) == (0, 2)},
                         {"inconclusive"})
        groups = candidate_groups([0, 1, 2, 3], labels)["groups"]
        self.assertIn(dict(rows=[0, 1, 2], status="inconsistent_not_a_group"), groups)

    def test_direction_disagreement_is_inconclusive(self):
        records = self.aggregate(set())
        for r in records:
            if (r["row_a"], r["row_b"]) == (0, 1):
                r.update(mean_repeat_median=200, ci95_low=190, ci95_high=210)
        label = next(p for p in classify_pairs(records) if (p["row_a"], p["row_b"]) == (0, 1))
        self.assertEqual(label["label"], "inconclusive")

    def test_flat_result_is_uninformative(self):
        result = candidate_groups([0, 1, 2, 3], classify_pairs(self.aggregate(set())))
        self.assertFalse(result["informative"])
        self.assertTrue(all(g["status"] == "singleton_no_elevated_pair"
                            for g in result["groups"]))


class RowInterferenceTests(unittest.TestCase):
    def test_statistics(self):
        self.assertEqual(summary([1, 2, 3])["median"], 2)
        self.assertEqual(summary([1, 2, 3])["mad"], 1)
        self.assertEqual(repeat_ci([7, 7, 7]), (7, 7))

    def test_clusters_split_at_pause(self):
        samples = [dict(load_cycles=x, pause_elapsed_ns=p)
                   for x, p in [(20, 0), (20, 0), (20, 10), (1, 0), (20, 0)]]
        self.assertEqual([len(x) for x in clusters(samples, 10)], [2, 1, 1])

    def fixture(self, root):
        row_set = root / "rows.txt"
        row_set.write_text("0 128\n256 384\n")
        return argparse.Namespace(out=root / "experiment", row_set=row_set,
                                  rows=[0, 1], size_gib=6, stage="pairs",
                                  repeats=3, samples=8, seed=42,
                                  budgets=[2], wait_ns=[1000])

    def test_prepare_preserves_offsets_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            args = self.fixture(Path(directory))
            prepare(args)
            manifest = json.loads((args.out / "manifest.json").read_text())
            self.assertEqual(manifest["allocation_bytes"], 6 * 2**30)
            self.assertEqual(len(manifest["jobs"]), 18)
            self.assertEqual(manifest["placement"], "unverified_saved_offsets")
            with self.assertRaises(FileExistsError):
                prepare(args)

    def test_reject_invalid_row(self):
        with tempfile.TemporaryDirectory() as directory:
            args = self.fixture(Path(directory))
            args.rows = [0, -1]
            with self.assertRaises(ValueError):
                prepare(args)

    def test_synthetic_analysis_and_censoring(self):
        with tempfile.TemporaryDirectory() as directory:
            args = self.fixture(Path(directory))
            args.stage = "recovery"
            prepare(args)
            jobs = json.loads((args.out / "manifest.json").read_text())["jobs"]
            columns = ["job", "sample", "requested_loads", "start_ns", "end_ns",
                       "load_cycles", "pause_elapsed_ns"]
            with (args.out / "samples.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=columns)
                writer.writeheader()
                for job in jobs:
                    for i in range(job["samples"]):
                        writer.writerow(dict(job=job["id"], sample=i, requested_loads=i+1,
                                             start_ns=100000+i*2000, end_ns=100100+i*2000,
                                             load_cycles=300 if i == 7 and
                                             job["mode"] == "saved_different_row" else 100,
                                             pause_elapsed_ns=1000 if i and i % 2 == 0 else 0))
            analyze(args)
            for name in ("pair_matrix", "distributions", "trace", "pause_response",
                         "recurrence", "repressure"):
                self.assertGreater((args.out / f"{name}.png").stat().st_size, 0)
            with (args.out / "recovery.csv").open() as stream:
                recovery = list(csv.DictReader(stream))
            self.assertTrue(any(r["right_censored"] == "1" for r in recovery))
            self.assertTrue(any(r["first_exceedance_requested_loads"] == "2" for r in recovery))
            with (args.out / "samples.csv").open("a") as stream:
                stream.write("999,0,1,1,2,100,0\n")
            with self.assertRaises(ValueError):
                analyze(args)

    def test_pairs_stage_writes_group_report(self):
        with tempfile.TemporaryDirectory() as directory:
            args = self.fixture(Path(directory))
            prepare(args)
            jobs = json.loads((args.out / "manifest.json").read_text())["jobs"]
            columns = ["job", "sample", "requested_loads", "start_ns", "end_ns",
                       "load_cycles", "pause_elapsed_ns"]
            with (args.out / "samples.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=columns)
                writer.writeheader()
                for job in jobs:
                    for i in range(job["samples"]):
                        writer.writerow(dict(job=job["id"], sample=i, requested_loads=i+1,
                                             start_ns=i*1000, end_ns=i*1000+100,
                                             load_cycles=300 if job["mode"] ==
                                             "saved_different_row" else 100,
                                             pause_elapsed_ns=0))
            analyze(args)
            grouping = json.loads((args.out / "candidate_groups.json").read_text())
            self.assertFalse(grouping["informative"])
            self.assertEqual(grouping["groups"],
                             [dict(rows=[0, 1], status="uniform_elevation_no_contrast")])
            self.assertIn("not verified physical sub-banks", grouping["interpretation"])
            with (args.out / "pair_classification.csv").open() as stream:
                self.assertEqual(list(csv.DictReader(stream))[0]["label"], "elevated")


if __name__ == "__main__":
    unittest.main()
