import json
from pathlib import Path
import tempfile
import unittest

from src.models.transition_model.pipelines.report import (
    STATE_ONLY_RUN,
    TRANSITION_RUN,
    Results,
    build_report,
    object_overlap_comparison,
    paired_comparison,
)


SEEDS = (42, 43, 44)


def write_run(result_dir: Path, run: str, seed: int, ranks: dict[str, tuple]) -> None:
    """Write per-query ranks and the matching metrics JSON for one run."""
    with (result_dir / f"per_query_{run}_seed{seed}.jsonl").open("w", encoding="utf-8") as handle:
        for query_id, (full, hard, contrast) in ranks.items():
            handle.write(json.dumps({"query_id": query_id, "full_rank": full,
                                     "hard_negative_rank": hard, "action_contrast_rank": contrast}) + "\n")
    result = {"best_epoch": 3}
    for index, setting in enumerate(("full", "hard_negative", "action_contrast")):
        values = [r[index] for r in ranks.values() if r[index] is not None]
        result[setting] = {
            "recall@1": sum(v == 1 for v in values) / len(values),
            "mrr": sum(1 / v for v in values) / len(values),
        }
    (result_dir / f"{run}_seed{seed}.json").write_text(json.dumps(result), encoding="utf-8")


class ReportTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.result_dir = Path(self.tmp.name)
        # The transition model ranks the action-contrast target first for every query; the states-only model for half of them.
        transition = {f"q{i}": (2, 1, 1 if i < 40 else None) for i in range(50)}
        state_only = {f"q{i}": (2, 1, (1 if i % 2 else 2) if i < 40 else None) for i in range(50)}
        for seed in SEEDS:
            write_run(self.result_dir, TRANSITION_RUN, seed, transition)
            write_run(self.result_dir, STATE_ONLY_RUN, seed, state_only)

    def tearDown(self):
        self.tmp.cleanup()

    def test_paired_comparison(self):
        comparison = paired_comparison(Results([self.result_dir]), seeds=SEEDS, samples=200)
        contrast = comparison["settings"]["action_contrast"]
        self.assertEqual(contrast["num_queries"], 40)
        self.assertAlmostEqual(contrast["recall@1"]["difference"], 50.0)
        self.assertTrue(contrast["recall@1"]["criterion_met"])
        for seed in SEEDS:
            bootstrap = contrast["recall@1"]["bootstrap"][str(seed)]
            self.assertAlmostEqual(bootstrap["difference"], 50.0)
            self.assertGreater(bootstrap["ci95"][0], 0)
        full = comparison["settings"]["full"]["recall@1"]
        self.assertEqual(full["difference"], 0.0)
        self.assertFalse(full["criterion_met"])

    def test_later_folder_replaces_earlier(self):
        later = self.result_dir / "later"
        later.mkdir()
        (later / f"{TRANSITION_RUN}_seed42.json").write_text(json.dumps({"full": {"mrr": 0.5}}), encoding="utf-8")
        runs = Results([self.result_dir, later]).runs(TRANSITION_RUN)
        self.assertEqual([r["full"]["mrr"] for r in runs][0], 0.5)
        self.assertEqual(len(runs), 3)

    def test_build_report_writes_tables(self):
        output_dir = self.result_dir / "generated"
        build_report(self.result_dir, output_dir, samples=200)
        for name in ("numbers.tex", "tab_main.tex", "tab_paired.tex", "tab_bytype.tex",
                     "tab_ablation.tex", "tab_reverse.tex"):
            self.assertTrue((output_dir / name).exists(), name)
        self.assertFalse((output_dir / "sec_errors.tex").exists())
        numbers = (output_dir / "numbers.tex").read_text(encoding="utf-8")
        self.assertIn(r"\newcommand{\DeltaAcRone}{+50.00}", numbers)
        self.assertIn(r"\newcommand{\DeltaAcRoneLowFortytwo}", numbers)
        self.assertTrue((self.result_dir / "transition_vs_state_only_paired_bootstrap.json").exists())

    def add_overlap(self, accuracy: dict[str, dict[str, float]], counts=(2, 1, 7)) -> None:
        """Add by_object_overlap and the opposite_action block to every saved run."""
        keys = ("same_primary_object", "other_shared_object", "no_shared_object")
        for run in (TRANSITION_RUN, STATE_ONLY_RUN):
            for seed in SEEDS:
                path = self.result_dir / f"{run}_seed{seed}.json"
                result = json.loads(path.read_text(encoding="utf-8"))
                block = {k: {"pairwise_accuracy": accuracy[run][k], "num_negatives": n, "num_queries": n}
                         for k, n in zip(keys, counts)}
                total = sum(accuracy[run][k] * n for k, n in zip(keys, counts)) / 10
                result["action_contrast"]["by_object_overlap"] = block
                result["action_contrast"]["by_negative_type"] = {
                    "opposite_action": {"pairwise_accuracy": total, "num_negatives": 10, "num_queries": 4}
                }
                path.write_text(json.dumps(result), encoding="utf-8")

    def test_object_overlap_comparison(self):
        self.assertIsNone(object_overlap_comparison(Results([self.result_dir]), seeds=SEEDS))
        self.add_overlap({
            TRANSITION_RUN: {"same_primary_object": 0.9, "other_shared_object": 0.8, "no_shared_object": 1.0},
            STATE_ONLY_RUN: {"same_primary_object": 0.8, "other_shared_object": 0.8, "no_shared_object": 0.9},
        })
        comparison = object_overlap_comparison(Results([self.result_dir]), seeds=SEEDS)
        same = comparison["subgroups"]["same_primary_object"]
        self.assertEqual(same["num_negatives"], 2)
        self.assertAlmostEqual(same["state_only"]["mean"], 80.0)
        self.assertAlmostEqual(same["transition"]["mean"], 90.0)
        self.assertAlmostEqual(same["difference_pp"], 10.0)
        self.assertAlmostEqual(comparison["subgroups"]["other_shared_object"]["difference_pp"], 0.0)
        self.assertAlmostEqual(comparison["all"]["difference_pp"], 9.0)

        output_dir = self.result_dir / "generated"
        build_report(self.result_dir, output_dir, samples=50)
        self.assertTrue((output_dir / "tab_overlap.tex").exists())
        self.assertIn(r"\newcommand{\TransitionAcPairPrimary}{90.0}", (output_dir / "numbers.tex").read_text())
        table = (self.result_dir / "action_contrast_object_overlap.md").read_text(encoding="utf-8")
        self.assertIn("| Same primary object | 2 | 2 | 80.0 ± 0.0 | 90.0 ± 0.0 | +10.0 |", table)
        self.assertTrue((self.result_dir / "action_contrast_object_overlap.json").exists())

    def test_object_overlap_counts_must_add_up(self):
        accuracy = {k: 0.5 for k in ("same_primary_object", "other_shared_object", "no_shared_object")}
        self.add_overlap({TRANSITION_RUN: accuracy, STATE_ONLY_RUN: accuracy}, counts=(2, 1, 6))
        with self.assertRaises(ValueError):
            object_overlap_comparison(Results([self.result_dir]), seeds=SEEDS)

    def test_saved_metrics_must_match(self):
        path = self.result_dir / f"{TRANSITION_RUN}_seed42.json"
        result = json.loads(path.read_text(encoding="utf-8"))
        result["action_contrast"]["recall@1"] = 0.1
        path.write_text(json.dumps(result), encoding="utf-8")
        with self.assertRaises(ValueError):
            build_report(self.result_dir, self.result_dir / "generated", samples=50)


if __name__ == "__main__":
    unittest.main()
