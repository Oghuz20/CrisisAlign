import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src import artifacts, metrics, rescore
from src.config import CLASSES, ROOT

CPU = ROOT / "runs/disagreement/v2/multimodal_seed42-34631196455259ac"
SWAP = ROOT / "runs/disagreement/v2/multimodal_swap0.25_seed42-b62a47defaba44da"
GPU = ROOT / "runs/disagreement/v2/multimodal_seed42-97ef3b3f118e5d40"
OVERLAP = ROOT / "report/diagnostics/rare-image-42/analysis.json"


class ScoringTests(unittest.TestCase):
    def test_softmax_stable_under_extreme_offsets(self):
        logits = np.array([[10000., 10001., 9999.], [-10000., -9999., -10001.]])
        probs = metrics.softmax(logits)
        np.testing.assert_allclose(probs.sum(1), [1, 1])
        np.testing.assert_allclose(probs[0], probs[1])

    def test_score_formula_and_real_per_row_availability(self):
        outputs = {"text": np.zeros((4, 5)), "image": np.zeros((4, 5)),
                   "agree": np.array([0., 1e20, -1e20, 0.])}
        scores = metrics.disagreement_scores(outputs, [True, False, True, False], [True, True, False, False])
        np.testing.assert_allclose(scores["learned"], [.5, 0., 1., .5])
        np.testing.assert_allclose(scores["label_derived"], [.8] * 4)
        np.testing.assert_allclose(scores["hard_argmax"], [0] * 4)
        np.testing.assert_allclose(scores["hybrid"], [.8, 0., 1., .5])

    def test_strict_threshold_and_tie_break_use_distinct_rules(self):
        ids = [("2", "a"), ("1", "a"), ("3", "a"), ("4", "a")]
        positive = np.array([False, True, False, True])
        scores = np.array([.5, .5, .5, .9])
        result, _ = rescore.rank_metrics(scores, positive, ids)
        self.assertEqual(result["alert_count"], 1)
        self.assertEqual(result["budget_50_tp"], 2)
        self.assertEqual(result["budget_50_recall"], 1.)
        self.assertAlmostEqual(result["ap"], .75)
        self.assertAlmostEqual(result["auroc"], .75)
        order = [3, 1, 0, 2]
        shuffled, _ = rescore.rank_metrics(scores[order], positive[order], [ids[i] for i in order])
        self.assertEqual(shuffled, result)

    def test_weighted_report_identity_preserves_run_naming(self):
        control, _ = artifacts.training_config(["--model", "multimodal"])
        weighted = {**control, "image_class_weighting": "capped-sqrt"}
        self.assertEqual(artifacts.model_name(control), artifacts.model_name(weighted))
        self.assertNotEqual(artifacts.report_model_name(control), artifacts.report_model_name(weighted))


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.arrays = {
            "text": np.zeros((2, 5)), "image": np.zeros((2, 5)), "agree": np.zeros(2),
            "y_text_label": np.array([0, 1]), "y_image_label": np.array([1, 1]), "y_agree": np.array([0, 1]),
            "tweet_id": np.array(["10", "11"]), "image_id": np.array(["10_0", "11_0"]),
            "class_order": np.array(CLASSES), "has_text": np.array([1, 0]), "has_image": np.array([1, 1]),
        }

    def test_row_alignment_is_keyed(self):
        correct, _ = rescore.validate_predictions(self.arrays, "clean", None)
        shuffled = {k: v if k == "class_order" else v[::-1] for k, v in self.arrays.items()}
        same, _ = rescore.validate_predictions(shuffled, "clean", None)
        self.assertEqual(correct, same)
        changed, _ = rescore.validate_predictions(
            {**self.arrays, "image_id": np.array(["10_0", "11_1"])}, "clean", None)
        self.assertNotEqual(correct, changed)
        with self.assertRaisesRegex(ValueError, "duplicate row IDs"):
            rescore.validate_predictions(
                {**self.arrays, "tweet_id": np.array(["10", "10"]), "image_id": np.array(["a", "a"])},
                "clean", None)

    def test_rejects_bad_schema(self):
        for updates, pattern in [
            ({"agree": None}, "agree logits"),
            ({"text": np.full((2, 5), np.nan)}, "text logits"),
            ({"image": np.zeros((2, 4))}, "image logits"),
            ({"class_order": np.array(CLASSES[::-1])}, "class order"),
            ({"y_agree": np.array([1, 1])}, "category equality"),
            ({"has_text": np.array([1, 2])}, "availability"),
        ]:
            with self.subTest(pattern=pattern), self.assertRaisesRegex(ValueError, pattern):
                rescore.validate_predictions({**self.arrays, **updates}, "clean", None)

    def test_reproduces_cpu_checkpoints_and_overlap(self):
        rows, _ = rescore.rescore_runs([CPU, SWAP], "all", OVERLAP)
        expected = {
            (CPU.name, "classification"): (3, .7981, .8359, 35),
            (CPU.name, "warning"): (2, .8029, .8446, 24),
            (SWAP.name, "classification"): (2, .7968, .8401, 22),
            (SWAP.name, "warning"): (2, .7968, .8401, 22),
        }
        clean = {(r["run_id"], r["objective"], r["method"]): r for r in rows
                 if r["condition"] == "clean" and r["subset"] == "full"}
        for key, (epoch, learned, labels, critical) in expected.items():
            row = clean[(*key, "learned")]
            self.assertEqual(row["epoch"], epoch)
            self.assertEqual(row["image_critical_tp"], critical)
            self.assertAlmostEqual(row["ap"], learned, places=4)
            self.assertAlmostEqual(clean[(*key, "label_derived")]["ap"], labels, places=4)
            self.assertEqual(clean[(*key, "hybrid")]["ap"], clean[(*key, "label_derived")]["ap"])
        self.assertEqual({r["rows"] for r in rows if r["subset"] != "full"}, {2189})
        missing = [r for r in rows if r["condition"] == "text_missing" and r["run_id"] == CPU.name]
        by_key = {(r["objective"], r["method"]): r["ap"] for r in missing}
        self.assertEqual(by_key["classification", "learned"], by_key["classification", "hybrid"])

    def test_pair_rejects_different_recipient_ids(self):
        load = rescore.load_arrays

        def changed_ids(path):
            arrays = load(path)
            if path.parent.name == "warning" and path.name == "pred_val_clean.npz":
                arrays["image_id"][0] = "unknown_0"
            return arrays

        with (patch.object(rescore, "load_arrays", side_effect=changed_ids),
              self.assertRaisesRegex(ValueError, "do not align")):
            rescore.rescore_runs([CPU], "all", None)

    def test_report_without_weights_and_reject_test_option(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(rescore, "ROOT", Path(tmp)), patch.object(
                    rescore, "rescore_runs", wraps=rescore.rescore_runs):
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    rescore.main(["--run-dir", str(CPU), "--tag", "example", "--split", "test"])
                rescore.rescore_runs.assert_not_called()
            original = rescore.write_report
            with patch.object(rescore, "write_report") as report:
                args = ["--run-dir", str(CPU), "--checkpoint", "warning", "--tag", "example"]

                def write_in_temp(_output, *values):
                    original(Path(tmp) / "report", *values)

                report.side_effect = write_in_temp
                with (patch.object(artifacts, "validate_checkpoint", side_effect=AssertionError),
                      contextlib.redirect_stdout(io.StringIO())):
                    rescore.main(args)
                self.assertTrue((Path(tmp) / "report" / "precision_recall.svg").is_file())
                self.assertTrue((Path(tmp) / "report" / "scores.csv").is_file())

    def test_summary_only_gpu_rejected_as_predictions(self):
        # Missing files are simulated so this test remains valid after a teammate supplies them.
        is_file = Path.is_file

        def missing_prediction(path):
            return False if path.name.startswith("pred_val_") else is_file(path)

        with patch.object(Path, "is_file", missing_prediction):
            with self.assertRaisesRegex(ValueError, "Missing validation predictions"):
                rescore.rescore_runs([GPU], "all", None)
        published = rescore.gpu_summary([GPU], OVERLAP)
        self.assertEqual(len(published), 4)
        self.assertEqual({r["method"] for r in published}, {"learned"})


if __name__ == "__main__":
    unittest.main()

