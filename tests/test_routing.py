import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn

from src.config import CLASSES
from src.data import apply_condition
from src.models import LateFusion
from src.routing_data import digest, identity, prepare, read_json, verify_data, write_json
from src.routing_experiment import config, load_frame, main, model_identity, report
from src.routing_report import decision, loaded_pair, prediction_arrays, review_budgets, verify_pair


class Encoder(nn.Module):
    dim = 256

    def __init__(self, *args, **kwargs):
        super().__init__()

    def forward(self, features, mask=None):
        return features


class RoutingTests(unittest.TestCase):
    def setUp(self):
        self.batch = {"input_ids": torch.ones((2, 256), requires_grad=True),
                      "attention_mask": None, "image": torch.full((2, 256), 2., requires_grad=True),
                      "has_text": torch.ones(2), "has_image": torch.tensor([1., 0.])}
        weights = torch.Generator().manual_seed(42)
        with patch("src.models.TextEncoder", Encoder), patch("src.models.ImageEncoder", Encoder):
            self.fused = LateFusion("mock", modality_dropout=.30)
            self.first = LateFusion("mock", modality_dropout=.30, image_head_routing="image_first")
        for net in (self.fused, self.first):
            net.text_proj = nn.Identity()
            net.image_proj = nn.Identity()
            net.eval()
        with torch.no_grad():
            for param in self.fused.parameters():
                param.copy_(torch.rand(param.shape, generator=weights))
            self.fused.missing_image.zero_()
            self.fused.missing_text.zero_()
        self.first.load_state_dict(self.fused.state_dict())

    def test_control_parity_shapes_and_other_heads(self):
        a, b = self.fused(self.batch), self.first(self.batch)
        z = torch.cat([self.batch["input_ids"], self.batch["image"] * torch.tensor([[1], [0]])], dim=1)
        torch.testing.assert_close(a["image"], self.fused.image_head(z))
        self.assertEqual({k: tuple(v.shape) for k, v in b.items()}, {"text": (2, 5), "image": (2, 5), "agree": (2,)})
        for key in ("text", "agree"):
            torch.testing.assert_close(a[key], b[key])
        torch.testing.assert_close(a["image"][1], b["image"][1])
        self.assertFalse(torch.allclose(a["image"][0], b["image"][0]))
        self.assertEqual(model_identity(self.fused), model_identity(self.first))
        for key, v in b.items():
            torch.testing.assert_close(v, self.first(self.batch)[key])

    def test_gradient_routes(self):
        out = self.first(self.batch)
        t, v = torch.autograd.grad(out["image"].sum(), (self.batch["input_ids"], self.batch["image"]),
                                  retain_graph=True)
        self.assertTrue((t[0] == 0).all() and (t[1] != 0).all())
        self.assertTrue((v[0] != 0).all() and (v[1] == 0).all())
        t, v = torch.autograd.grad(out["agree"].sum(), (self.batch["input_ids"], self.batch["image"]))
        self.assertTrue((t != 0).all() and (v[0] != 0).all())

    def test_synthetic_dropout_and_both_missing_repair(self):
        self.first.train()
        self.first.image_head[0].p = 0
        batch = {**self.batch, "has_image": torch.ones(2)}
        with patch.object(self.first, "_mask", side_effect=[torch.tensor([[1.], [0.]]), torch.zeros(2, 1)]):
            result = self.first(batch)["image"]
        expected = torch.cat([torch.stack([batch["input_ids"][0], torch.zeros(256)]),
                              torch.stack([torch.zeros(256), batch["image"][1]])], dim=1)
        torch.testing.assert_close(result, self.first.image_head(expected))

    def test_fixed_configuration(self):
        a, b = config("control", 42), config("treatment", 42)
        self.assertEqual(a, {**b, "image_head_routing": "fused"})
        self.assertEqual(b["image_head_routing"], "image_first")
        with self.assertRaises(SystemExit):
            main(["train", "--arm", "other", "--seed", "42"])


class ArtifactsTests(unittest.TestCase):
    def test_fingerprints_official_train_dev_and_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "humanitarian").mkdir()
            (root / "files_individual_events").mkdir()
            out = root / "output"
            out.mkdir()
            for index, split in enumerate(("train", "dev"), 1):
                row = {"tweet_id": str(index), "image_id": f"{index}_0", "event_name": "fixture"}
                write_json(root / "humanitarian" / f"{split}.json", [row])
            path = root / "files_individual_events" / "fixture.tsv"
            pd.DataFrame([{"tweet_id": str(i), "image_id": f"{i}_0", "text_human": CLASSES[0],
                           "image_human": CLASSES[1], "image_path": "image.png", "tweet_text": "text"}
                          for i in (1, 2)]).to_csv(path, sep="\t", index=False)
            Image.new("RGB", (8, 8)).save(root / "image.png")
            manifest = prepare(root, out, {"train": 1, "val": 1})
            self.assertEqual(manifest["exact_overlap"]["validation_pairs"], 1)
            self.assertEqual(manifest["validation_disagreements"], 1)
            verify_data(root, out, manifest)
            (out / "val.csv").write_text("changed", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "changed"):
                verify_data(root, out, manifest)

    def test_export_ids_original_targets_and_donors(self):
        frame = pd.DataFrame({"tweet_id": ["2", "1"], "image_id": ["2_0", "1_0"], "text": ["a", "b"],
                              "text_label": CLASSES[:2], "image_label": CLASSES[:2], "agree": [1, 1]})
        swapped = apply_condition(frame, "text_swapped", 42, record_donors=True)
        x = prediction_arrays(frame, swapped, {"text": np.zeros((2, 5)), "image": np.zeros((2, 5)),
                              "agree": np.zeros(2)}, {"text_label": np.array([1, 0]),
                              "image_label": np.array([0, 1]), "agree": np.array([0, 0])}, "abc", "def")
        self.assertEqual(x["donor_tweet_id"].tolist(), ["1", "2"])
        self.assertEqual(x["original_text_label"].tolist(), [0, 1])
        verify_pair(x, x)
        with self.assertRaisesRegex(ValueError, "manifest"):
            verify_pair(x, {**x, "data_sha256": np.array("changed")})
        with self.assertRaisesRegex(ValueError, "identities"):
            verify_pair(x, {**x, "image_id": np.array(["X", "Y"])})

    def test_run_manifest_mismatch_stops_before_predictions(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "validation").mkdir()
            write_json(run / "training.json", {"config": config("control", 42), "preflight_sha256": "wrong"})
            write_json(run / "validation" / "manifest.json", {})
            with self.assertRaisesRegex(ValueError, "provenance mismatch"):
                loaded_pair(run, run, "data", "expected", 2237, 42)

    def test_test_split_is_unavailable(self):
        with self.assertRaisesRegex(ValueError, "train/dev"):
            load_frame(Path("."), "test")
        with patch("src.routing_experiment.load_preflight") as load, self.assertRaises(SystemExit):
            main(["validate", "--arm", "control", "--seed", "42", "--split", "test"])
        load.assert_not_called()

    def test_fixed_budgets_and_ties(self):
        budget = review_budgets(np.ones(5), np.array([False, True, False, True, False]),
                                np.array(["5", "1", "3", "2", "4"]), np.array(["a"] * 5))
        self.assertEqual(budget["60"], {"alerts": 3, "tp": 2, "precision": 2/3, "recall": 1.})

    def test_frozen_pilot_and_final_rules(self):
        good = dict(image_conflict_f1=.011, image_f1=.006, critical_f1=.021, critical_hits=3,
                    critical_precision=-.010, budget60_hits=0, label_ap=-.002,
                    label_auroc=-.001, text_f1=0, image_ece=.008)
        self.assertEqual(decision([good]), "continue")
        self.assertEqual(decision([{**good, "image_f1": -1e-4}]), "stop after pilot")
        self.assertEqual(decision([{**good, "label_ap": -.007}]), "stop after pilot")
        self.assertEqual(decision([good] * 3), "meets success criteria")
        self.assertEqual(decision([{**good, "critical_hits": 2}] * 3), "does not meet success criteria")
        self.assertEqual(decision([{**good, "critical_hits": 2, "budget60_hits": 8}] * 3),
                         "meets success criteria")

    def test_report_reads_complete_synthetic_archives(self):
        from src.data import CONDITIONS

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_json(root / "preflight.json", {"fixture": True})
            preflight = digest(root / "preflight.json")
            frame = pd.DataFrame({"tweet_id": ["2", "1", "3"], "image_id": ["2_0", "1_0", "3_0"],
                                  "text": ["a", "b", "c"], "image_path": ["a", "b", "c"],
                                  "text_label": [CLASSES[0], CLASSES[1], CLASSES[1]],
                                  "image_label": [CLASSES[0], CLASSES[0], CLASSES[1]], "agree": [1, 0, 1]})
            for arm in ("control", "treatment"):
                run = root / f"{arm}_seed42"
                val = run / "validation"
                val.mkdir(parents=True)
                (run / "best.pt").write_bytes(b"placeholder")
                (run / "history.csv").write_bytes(b"placeholder")
                ck = digest(run / "best.pt")
                cfg = config(arm, 42)
                write_json(run / "training.json", {"config": cfg, "config_sha256": identity(cfg),
                    "preflight_sha256": preflight, "data_sha256": "data", "checkpoint_sha256": ck,
                    "initial_state_sha256": "same", "history_sha256": digest(run / "history.csv")})
                predictions = {}
                for condition in CONDITIONS:
                    dev = apply_condition(frame, condition, 42, record_donors=True)
                    targets = {k: dev[k].map(CLASSES.index).to_numpy() for k in ("text_label", "image_label")}
                    targets["agree"] = dev["agree"].to_numpy()
                    arrays = prediction_arrays(frame, dev, {"text": np.zeros((3, 5)), "image": np.zeros((3, 5)),
                        "agree": np.zeros(3)}, targets, ck, "data")
                    file = val / f"pred_val_{condition}.npz"
                    np.savez(file, **arrays)
                    predictions[condition] = digest(file)
                write_json(val / "manifest.json", {"split": "val", "predictions": predictions,
                    "training_manifest_sha256": digest(run / "training.json"),
                    "data_sha256": "data", "checkpoint_sha256": ck})
            receipt = {"data_sha256": "data", "data": {"exact_overlap": {"validation_pairs": 0}}}
            with patch.dict("src.routing_experiment.SPLITS", {"val": 3}):
                report(root, root, receipt, root / "report", False)
            output = read_json(root / "report" / "pilot42.json")
            self.assertEqual(output["decision"], "stop after pilot")
            self.assertEqual(set(output["per_condition_metrics"]), set(CONDITIONS))
            self.assertTrue((root / "report" / "pilot42.md").exists())


if __name__ == "__main__":
    unittest.main()
