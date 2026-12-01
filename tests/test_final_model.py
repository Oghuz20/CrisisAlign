import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src import evaluate, final_model, reproduce
from src.artifacts import sha256, write_json
from src.config import CLASSES
from src.model_package import load_package, verify_package


def scores(**changes):
    return {"ap": .83, "text_macro_f1": .70, "image_macro_f1": .68, "image_critical_tp": 34,
            "image_critical_precision": .52, "image_critical_f1": .44, "image_ece": .025,
            "budget_60_tp": 1000, **changes}


class FinalSelectionTests(unittest.TestCase):
    def test_configurations_are_unique_and_only_weighting_differs(self):
        specs = final_model.specifications()
        control_path, control = specs["control"]
        weighted_path, weighted = specs["weighted"]
        self.assertNotEqual(control_path, weighted_path)
        self.assertEqual(weighted, {**control, "image_class_weighting": "capped-sqrt"})
        self.assertEqual((control["seed"], control["recipe"], control["device"]), (42, "v3", "cuda"))
        self.assertEqual(len(control["text_revision"]), 40)

    def test_all_outcomes_and_tie(self):
        choose = final_model.choose
        self.assertEqual(choose({"control": scores(), "weighted": scores()})[0], "control")
        self.assertEqual(choose({"control": scores(), "weighted": scores(ap=.835)})[0], "weighted")
        self.assertEqual(choose({"control": scores(), "weighted": scores(ap=.86),
                                 "reference": scores(ap=.84, image_critical_tp=42)})[0], "reference")
        self.assertEqual(choose({"control": scores(ap=.845), "weighted": scores(ap=.847),
                                 "reference": scores(ap=.83)})[0], "control")

    def test_each_guardrail_can_block_ap_gain(self):
        failures = {"text_macro_f1": .68, "image_macro_f1": .66, "image_critical_tp": 33,
                    "image_critical_precision": .46, "image_critical_f1": .43, "image_ece": .046,
                    "budget_60_tp": 999}
        for metric, value in failures.items():
            with self.subTest(metric=metric):
                clean = {"control": scores(), "weighted": scores(ap=.90, **{metric: value})}
                winner, comparisons = final_model.choose(clean)
                self.assertEqual(winner, "control")
                self.assertEqual(len(comparisons[0]["failures"]), 1)

    def test_train_wrapper_only_dispatches_frozen_args(self):
        with (patch.object(final_model, "check_committed_sources"),
              patch.object(final_model, "train_dev", return_value={"val": {}}),
              patch.object(final_model, "cuda_preflight"),
              patch.object(final_model, "command") as command):
            final_model.main(["train", "--arm", "weighted"])
        command.assert_called_once_with("src.train", *final_model.arguments("weighted"))

    def test_processed_membership_cannot_substitute_another_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "dev.json").write_text('[{"tweet_id": "1", "image_id": "1_0"}]', encoding="utf-8")
            path = directory / "val.csv"
            header = "tweet_id,image_id,text_label,image_label,agree\n"
            row = "1,1_0,affected_individuals,affected_individuals,1\n"
            path.write_text(header + row, encoding="utf-8")
            with (patch.object(final_model, "PROCESSED_DIR", directory),
                  patch.object(final_model, "SPLIT_DIR", directory)):
                self.assertEqual(final_model.split_ids("val", 1), {"1"})
                path.write_text(header + row.replace("1_0", "1_1"), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "differ from the official split"):
                    final_model.split_ids("val", 1)

    def test_final_test_requires_confirmation_and_checks_freeze_before_data(self):
        with (patch.object(final_model, "final_test") as run, contextlib.redirect_stderr(io.StringIO()),
              self.assertRaises(SystemExit)):
            final_model.main(["test"])
        run.assert_not_called()
        with (patch.object(final_model, "frozen_selection", side_effect=FileNotFoundError),
              patch.object(final_model, "dataset_metadata") as dataset,
              patch.object(final_model, "command") as command, self.assertRaises(FileNotFoundError)):
            final_model.final_test()
        dataset.assert_not_called()
        command.assert_not_called()

    def test_select_writes_one_frozen_classification_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs = {arm: (root / arm, {"arm": arm}) for arm in final_model.ARMS}
            dataset = {"val": {"sha256": "example"}}
            origin = {"autocast_dtype": "torch.bfloat16", "packages": {"torch": "fixture"},
                      "source_sha256": final_model.source_hashes()}
            manifests = {}
            rows = []
            for arm, (directory, config) in runs.items():
                directory.mkdir()
                manifests[arm] = {"checkpoints": {"classification": {"file": "class.pt", "epoch": 3},
                                                  "warning": {"file": "warning.pt", "epoch": 2}},
                                  "training_config": config, "provenance": origin,
                                  "pretrained": {"text_revision": final_model.REVISION}}
                write_json(directory / "config.json", manifests[arm])
                for objective in ("classification", "warning"):
                    rows.append({**scores(ap=.95 if objective == "warning" else
                                          .84 if arm == "weighted" else .83),
                                 "run_id": directory.name, "objective": objective, "condition": "clean",
                                 "method": "label_derived", "auroc": .8, "image_critical_recall": .4,
                                 "budget_50_tp": 900, "budget_70_tp": 1100, "evaluation_device": "cuda",
                                 "evaluation_precision": "torch.bfloat16", "evaluation_torch": "fixture"})

            def report_stub(path, *_):
                path.mkdir()
                write_json(path / "report_manifest.json", {"split": "val"})

            with (patch.object(final_model, "RESULTS", root / "results"),
                  patch.object(final_model, "specifications", return_value=runs),
                  patch.object(final_model, "train_dev", return_value=dataset),
                  patch.object(final_model, "training_record", side_effect=lambda arm, _: manifests[arm]),
                  patch.object(final_model, "existing_reference", return_value=(None, "Unavailable")),
                  patch.object(final_model, "rescore_runs", return_value=(rows, [])),
                  patch.object(final_model, "write_report", side_effect=report_stub),
                  contextlib.redirect_stdout(io.StringIO())):
                final_model.select()
                selected = final_model.frozen_selection()["selected"]
                self.assertEqual((selected["arm"], selected["checkpoint"]["file"]), ("weighted", "class.pt"))
                with self.assertRaisesRegex(ValueError, "already exists"):
                    final_model.select()
                (root / "results" / "selection.md").write_text("changed", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "changed"):
                    final_model.frozen_selection()

    def test_generic_commands_cannot_evaluate_frozen_final_tag(self):
        with (patch.object(evaluate, "validate_training",
                           return_value={"training_config": {"tag": final_model.TAG}}),
              patch.object(evaluate, "dataset_metadata") as dataset,
              contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit)):
            evaluate.main(["--run-dir", "fixture", "--split", "test"])
        dataset.assert_not_called()
        with (patch.object(reproduce, "dataset_metadata") as dataset,
              contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit)):
            reproduce.main(["--tag", final_model.TAG, "--split", "test"])
        dataset.assert_not_called()


class PackageTests(unittest.TestCase):
    def test_portable_cpu_loader_and_hash_rejection(self):
        import torch
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from transformers import DistilBertConfig, PreTrainedTokenizerFast

        from src.models import build_model

        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            text = directory / "text"
            DistilBertConfig(vocab_size=4, n_layers=1, n_heads=2, dim=8,
                             hidden_dim=16).save_pretrained(text)
            wordlevel = Tokenizer(WordLevel({"[UNK]": 0, "[PAD]": 1, "help": 2, "people": 3}, unk_token="[UNK]"))
            PreTrainedTokenizerFast(tokenizer_object=wordlevel, unk_token="[UNK]",
                                     pad_token="[PAD]").save_pretrained(text)
            config = {"model": "multimodal", "modality_dropout": 0., "encoder_dropout": .2, "fusion_dropout": .2}
            model = build_model("multimodal", str(text), False, 0., .2, .2, text_pretrained=False)
            torch.save(model.state_dict(), directory / "model.pt")
            digest = sha256(directory / "model.pt")
            write_json(directory / "selection.json", {"policy": final_model.POLICY, "selected": {
                "checkpoint": {"sha256": digest}, "training_config": config}})
            files = {p.relative_to(directory).as_posix(): sha256(p) for p in directory.rglob("*") if p.is_file()}
            write_json(directory / "package.json", {"schema": 1, "classes": CLASSES, "policy": final_model.POLICY,
                                                      "training_config": config, "files": files})
            loaded, tokenizer, _ = load_package(directory)
            self.assertFalse(loaded.training)
            torch.testing.assert_close(loaded.agree_head[-1].weight, model.agree_head[-1].weight)
            self.assertEqual(tokenizer.convert_tokens_to_ids("help"), 2)
            (text / "config.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "failed verification"):
                verify_package(directory)


if __name__ == "__main__":
    unittest.main()
