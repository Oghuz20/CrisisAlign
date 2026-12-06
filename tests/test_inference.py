import hashlib
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from crisisalign.config import CLASSES, MANIFEST, verify_file
from crisisalign.scoring import response


class ContractTest(unittest.TestCase):
    def test_checkpoint_manifest(self):
        self.assertEqual(MANIFEST["seed"], 43)
        self.assertEqual(MANIFEST["classification_epoch"], 4)
        self.assertEqual(MANIFEST["image_head"], "fused")
        self.assertEqual(MANIFEST["checkpoint_sha256"],
                         "421a117a0ba2c0c49b7e339b0284a7c3f9c37c2f08593873cebab70e3a2322fc")

    def test_class_order_and_score(self):
        self.assertEqual(CLASSES, ("affected_individuals", "infrastructure_and_utility_damage",
                                  "not_humanitarian", "other_relevant_information",
                                  "rescue_volunteering_or_donation_effort"))
        t = [.5, .5, 0., 0., 0.]
        i = [0., .75, .25, 0., 0.]
        full = response(t, i, .8, True, True)
        self.assertEqual(full["score_method"], "label_derived")
        self.assertAlmostEqual(full["disagreement_score"], .625)
        self.assertEqual(tuple(full["image_probabilities"]), CLASSES)
        for inputs, field, value in (
            ((True, False), "image_prediction_basis", "text_assisted_estimate"),
            ((False, True), "text_prediction_basis", "image_assisted_estimate"),
        ):
            missing = response(t, i, .8, *inputs)
            self.assertEqual(missing[field], value)
            self.assertEqual(missing["score_method"], "learned")
            self.assertAlmostEqual(missing["disagreement_score"], .2)
            self.assertIsNone(missing["label_derived_disagreement_score"])

    def test_hash_rejects_wrong_file(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "fixture"
            path.write_bytes(b"checkpoint fixture")
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            verify_file(path, digest)
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                verify_file(path, "0" * 64)


@unittest.skipUnless(os.getenv("CRISISALIGN_BUNDLE"), "set CRISISALIGN_BUNDLE for exact-checkpoint tests")
class BundleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from crisisalign.inference import CrisisAlign

        cls.photo = Path(os.environ["CRISISALIGN_SMOKE_IMAGE"])
        if not cls.photo.is_file():
            raise FileNotFoundError(cls.photo)
        with patch("socket.socket.connect", side_effect=AssertionError("network attempted")):
            cls.predictor = CrisisAlign(os.environ["CRISISALIGN_BUNDLE"])

    def check_probabilities(self, result):
        for key in ("text_probabilities", "image_probabilities"):
            probs = result[key]
            self.assertEqual(tuple(probs), CLASSES)
            self.assertTrue(all(0 <= p <= 1 for p in probs.values()))
            self.assertAlmostEqual(sum(probs.values()), 1, places=6)
        self.assertTrue(0 <= result["disagreement_score"] <= 1)

    def test_cpu_and_offline(self):
        with patch("socket.socket.connect", side_effect=AssertionError("network attempted")):
            result = self.predictor.predict("RT @relief: #Flood damage was reported.", self.photo)
            self.assertEqual(result, self.predictor.predict("RT @relief: #Flood damage was reported.",
                                                           self.photo.read_bytes()))
        self.check_probabilities(result)
        self.assertEqual(result["score_method"], "label_derived")
        self.assertFalse(self.predictor.model.training)

    def test_missing_and_invalid(self):
        for t, i in (("Relief volunteers are needed.", None), (None, self.photo)):
            result = self.predictor.predict(t, i)
            self.check_probabilities(result)
            self.assertEqual(result["score_method"], "learned")
        with self.assertRaises(ValueError):
            self.predictor.predict()
        with self.assertRaises(TypeError):
            self.predictor.predict(42, self.photo)
        with self.assertRaises(TypeError):
            self.predictor.predict("A caption", 42)
        from PIL import UnidentifiedImageError
        with self.assertRaises(UnidentifiedImageError):
            self.predictor.predict("A caption", b"invalid image")

    def test_cuda_if_available(self):
        import torch
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        from crisisalign.inference import CrisisAlign
        gpu = CrisisAlign(os.environ["CRISISALIGN_BUNDLE"], device="cuda")
        text = "Local disaster volunteers surveyed the damage."
        actual = gpu.predict(text, self.photo)
        expected = self.predictor.predict(text, self.photo)
        self.check_probabilities(actual)
        for head in ("text_probabilities", "image_probabilities"):
            for label in CLASSES:
                self.assertAlmostEqual(actual[head][label], expected[head][label], delta=.003)


if __name__ == "__main__":
    unittest.main()
