import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from official_test import resolve_annotations


class AnnotationResolutionTest(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.tsv = Path(self.directory.name) / "storm_final_data.tsv"
        self.reference = {
            "event_name": "storm",
            "tweet_id": "11",
            "image_id": "11_0",
            "image_path": "data_image/storm/22_0.jpg",
        }
        self.annotation = {
            "tweet_id": "11",
            "image_id": "22_0",
            "image_path": self.reference["image_path"],
            "text_human": "affected_individuals",
            "image_human": "not_humanitarian",
        }

    def resolve(self, *rows, reference=None):
        with self.tsv.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=self.annotation, delimiter="\t")
            writer.writeheader()
            writer.writerows(rows)
        return resolve_annotations([reference or self.reference], [self.tsv])

    def test_exact_id_preserves_annotation(self):
        reference = dict(self.reference, image_id="22_0")
        self.assertEqual(self.resolve(self.annotation, reference=reference), [self.annotation])

    def test_retweet_alias_preserves_official_id_and_targets(self):
        self.assertEqual(self.resolve(self.annotation), [self.annotation])
        self.assertEqual(self.reference["image_id"], "11_0")

    def test_same_tweet_with_wrong_path_is_missing(self):
        with self.assertRaisesRegex(ValueError, "Missing annotation"):
            self.resolve(dict(self.annotation, image_path="data_image/storm/11_0.jpg"))

    def test_same_path_and_tweet_in_wrong_event_is_missing(self):
        with self.assertRaisesRegex(ValueError, "Missing annotation"):
            self.resolve(self.annotation, reference=dict(self.reference, event_name="other_storm"))

    def test_ambiguous_event_tweet_and_path(self):
        with self.assertRaisesRegex(ValueError, "Ambiguous annotation"):
            self.resolve(self.annotation, dict(self.annotation, image_id="99_0"))

    def test_mismatched_annotation_id_not_supported_by_filename(self):
        with self.assertRaisesRegex(ValueError, "Unverified image alias"):
            self.resolve(dict(self.annotation, image_id="99_0"))

    def test_unrelated_official_id_is_not_a_retweet_alias(self):
        with self.assertRaisesRegex(ValueError, "Unverified image alias"):
            self.resolve(self.annotation, reference=dict(self.reference, image_id="99_0"))


if __name__ == "__main__":
    unittest.main()
