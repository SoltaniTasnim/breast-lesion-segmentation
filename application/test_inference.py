"""Backend checks. All generated image/export data stays in memory.

From the project directory:
  application/.venv/Scripts/python.exe -B -m unittest discover -s application -p test_inference.py -v
Set RUN_MODEL_TESTS=1 to also check real checkpoints against saved predictions.
"""
import csv
import io
import json
import os
from pathlib import Path
import unittest

import numpy as np
from PIL import Image, ImageOps

from application.inference import (FROZEN_SETTINGS, apply_frozen_rules,
                                   check_assets, preprocess_image, validate_image)


ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = (
    "BUSBRA/BUSBRA/Images/bus_0011-l.png",
    "BUSBRA/BUSBRA/Images/bus_0014-s.png",
    "Dataset_BUSI/Dataset_BUSI_with_GT/normal/normal (10).png",
    "BUSBRA/BUSBRA/Images/bus_0845-s.png",
    "Dataset_BUSI/Dataset_BUSI_with_GT/malignant/malignant (107).png",
)


class InputValidation(unittest.TestCase):
    def test_preprocessing_matches_legacy_and_tracks_padding(self):
        for size in ((31, 95), (93, 32), (257, 511), (511, 257), (256, 256)):
            for resolution in (256, 384):
                with self.subTest(size=size, resolution=resolution):
                    image = Image.new("L", size, 255)
                    actual, geometry = preprocess_image(image, resolution)
                    expected = np.asarray(ImageOps.pad(
                        image, (resolution, resolution), method=Image.Resampling.BILINEAR,
                        color=0), dtype=np.float32) / 255.0
                    np.testing.assert_array_equal(actual, expected)
                    ys, xs = np.where(actual > 0)
                    content = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
                    self.assertEqual(geometry["content_box"], content)

    def test_rejects_oversized_image(self):
        with self.assertRaises(ValueError):
            validate_image(Image.new("L", (4001, 4000)))

    def test_rejects_extreme_aspect_ratio(self):
        with self.assertRaises(ValueError):
            validate_image(Image.new("L", (1, 1024)))

    def test_rejects_unsupported_intensity_depth(self):
        for mode in ("I;16", "I", "F"):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                validate_image(Image.new(mode, (32, 32)))

    def test_rejects_animation_before_copying(self):
        content = io.BytesIO()
        Image.new("RGB", (32, 32), "black").save(
            content, format="GIF", save_all=True,
            append_images=[Image.new("RGB", (32, 32), "white")], duration=100, loop=0)
        content.seek(0)
        with Image.open(content) as image, self.assertRaises(ValueError):
            validate_image(image)

    def test_assets_match_saved_evaluation(self):
        status = check_assets(ROOT, verify_hashes=True)
        self.assertTrue(status["ready"], status["errors"])
        self.assertTrue(status["hashes_verified"])
        self.assertEqual(sum(a.get("verified", False) for a in status["assets"]), 5)


class IndependentFrozenFusion(unittest.TestCase):
    def test_rules_use_original_outputs_without_cascading(self):
        probability = np.zeros((256, 256), dtype=np.float32)
        probability.flat[:800] = .8
        result = apply_frozen_rules(.1, probability, FROZEN_SETTINGS)
        # At area==800 both rules apply to their ORIGINAL inputs: classification
        # promotes presence while segmentation independently removes the mask.
        self.assertEqual(result["fused_presence_score"], 1.)
        self.assertTrue(result["mask_removed"])
        self.assertEqual(int(result["raw_binary_mask"].sum()), 800)
        self.assertFalse(result["binary_mask"].any())
        np.testing.assert_array_equal(probability.flat[:800], np.full(800, .8, dtype=np.float32))

    def test_presence_threshold_equality_does_not_remove_mask(self):
        probability = np.zeros((256, 256), dtype=np.float32)
        probability[0, 0] = .8
        result = apply_frozen_rules(np.float32(.265), probability, FROZEN_SETTINGS)
        self.assertFalse(result["mask_removed"])
        self.assertTrue(result["binary_mask"].any())

    def test_empty_weak_mask_suppresses_presence(self):
        probability = np.full((256, 256), .4, dtype=np.float32)
        result = apply_frozen_rules(.2, probability, FROZEN_SETTINGS)
        self.assertEqual(result["fused_presence_score"], 0.)
        self.assertFalse(result["mask_removed"])
        self.assertEqual(result["presence_rule"], "suppressed")


@unittest.skipUnless(os.environ.get("RUN_MODEL_TESTS") == "1",
                     "Set RUN_MODEL_TESTS=1 to load the real checkpoints")
class FrozenInferenceRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from application.inference import ModelService

        with (ROOT / "frozen_test_results/internal/predictions.csv").open(
                encoding="utf-8", newline="") as handle:
            cls.expected = {r["Image"]: r for r in csv.DictReader(handle)}
        with (ROOT / "v7_preparation/manifest_v7.csv").open(
                encoding="utf-8", newline="") as handle:
            cls.manifest = {r["Image"]: r for r in csv.DictReader(handle)}
        cls.service = ModelService(ROOT, device="cpu")
        cls.results = {}
        for name in EXAMPLES:
            with Image.open(ROOT / name) as image:
                cls.results[name] = cls.service.predict(image)

    def test_predictions_match_frozen_evaluation(self):
        """Detect wrong checkpoints, normalization, TTA, and thresholds."""
        for name in EXAMPLES:
            with self.subTest(image=name):
                expected = self.expected[name]
                result = self.results[name]
                self.assertEqual(result["decision"], expected["Prediction"])
                self.assertAlmostEqual(result["raw_presence_score"], float(expected["Presence"]), delta=1e-4)
                self.assertAlmostEqual(result["fused_presence_score"], float(expected["PresenceSelected"]), delta=1e-4)
                self.assertAlmostEqual(result["malignant_given_lesion_score"],
                                       float(expected["MalignantGivenLesion"]), delta=1e-4)
                self.assertEqual(result["mask_removed"], expected["MaskRemoved"] == "True")
                self.assertEqual(result["disagreement"], expected["Disagreement"] == "True")
                mask = result["binary_mask"]
                self.assertEqual(mask.shape, (256, 256))
                self.assertEqual(mask.dtype, np.dtype(bool))
                expected_count = int(expected["PredPixels"])
                self.assertAlmostEqual(int(mask.sum()), expected_count,
                                       delta=max(2, round(expected_count * .002)))
                row = self.manifest[name]
                with Image.open(ROOT / name) as image:
                    union = np.zeros((image.height, image.width), dtype=bool)
                for path in json.loads(row["Masks"]):
                    with Image.open(ROOT / path) as annotation:
                        union |= np.asarray(annotation.convert("L")) >= 128
                target = np.asarray(ImageOps.pad(
                    Image.fromarray(union.astype(np.uint8) * 255), (256, 256),
                    method=Image.Resampling.NEAREST, color=0)) >= 128
                dice = (2 * np.count_nonzero(mask & target) + 1e-6) / (
                    int(mask.sum()) + int(target.sum()) + 1e-6)
                if expected["Dice"]:
                    self.assertAlmostEqual(dice, float(expected["Dice"]), delta=1e-3)

    def test_export_geometry_and_report(self):
        for name in EXAMPLES:
            with self.subTest(image=name):
                result = self.results[name]
                with Image.open(ROOT / name) as image:
                    original_size = image.size
                    legacy_input = np.asarray(ImageOps.pad(
                        image.convert("L"), (256, 256), method=Image.Resampling.BILINEAR,
                        color=0), dtype=np.float32) / 255.0
                np.testing.assert_array_equal(result["input256"], legacy_input)
                with Image.open(ROOT / name) as image:
                    legacy384 = np.asarray(ImageOps.pad(
                        image.convert("L"), (384, 384), method=Image.Resampling.BILINEAR,
                        color=0), dtype=np.float32) / 255.0
                np.testing.assert_array_equal(result["input384"], legacy384)
                self.assertEqual(tuple(result["original_size"]), original_size)
                self.assertEqual(result["mask_original"].shape, (original_size[1], original_size[0]))
                with Image.open(io.BytesIO(result["mask_png"])) as mask:
                    self.assertEqual(mask.size, original_size)
                    self.assertTrue(set(np.unique(np.asarray(mask))) <= {0, 255})
                with Image.open(io.BytesIO(result["overlay_png"])) as overlay:
                    self.assertEqual(overlay.size, original_size)
                report = json.loads(result["report_json"])
                self.assertEqual(report["decision"], result["decision"])
                self.assertFalse(report["scores_calibrated"])

    def test_disagreement_and_raw_mask_remain_auditable(self):
        result = self.results[EXAMPLES[3]]
        self.assertEqual(result["decision"], "benign")
        self.assertFalse(result["binary_mask"].any())
        self.assertTrue(result["disagreement"])
        self.assertFalse(result["scores_calibrated"])
        for result in self.results.values():
            np.testing.assert_array_equal(result["raw_binary_mask"], result["probability_mask"] >= .5)
            self.assertFalse(result["mask_removed"] and result["binary_mask"].any())


if __name__ == "__main__":
    unittest.main()
