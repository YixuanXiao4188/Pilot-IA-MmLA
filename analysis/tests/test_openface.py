"""Unit controls for units, invalid inputs, and the sampled exposure contract."""
import math
import tempfile
from pathlib import Path
import unittest

from pilot_features.openface import (
    AU_NAMES, EXPRESSION_NAMES, SourceGridSampler, _sample_rows, detection_quality, ensure_openface_models, prediction_fields, expression_fields, derive_openface,
)


class PredictionTests(unittest.TestCase):
    def test_expression_softmax_is_stable_and_class_order_exact(self):
        result = expression_fields([1000, 999, 998, 997, 996, 995, 994, 993])
        self.assertTrue(result["expression_prediction_valid"])
        self.assertEqual(tuple(result["expression_scores"]), EXPRESSION_NAMES)
        self.assertEqual(result["expression_top_category"], "neutral")
        self.assertAlmostEqual(sum(result["expression_scores"].values()), 1)

    def test_invalid_expression_does_not_become_neutral(self):
        for logits in (None, [], [0] * 7, [math.nan] * 8):
            result = expression_fields(logits)
            self.assertFalse(result["expression_prediction_valid"])
            self.assertIsNone(result["expression_top_category"])
            self.assertTrue(all(v is None for v in result["expression_scores"].values()))

    def test_radians_are_converted_before_summary(self):
        result = prediction_fields([math.pi / 4, -math.pi / 6], [0.25] * 8)
        self.assertTrue(result["prediction_valid"])
        self.assertAlmostEqual(result["gaze_yaw_deg"], 45)
        self.assertAlmostEqual(result["gaze_pitch_deg"], -30)
        self.assertEqual(tuple(result["au_scores"]), AU_NAMES)
        self.assertEqual(result["au_scores"]["AU25"], 0.25)

    def test_invalid_outputs_are_missing_not_zero(self):
        for gaze, aus in [([math.nan, 0], [0] * 8), ([0, math.inf], [0] * 8),
                          ([0, 2], [0] * 8), ([0, 0], [0] * 7), ([0, 0], [2] * 8)]:
            result = prediction_fields(gaze, aus)
            self.assertFalse(result["prediction_valid"])
            self.assertIsNone(result["gaze_yaw_deg"])
            self.assertTrue(all(value is None for value in result["au_scores"].values()))


class DetectionTests(unittest.TestCase):
    def test_single_uncropped_face_is_eligible(self):
        result = detection_quality([[20, 20, 100, 120, 0.9], [150, 50, 175, 90, 0.2]], 200, 200)
        self.assertTrue(result["face_valid"])
        self.assertEqual(result["face_count"], 1)

    def test_multiple_clipped_small_and_missing_faces_fail(self):
        cases = [([], "no_face"),
                 ([[0, 20, 100, 120, 0.9]], "clipped_face"),
                 ([[20, 20, 30, 30, 0.9]], "face_too_small"),
                 ([[20, 20, 100, 120, 0.9], [120, 20, 190, 120, 0.8]], "multiple_faces")]
        for boxes, reason in cases:
            result = detection_quality(boxes, 200, 200)
            self.assertFalse(result["face_valid"])
            self.assertEqual(result["quality_reason"], reason)


class ExposureTests(unittest.TestCase):
    def test_fractional_native_30_003hz_does_not_drift_off_five_hz_grid(self):
        frames = [(i * .03333, (i + 1) * .03333, None) for i in range(935)]
        counts = {"sample_count": 0, "valid_sample_count": 0, "quality_reasons": {}}
        rows = list(_sample_rows(frames, self.infer, 5, counts))
        self.assertEqual(len(rows), 156)
        self.assertGreaterEqual(sum(r["end"] - r["t"] for r in rows) / 31.16355, .999)
        self.assertAlmostEqual(sum(r["end"] - r["t"] for r in rows), 31.16355)
        for index, row in enumerate(rows):
            self.assertAlmostEqual(row["sampling_target_seconds"], index / 5)
            self.assertLessEqual(abs(row["t"] - index / 5), .03333 / 2 + 1e-8)

    def test_variable_frame_intervals_preserve_observed_exposure(self):
        edges = [0.0]
        for i in range(300):
            edges.append(edges[-1] + (.02, .046, .029, .038, .033)[i % 5])
        frames = [(a, b, None) for a, b in zip(edges, edges[1:])]
        counts = {"sample_count": 0, "valid_sample_count": 0, "quality_reasons": {}}
        rows = list(_sample_rows(frames, self.infer, 5, counts))
        self.assertAlmostEqual(sum(r["end"] - r["t"] for r in rows), edges[-1])
        targets = [r["sampling_target_seconds"] for r in rows if r["sampling_target_seconds"] is not None]
        self.assertEqual(len(targets), len(set(targets)))
        self.assertTrue(all(abs(target * 5 - round(target * 5)) < 1e-8 for target in targets))
        self.assertAlmostEqual(len(rows) / edges[-1], 5, delta=.1)

    def test_gap_forced_sample_keeps_future_source_grid_and_no_gap_hold(self):
        frames = [(0, .05, None), (.05, .1, None)] + [(round(.51 + i * .03, 8), round(.54 + i * .03, 8), None) for i in range(20)]
        counts = {"sample_count": 0, "valid_sample_count": 0, "quality_reasons": {}}
        rows = list(_sample_rows(frames, self.infer, 5, counts))
        self.assertEqual(rows[0]["end"], .1)
        forced = next(r for r in rows if r["sampling_reason"] == "first_frame_after_gap")
        self.assertAlmostEqual(forced["t"], .51)
        self.assertIsNone(forced["sampling_target_seconds"])
        targets = [r["sampling_target_seconds"] for r in rows if r["sampling_target_seconds"] is not None]
        self.assertEqual(len(targets), 4)
        for actual, expected in zip(targets, [0, .6, .8, 1.0]):
            self.assertAlmostEqual(actual, expected)
        self.assertTrue(all(r["end"] <= .1 or r["t"] >= .51 for r in rows))

    def test_windowed_expression_and_au_summaries_respect_exposure(self):
        from pilot_features.common import write_jsonl, read_jsonl
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw.jsonl.gz"
            row = {"t": 0, "end": 5, "face_valid": True, "face_count": 1, "face_clipped": False,
                   **prediction_fields([0, 0], [.25] * 8, [1, 0, 0, 0, 0, 0, 0, 0])}
            write_jsonl(raw, [row])
            result = derive_openface({"status": "ok", "samples_file": str(raw)}, Path(tmp) / "derived", [[0, 10]])
            rows = list(read_jsonl(result["windows_file"]))
            self.assertEqual(rows[0]["features"]["au1_cosine_mean"], .25)
            self.assertGreater(rows[0]["features"]["expression_neutral_score_mean"], .25)
            self.assertIsNone(rows[1]["features"]["au1_cosine_mean"])

    def infer(self, _):
        return {"face_valid": True, "quality_reason": None}

    def test_five_hz_uses_observed_period_exposure(self):
        frames = [(i / 30, (i + 1) / 30, None) for i in range(30)]
        counts = {"sample_count": 0, "valid_sample_count": 0, "quality_reasons": {}}
        rows = list(_sample_rows(frames, self.infer, 5, counts))
        self.assertEqual(len(rows), 5)
        self.assertAlmostEqual(sum(row["end"] - row["t"] for row in rows), 1)
        self.assertTrue(all(row["end"] - row["t"] <= 0.2 + 1e-9 for row in rows))

    def test_samples_do_not_bridge_delivery_gaps(self):
        frames = [(0, .04, None), (.04, .08, None), (.5, .54, None), (.54, .58, None)]
        counts = {"sample_count": 0, "valid_sample_count": 0, "quality_reasons": {}}
        rows = list(_sample_rows(frames, self.infer, 5, counts))
        self.assertEqual(len(rows), 2)
        self.assertAlmostEqual(rows[0]["end"], .08)
        self.assertAlmostEqual(rows[1]["t"], .5)

    def test_setup_does_not_claim_missing_weights_are_ready(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(FileNotFoundError):
                ensure_openface_models(Path(temp), download=False)

    def test_setup_rejects_wrong_checkpoints(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "openface"
            root.mkdir()
            (root / "Alignment_RetinaFace.pth").write_bytes(b"wrong")
            with self.assertRaises(ValueError):
                ensure_openface_models(Path(temp), download=False)


if __name__ == "__main__":
    unittest.main()
