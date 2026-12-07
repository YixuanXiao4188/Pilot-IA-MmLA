"""Known-input controls for additional modalities; no participant claims."""
import math
from pathlib import Path
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from pilot_features.ez_mmla import (
    SER_LABELS, category_scores, color_blobs, marker_detections, estimate_pulse, skin_patch_sample, summarize_modalities, extract_ez,
)


def pulse_rows(bpm=72, seconds=20, fps=30):
    t = np.arange(round(seconds * fps)) / fps
    wave = np.sin(2 * np.pi * bpm / 60 * t)
    colors = np.array([150, 110, 80])[None, :] * (1 + wave[:, None] * np.array([.002, .005, .001])[None, :])
    return [{"t": float(x), "end": float(x + 1 / fps), "rppg_rgb_valid": True,
             "rgb_mean": c.tolist(), "face_center_xy": [100, 100], "face_scale_pixels": 100}
            for x, c in zip(t, colors)]


class PulseTests(unittest.TestCase):
    def test_nonfinite_scales_and_geometry_cannot_produce_pulse_candidate(self):
        for scale in (math.nan, math.inf, -math.inf, 0, -1):
            rows = pulse_rows()
            rows[10]["face_scale_pixels"] = scale
            result = estimate_pulse(rows, 0, 20)
            self.assertEqual(result["status"], "abstain")
            self.assertEqual(result["reason"], "invalid_rgb_or_geometry")
            self.assertIsNone(result["pulse_bpm_candidate"])
        for bad_center in ([math.nan, 100], [math.inf, 100], [100], [1e308, 100]):
            rows = pulse_rows()
            rows[10]["face_center_xy"] = bad_center
            result = estimate_pulse(rows, 0, 20)
            self.assertEqual(result["status"], "abstain")
            self.assertIsNone(result["pulse_bpm_candidate"])

    def test_nonfinite_source_time_and_wrong_rgb_shape_abstain(self):
        rows = pulse_rows()
        rows[10]["t"] = math.nan
        self.assertEqual(estimate_pulse(rows, 0, 20)["reason"], "invalid_source_timestamps")
        rows = pulse_rows()
        rows[10]["rgb_mean"] = [120, 100]
        self.assertEqual(estimate_pulse(rows, 0, 20)["reason"], "invalid_rgb_or_geometry")
        rows = pulse_rows()
        rows[10]["end"] = 20
        self.assertEqual(estimate_pulse(rows, 0, 20)["reason"], "invalid_source_timestamps")

    def test_known_chrominance_pulse_is_recovered(self):
        result = estimate_pulse(pulse_rows(), 0, 20)
        self.assertEqual(result["status"], "candidate")
        self.assertAlmostEqual(result["pulse_bpm_candidate"], 72, delta=3)

    def test_static_colors_abstain(self):
        rows = pulse_rows()
        for row in rows:
            row["rgb_mean"] = [150, 110, 80]
        self.assertEqual(estimate_pulse(rows, 0, 20)["status"], "abstain")

    def test_short_windows_do_not_produce_heart_rate(self):
        self.assertEqual(estimate_pulse(pulse_rows(seconds=5), 0, 5)["reason"], "less_than_10s_context")

    def test_motion_lighting_gaps_and_lowfps_abstain(self):
        rows = pulse_rows()
        for i, row in enumerate(rows):
            row["face_center_xy"] = [100 + 10 * (i % 2), 100]
        self.assertEqual(estimate_pulse(rows, 0, 20)["reason"], "excessive_motion_or_scale_change")
        rows = pulse_rows()
        for i, row in enumerate(rows):
            row["rgb_mean"] = [value * (1 if i < 300 else 1.5) for value in row["rgb_mean"]]
        self.assertEqual(estimate_pulse(rows, 0, 20)["reason"], "unstable_lighting")
        rows = pulse_rows()
        for row in rows[100:180]:
            row["rppg_rgb_valid"] = False
        self.assertEqual(estimate_pulse(rows, 0, 20)["reason"], "insufficient_valid_rgb_exposure")
        self.assertEqual(estimate_pulse(pulse_rows(fps=10), 0, 20)["reason"], "sampling_rate_or_gap")


class ImageControls(unittest.TestCase):
    def test_color_components_use_observed_pixels(self):
        image = np.zeros((200, 200, 3), dtype=np.uint8)
        image[30:80, 40:100] = [255, 0, 0]
        image[120:180, 100:170] = [0, 0, 255]
        blobs = color_blobs(image)
        red = next(b for b in blobs if b["color"] == "red")
        blue = next(b for b in blobs if b["color"] == "blue")
        self.assertEqual(red["area_pixels"], 3000)
        self.assertEqual(blue["area_pixels"], 4200)
        self.assertAlmostEqual(red["centroid_xy"][0], 69.5)
        self.assertEqual(color_blobs(np.zeros_like(image)), [])

    def test_generated_aruco_and_blank(self):
        import cv2
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        marker = cv2.aruco.generateImageMarker(dictionary, 7, 120)
        image = np.full((200, 200, 3), 255, dtype=np.uint8)
        image[40:160, 40:160] = marker[:, :, None]
        detections = marker_detections(image)
        self.assertTrue(any(r["marker_id"] == 7 and r["dictionary"] == "DICT_4X4_50" for r in detections))
        self.assertEqual(marker_detections(np.full_like(image, 255)), [])

    def test_missing_face_does_not_become_zero_pulse_color(self):
        row = skin_patch_sample(np.zeros((200, 200, 3), dtype=np.uint8), None)
        self.assertFalse(row["rppg_rgb_valid"])
        self.assertIsNone(row["rgb_mean"])


class SpeechScores(unittest.TestCase):
    def test_class_order_and_stable_softmax(self):
        scores = category_scores([1000, 1001, 1002, 1003, 1004, 1005], SER_LABELS)
        self.assertEqual(scores["top_category"], "NEUTRAL")
        self.assertEqual(tuple(scores["scores"]), SER_LABELS)
        self.assertAlmostEqual(sum(scores["scores"].values()), 1)

    def test_invalid_logits_remain_missing(self):
        scores = category_scores([math.nan] * 6, SER_LABELS)
        self.assertFalse(scores["valid"])
        self.assertIsNone(scores["top_category"])


class WindowSummaries(unittest.TestCase):
    def test_ez_fractional_native_clock_has_five_hz_without_exposure_loss(self):
        from pilot_features.common import write_jsonl, read_jsonl
        from types import SimpleNamespace
        image = np.zeros((16, 16, 3), dtype=np.uint8)
        frames = [(i * .03333, (i + 1) * .03333, image) for i in range(935)]
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            faces = root / "faces.jsonl.gz"
            write_jsonl(faces, [])
            detector = SimpleNamespace(labels=["__background__", "person"], predict=lambda image: [])
            with patch("pilot_features.ez_mmla.ObjectDetector", return_value=detector), patch("pilot_features.ez_mmla._speech_windows", return_value=[]), patch("pilot_features.media.iter_video", return_value=iter(frames)):
                result = extract_ez(root / "control.mov", root / "out", root / "models", visual_result={"samples_file": str(faces)})
            rows = list(read_jsonl(result["tracks_file"]))
            self.assertEqual(len(rows), 156)
            self.assertAlmostEqual(sum(r["end"] - r["t"] for r in rows), 31.16355)
            self.assertEqual([round(r["sampling_target_seconds"], 8) for r in rows], [round(i / 5, 8) for i in range(156)])

    def test_valid_model_absence_is_zero_and_unavailable_is_missing(self):
        tracks = [{"t": i / 5, "end": (i + 1) / 5, "objects": [], "color_blobs": [], "markers": None} for i in range(25)]
        pulse = [{"start": 0, "end": 5, **estimate_pulse([], 0, 5)}]
        row = summarize_modalities(tracks, pulse, [], ["person", "dog"])[0]
        self.assertEqual(row["features"]["object_dog_max_score"], 0)
        self.assertEqual(row["features"]["color_blue_mean_area_fraction"], 0)
        self.assertIsNone(row["features"]["fiducial_detection_fraction"])
        self.assertIsNone(row["features"]["rppg_pulse_candidate_bpm"])
        self.assertEqual(row["valid_fraction"]["object_dog_max_score"], 1)

    def test_undercovered_samples_do_not_become_absence(self):
        tracks = [{"t": 0, "end": .2, "objects": [], "color_blobs": [], "markers": []}]
        pulse = [{"start": 0, "end": 5, **estimate_pulse([], 0, 5)}]
        row = summarize_modalities(tracks, pulse, [], ["dog"])[0]
        self.assertIsNone(row["features"]["object_dog_max_score"])
        self.assertAlmostEqual(row["valid_fraction"]["object_dog_max_score"], .04)


if __name__ == "__main__":
    unittest.main()
