"""Checks the operational feature contract, not inference/construct accuracy."""
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from pilot_features.common import write_jsonl
from pilot_features.features import build_windows, PRIMARY_FEATURES, COORDINATION_FEATURES


def visual_samples(seconds=10, *, excursions=(), invalid=()):
    return [{"t": round(i / 10, 6), "end": round((i + 1) / 10, 6),
             "face_count": 1, "face_clipped": False, "face_valid": i not in invalid,
             "head_pose_valid": i not in invalid, "shoulders_valid": True,
             "head_pitch_deg": 0, "head_yaw_deg": 30 if i in excursions else 0,
             "head_relative_shoulder_speed": 1.0,
             "face_landmarks": ["large payload deliberately not retained"]}
            for i in range(seconds * 10)]


def gaze_samples(seconds=10, *, invalid=()):
    return [{"t": i / 5, "end": (i + 1) / 5, "face_count": 1,
             "face_clipped": i in invalid, "face_valid": True, "prediction_valid": True,
             "gaze_yaw_deg": float(i), "gaze_pitch_deg": float(i) / 2}
            for i in range(seconds * 5)]


class FeatureTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def sources(self, *, visual=None, gaze=None, speech=None, valid=None, pitch=None,
                words=None, asr_status="disabled", vad_status="complete", pitch_status="complete"):
        paths = {}
        for name, records in (("visual", visual if visual is not None else visual_samples()),
                              ("gaze", gaze if gaze is not None else gaze_samples()),
                              ("pitch", pitch or []), ("words", words or [])):
            path = self.root / f"{name}.jsonl.gz"
            write_jsonl(path, records)
            paths[name] = str(path)
        return ({"status": "complete", "samples_file": paths["visual"]},
                {"status": "complete", "vad_status": vad_status, "pitch_status": pitch_status,
                 "asr_status": asr_status, "valid_intervals": valid if valid is not None else [[0, 10]],
                 "speech_intervals": speech if speech is not None else [[0, 10]],
                 "pitch_file": paths["pitch"], "words_file": paths["words"]},
                {"status": "ok", "samples_file": paths["gaze"]})

    def test_pause_is_constructed_before_window_boundary(self):
        sources = self.sources(speech=[[0, 4.8], [5.4, 10]])
        rows, metadata = build_windows(*sources, [[0, 10]], reviewed=True)
        self.assertEqual(metadata["internal_pause_intervals"], [[4.8, 5.4]])
        self.assertAlmostEqual(rows[0]["features"]["internal_pause_fraction"], .2 / 5)
        self.assertAlmostEqual(rows[1]["features"]["internal_pause_fraction"], .4 / 5)

    def test_failed_vad_and_unavailable_asr_never_become_valid_zeros(self):
        sources = self.sources(vad_status="unavailable", asr_status="insufficient_speech")
        rows, _ = build_windows(*sources, [[0, 5]])
        for name in ("speech_fraction", "internal_pause_fraction", "recognized_words_per_minute",
                     "uh_um_per_100_tokens", "immediate_repeats_per_100_tokens", "metatalk_cues_per_minute",
                     *COORDINATION_FEATURES):
            self.assertIsNone(rows[0]["features"][name], name)
            self.assertIn(name, rows[0]["missing_reasons"])

    def test_f0_transform_precedes_iqr_and_requires_voiced_exposure(self):
        values = [100, 150, 200, 400]
        pitch = [{"t": i / 5, "end": (i + 1) / 5, "voiced": True, "f0_hz": value}
                 for i, value in enumerate(values)]
        rows, _ = build_windows(*self.sources(pitch=pitch), [[0, 5]])
        expected = np.quantile(12 * np.log2(values), .75) - np.quantile(12 * np.log2(values), .25)
        self.assertAlmostEqual(rows[0]["features"]["f0_iqr_semitones"], expected)
        self.assertAlmostEqual(rows[0]["valid_fraction"]["f0_iqr_semitones"], .8 / 5)
        rows, _ = build_windows(*self.sources(pitch=pitch[:2]), [[0, 5]])
        self.assertIsNone(rows[0]["features"]["f0_iqr_semitones"])

    def test_f0_outside_detected_speech_is_not_used(self):
        pitch = [{"t": i / 10, "end": (i + 1) / 10, "voiced": True, "f0_hz": 200}
                 for i in range(10)]
        rows, _ = build_windows(*self.sources(pitch=pitch, speech=[[2, 5]]), [[0, 5]])
        self.assertIsNone(rows[0]["features"]["f0_iqr_semitones"])

    def test_finite_but_clipped_gaze_is_excluded_and_80_percent_gate_is_exact(self):
        rows, _ = build_windows(*self.sources(gaze=gaze_samples(invalid=range(6))), [[0, 5]])
        self.assertIsNone(rows[0]["features"]["gaze_yaw_iqr_deg"])
        self.assertAlmostEqual(rows[0]["valid_fraction"]["gaze_yaw_iqr_deg"], .76)
        rows, _ = build_windows(*self.sources(gaze=gaze_samples(invalid=range(5))), [[0, 5]])
        self.assertIsNotNone(rows[0]["features"]["gaze_yaw_iqr_deg"])
        self.assertAlmostEqual(rows[0]["valid_fraction"]["gaze_yaw_iqr_deg"], .8)

    def test_five_token_ratio_threshold_preserves_repeats_fillers_and_metatalk(self):
        words = [{"start": i + .1, "end": i + .3, "word": token, "probability": .9}
                 for i, token in enumerate([" um,", " I", " I", " think", " now."])]
        rows, _ = build_windows(*self.sources(words=words, asr_status="complete"), [[0, 5]])
        self.assertAlmostEqual(rows[0]["features"]["recognized_words_per_minute"], 60)
        self.assertAlmostEqual(rows[0]["features"]["uh_um_per_100_tokens"], 20)
        self.assertAlmostEqual(rows[0]["features"]["immediate_repeats_per_100_tokens"], 20)
        self.assertAlmostEqual(rows[0]["features"]["metatalk_cues_per_minute"], 12)
        rows, _ = build_windows(*self.sources(words=words[:4], asr_status="complete"), [[0, 5]])
        self.assertIsNone(rows[0]["features"]["uh_um_per_100_tokens"])
        self.assertIsNone(rows[0]["features"]["immediate_repeats_per_100_tokens"])
        self.assertAlmostEqual(rows[0]["features"]["recognized_words_per_minute"], 48)

    def test_partly_untimed_asr_does_not_prove_cue_absence(self):
        rows, _ = build_windows(*self.sources(asr_status="complete_with_untimed_words"), [[0, 5]])
        self.assertIsNone(rows[0]["features"]["metatalk_cues_per_minute"])

    def test_numerical_asr_utterance_retains_rendered_numbers_as_single_tokens(self):
        # A Fermi-style answer must retain ASR numbers. This measures the draft's
        # rendering, not the number of words used to pronounce each number.
        rendered = [" 25,", " 25", " um,", " 1,000", " 2.5."]
        words = [{"start": i + .1, "end": i + .3, "word": word, "probability": .9}
                 for i, word in enumerate(rendered)]
        rows, metadata = build_windows(*self.sources(words=words, asr_status="complete"), [[0, 5]])
        self.assertAlmostEqual(rows[0]["features"]["recognized_words_per_minute"], 60)
        self.assertAlmostEqual(rows[0]["features"]["uh_um_per_100_tokens"], 20)
        self.assertAlmostEqual(rows[0]["features"]["immediate_repeats_per_100_tokens"], 20)
        self.assertIn("not reconstructed spoken-word count", metadata["numeric_token_caveat"])

    def test_touching_regions_passed_directly_keep_lexical_and_timing_boundaries(self):
        words = [{"start": 4.8, "end": 4.9, "word": " I", "probability": .9},
                 {"start": 5.1, "end": 5.2, "word": " I", "probability": .9},
                 {"start": 5.3, "end": 5.4, "word": " think", "probability": .9},
                 {"start": 6.1, "end": 6.2, "word": " 25", "probability": .9},
                 {"start": 7.1, "end": 7.2, "word": " 1,000", "probability": .9},
                 {"start": 8.1, "end": 8.2, "word": " 2.5", "probability": .9}]
        rows, metadata = build_windows(*self.sources(words=words, asr_status="complete", speech=[[0, 4], [6, 10]]),
                                       [[0, 5], [5, 10]], reviewed=True)
        self.assertEqual(metadata["response_regions"], [[0, 5], [5, 10]])
        self.assertEqual(metadata["internal_pause_intervals"], [])
        self.assertEqual([(row["start"], row["end"]) for row in rows], [(0, 5), (5, 10)])
        self.assertEqual(rows[1]["features"]["immediate_repeats_per_100_tokens"], 0)

    def test_return_matching_uses_full_response_beyond_window_edge(self):
        sources = self.sources(visual=visual_samples(excursions=[48]), speech=[[0, 4], [5.2, 10]])
        rows, metadata = build_windows(*sources, [[0, 10]])
        self.assertAlmostEqual(rows[0]["features"][COORDINATION_FEATURES[1]], .3)
        self.assertEqual(rows[0]["coordination_counts"]["matched_returns"], 1)
        self.assertIsNone(rows[1]["features"][COORDINATION_FEATURES[1]])
        self.assertAlmostEqual(metadata["return_events"][0]["return_time"], 4.9)

    def test_return_tie_uses_earlier_resumption(self):
        sources = self.sources(visual=visual_samples(excursions=[39]), speech=[[0, 2], [3, 4], [5, 10]])
        rows, _ = build_windows(*sources, [[0, 10]])
        self.assertAlmostEqual(rows[0]["features"][COORDINATION_FEATURES[1]], -1)

    def test_return_outside_two_seconds_is_missing_not_zero(self):
        sources = self.sources(visual=visual_samples(excursions=[9]), speech=[[0, 2], [4, 10]])
        rows, _ = build_windows(*sources, [[0, 10]])
        self.assertIsNone(rows[0]["features"][COORDINATION_FEATURES[1]])
        self.assertEqual(rows[0]["coordination_counts"]["unmatched_returns"], 1)

    def test_return_does_not_bridge_invalid_frame_or_response_boundary(self):
        sources = self.sources(visual=visual_samples(excursions=[39], invalid=[40]), speech=[[0, 2], [5, 10]])
        rows, metadata = build_windows(*sources, [[0, 10]])
        self.assertEqual(metadata["return_events"], [])
        self.assertIsNone(rows[0]["features"][COORDINATION_FEATURES[1]])
        sources = self.sources(visual=visual_samples(excursions=[49]), speech=[[0, 3], [6, 10]])
        _, metadata = build_windows(*sources, [[0, 5], [5, 10]])
        self.assertEqual(metadata["return_events"], [])
        self.assertEqual(metadata["internal_pause_intervals"], [])

    def test_coordination_overlap_uses_joint_valid_denominator(self):
        sources = self.sources(visual=visual_samples(excursions=range(10, 20)), speech=[[0, 1], [2, 10]])
        rows, _ = build_windows(*sources, [[0, 5]])
        self.assertAlmostEqual(rows[0]["features"][COORDINATION_FEATURES[0]], 1 / 5)
        sources = self.sources(visual=visual_samples(invalid=range(11)), speech=[[0, 1], [2, 10]])
        rows, _ = build_windows(*sources, [[0, 5]])
        self.assertIsNone(rows[0]["features"][COORDINATION_FEATURES[0]])

    def test_whitelist_grid_and_unreviewed_readiness(self):
        rows, metadata = build_windows(*self.sources(), [[.1, 10]])
        self.assertEqual([(row["start"], row["end"]) for row in rows], [(5, 10)])
        self.assertEqual(set(rows[0]["features"]), set(PRIMARY_FEATURES + COORDINATION_FEATURES))
        self.assertEqual(len(rows[0]["features"]), 14)
        self.assertFalse(metadata["response_regions_reviewed"])
        self.assertFalse(metadata["modeling_ready"])
        self.assertTrue(metadata["warnings"])
        _, metadata = build_windows(*self.sources(), [[0, 5]], reviewed=True)
        self.assertFalse(metadata["modeling_ready"])

    def test_partial_extractor_artifact_is_not_used(self):
        visual, audio, openface = self.sources()
        visual["status"], openface["status"] = "failed", "partial"
        rows, _ = build_windows(visual, audio, openface, [[0, 5]])
        self.assertIsNone(rows[0]["features"]["head_pitch_median_deg"])
        self.assertIsNone(rows[0]["features"]["gaze_yaw_iqr_deg"])

    def test_no_window_or_pause_crosses_touching_response_regions(self):
        rows, metadata = build_windows(*self.sources(speech=[[0, 2], [4, 6]]), [[0, 3], [3, 6]])
        self.assertEqual(rows, [])
        self.assertEqual(metadata["internal_pause_intervals"], [])


if __name__ == "__main__":
    unittest.main()
