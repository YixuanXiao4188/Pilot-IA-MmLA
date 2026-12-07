"""Real acoustic checks plus interval/provenance contracts (no accuracy claim)."""
import math
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from pilot_features import audio
from pilot_features.common import read_jsonl


class AudioTimelineTests(unittest.TestCase):
    def test_unpadded_speech_boundaries_and_no_gap_fill(self):
        probabilities = [0.9] * 10 + [0.1] * 5 + [0.8] * 8 + [0.1] * 5
        found = audio._speech_from_probabilities(probabilities, len(probabilities) * 512)
        np.testing.assert_allclose(found, [[0, 0.32], [0.48, 0.736]])

    def test_short_speech_is_not_promoted_and_tail_is_clipped(self):
        self.assertEqual(audio._speech_from_probabilities([0.9] * 3, 1500), [])
        self.assertEqual(audio._speech_from_probabilities([0.9] * 10, 4500), [[0, 4500 / 16000]])

    def test_nonfinite_vad_probabilities_fail(self):
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            audio._speech_from_probabilities([float("nan")], 512)

    def test_validity_intervals_clip_and_union_only_touching_spans(self):
        self.assertEqual(audio._normalize_intervals([[-1, .2], [.2, .4], [.8, 2], [math.nan, 1]], 1),
                         [[0, .4], [.8, 1]])
        self.assertEqual(list(audio._sample_ranges([[.00004, .001]], 16000, 100)), [(1, 16)])

    def test_cached_model_with_wrong_hash_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / f"silero-vad-{audio.SILERO_VERSION}.onnx"
            path.write_bytes(b"x" * 100001)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                audio._ensure_silero_model(Path(directory))

    def test_cached_official_silero_runs_real_cpu_inference_without_crossing_gap(self):
        model_dir = Path(".local-data/ml-models")
        if not (model_dir / f"silero-vad-{audio.SILERO_VERSION}.onnx").is_file():
            self.skipTest("Official Silero artifact not cached; tests never download models")
        speech, probabilities, metadata = audio.detect_speech(
            np.zeros(32000, dtype=np.float32), 16000, [[0, .7], [1.2, 2]], model_dir)
        self.assertEqual(speech, [])
        self.assertEqual(metadata["sha256"], audio.SILERO_SHA256)
        self.assertTrue(all(math.isfinite(row["speech_probability"]) for row in probabilities))
        self.assertTrue(all(row["end"] <= .7 + 1e-9 or row["t"] >= 1.2 - 1e-9 for row in probabilities))


class PraatMeasurementTests(unittest.TestCase):
    """Known waveform values test the real Praat implementation, not a mock."""
    def test_tone_f0_rms_and_source_offset(self):
        sample_rate = 16000
        waveform = np.zeros(round(2.2 * sample_rate), dtype=np.float32)
        clock = np.arange(round(1.2 * sample_rate)) / sample_rate
        waveform[sample_rate:] = .25 * np.sin(2 * np.pi * 200 * clock)
        rows, metadata = audio.measure_pitch_rms(waveform, sample_rate, [[1, 2.2]])
        f0 = [row["f0_hz"] for row in rows if row["voiced"]]
        self.assertGreater(len(f0), 90)
        self.assertAlmostEqual(float(np.median(f0)), 200, delta=2)
        self.assertAlmostEqual(float(np.median([row["rms"] for row in rows])), .25 / math.sqrt(2), delta=.003)
        self.assertAlmostEqual(rows[0]["t"], 1)
        self.assertAlmostEqual(rows[-1]["end"], 2.2)
        self.assertEqual(metadata["engine"], "Praat via Parselmouth")

    def test_silence_is_not_voiced_and_invalid_gap_has_no_rows(self):
        waveform = np.zeros(16000, dtype=np.float32)
        rows, _ = audio.measure_pitch_rms(waveform, 16000, [[0, .3], [.7, 1]])
        self.assertTrue(all(row["f0_hz"] is None and not row["voiced"] for row in rows))
        self.assertTrue(all(row["rms"] == 0 for row in rows))
        self.assertTrue(all(row["end"] <= .3 + 1e-9 or row["t"] >= .7 - 1e-9 for row in rows))
        self.assertEqual(len(rows), 60)


class ExtractionContractTests(unittest.TestCase):
    def test_component_failure_stays_explicit_and_asr_is_blocked(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            signal = np.zeros(16000, dtype=np.float32)
            with patch("pilot_features.media.read_audio", return_value=(signal, 16000, [[0, 1]])), \
                 patch.object(audio, "detect_speech", side_effect=RuntimeError("model missing")):
                result = audio.extract_audio(Path("fixture.mov"), output, output / "models")
            self.assertEqual(result["vad_status"], "unavailable")
            self.assertEqual(result["asr_status"], "blocked_vad_unavailable")
            self.assertEqual(result["status"], "partial")
            self.assertGreater(len(list(read_jsonl(result["pitch_file"]))), 0)
            self.assertEqual(list(read_jsonl(result["words_file"])), [])
            self.assertTrue(any("response-region" in warning for warning in result["warnings"]))

    def test_no_speech_does_not_run_asr_and_replaces_stale_artifact(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            (output / "transcript_draft.txt").write_text("stale transcription")
            with patch("pilot_features.media.read_audio", return_value=(np.zeros(16000), 16000, [[0, 1]])), \
                 patch.object(audio, "detect_speech", return_value=([], [], {})), \
                 patch.object(audio, "transcribe_draft") as transcribe:
                result = audio.extract_audio(Path("fixture.mov"), output, output / "models")
            transcribe.assert_not_called()
            self.assertEqual(result["asr_status"], "insufficient_speech")
            self.assertEqual((output / "transcript_draft.txt").read_text(), "")

    def test_words_retain_draft_text_and_map_each_valid_span_to_source_time(self):
        # This mock checks the public ASR timing contract, not recognition quality.
        class FakeModel:
            def __init__(self):
                self.calls = []

            def transcribe(self, signal, **kwargs):
                self.calls.append(kwargs)
                words = [SimpleNamespace(start=.1, end=.3, word=" um", probability=.8),
                         SimpleNamespace(start=.3, end=.3, word=" I", probability=.7)]
                segment = SimpleNamespace(start=.1, end=.3, text=" um I", words=words,
                                          avg_logprob=-.3, no_speech_prob=.1)
                return iter([segment]), SimpleNamespace()

        model = FakeModel()
        with patch.object(audio, "_load_whisper", return_value=(model, {})):
            words, segments, untimed, _ = audio.transcribe_draft(
                np.zeros(48000, dtype=np.float32), 16000, [[0, 1], [2, 3]],
                [[.1, .6], [2.1, 2.6]], Path("models"), "small.en")
        self.assertEqual([word["word"] for word in words], [" um", " um"])
        np.testing.assert_allclose([word["start"] for word in words], [.1, 2.1])
        self.assertEqual([segment["text"] for segment in segments], [" um I", " um I"])
        self.assertEqual(len(untimed), 2)
        self.assertEqual(model.calls[0]["language"], "en")
        self.assertFalse(model.calls[0]["condition_on_previous_text"])

    def test_unknown_model_id_rejected_before_any_download(self):
        with self.assertRaisesRegex(ValueError, "official English"):
            audio._load_whisper("someone/unreviewed-model", "models")

    def test_cached_whisper_model_avoids_network_metadata_checks(self):
        with tempfile.TemporaryDirectory() as directory:
            cached = Path(directory) / "cached"
            cached.mkdir()
            (cached / "model.bin").write_bytes(b"fixture model; inference mocked for cache contract")
            audio._load_whisper.cache_clear()
            self.addCleanup(audio._load_whisper.cache_clear)
            with patch("faster_whisper.utils.download_model", return_value=str(cached)) as download, \
                 patch("faster_whisper.WhisperModel", return_value=object()):
                _model, metadata = audio._load_whisper("tiny.en", directory)
            self.assertEqual(download.call_count, 1)
            self.assertTrue(download.call_args.kwargs["local_files_only"])
            self.assertIn("model.bin", metadata["model_artifact_sha256"])

    def test_whisper_download_fallback_occurs_only_after_actual_cache_miss(self):
        from huggingface_hub.errors import LocalEntryNotFoundError
        with tempfile.TemporaryDirectory() as directory:
            cached = Path(directory) / "cached"
            cached.mkdir()
            audio._load_whisper.cache_clear()
            self.addCleanup(audio._load_whisper.cache_clear)
            with patch("faster_whisper.utils.download_model", side_effect=[LocalEntryNotFoundError("not cached"), str(cached)]) as download, \
                 patch("faster_whisper.WhisperModel", return_value=object()):
                audio._load_whisper("tiny.en", directory)
            self.assertEqual([call.kwargs["local_files_only"] for call in download.call_args_list], [True, False])
            audio._load_whisper.cache_clear()
            with patch("faster_whisper.utils.download_model", side_effect=RuntimeError("unexpected cache failure")) as download:
                with self.assertRaisesRegex(RuntimeError, "unexpected cache failure"):
                    audio._load_whisper("tiny.en", directory)
            self.assertEqual(download.call_count, 1)


if __name__ == "__main__":
    unittest.main()
