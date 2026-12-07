"""Small software controls for the independent artifact verifier only."""
import importlib.util
import gzip
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

PATH = Path(__file__).with_name("verify_combined.py")
SPEC = importlib.util.spec_from_file_location("independent_cohort_verifier", PATH)
qa = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(qa)


class VerificationControls(unittest.TestCase):
    def test_recomputed_visual_tracks_cannot_cross_quarantine_or_keep_prior_motion(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp);safe_dir = root / "timing_safe_visual_events";safe_dir.mkdir()
            block = {"policy": "exact-duplicate-video-PTS-quarantine-v1", "source_sha256": qa.RECOVERY_SOURCE, "masked_visual_windows": [[0,5]]}
            artifacts = {}
            contents = {"tracks_file": {"t":5.,"end":5.1,"features":{"head_angular_speed_deg_s":None}},
                        "gaze_tracks_file":{"t":5.,"end":5.2,"features":{"gaze_angular_speed_deg_s":None}},
                        "events_file":{"start":5.3,"end":5.4,"type":"candidate"}}
            for name,row in contents.items():
                p = safe_dir / (name + ".jsonl");p.write_text(json.dumps(row)+'\n');artifacts[name] = {"path":str(p),"sha256":qa.sha(p)}
            metadata = {"source_scope":"source_timing_quarantine_recomputed_from_saved_neural_outputs",
                        "source_timing_recovery":{**block,"usable_visual_regions":[[5.,10.]],"event_and_motion_references_recomputed":True},
                        "source_artifacts":artifacts}
            research = root / "research_result.json"
            def save():research.write_text(json.dumps({"components":{"research_visual":{"metadata":metadata}}}))
            save();parent = {"source":{"sha256":qa.RECOVERY_SOURCE},"source_timing_recovery":block}
            record = {"source_timing_recovery":block,"research_receipt":str(research),"duration_seconds":10.}
            previous = qa.RECOVERY_PROOF;qa.RECOVERY_PROOF = {"valid":True,"block":block}
            try:
                good = qa.Audit();qa.audit_timing_safe_research(good,root,record,parent)
                self.assertTrue(all(c['passed'] for c in good.checks))
                bad_path = Path(artifacts['tracks_file']['path']);bad_path.write_text('{"t":5,"end":5.1,"features":{"head_angular_speed_deg_s":90}}\n')
                artifacts['tracks_file']['sha256'] = qa.sha(bad_path);save()
                motion = qa.Audit();qa.audit_timing_safe_research(motion,root,record,parent)
                self.assertFalse(next(c['passed'] for c in motion.checks if c['check'].endswith(':first_safe_motion_has_no_previous_sample:tracks_file')))
                event_path = Path(artifacts['events_file']['path']);event_path.write_text('{"start":4.99,"end":5.1}\n')
                artifacts['events_file']['sha256'] = qa.sha(event_path);save()
                event = qa.Audit();qa.audit_timing_safe_research(event,root,record,parent)
                self.assertFalse(next(c['passed'] for c in event.checks if c['check'].endswith(':no_quarantined_event_history')))
            finally:qa.RECOVERY_PROOF = previous

    def test_timing_exception_is_bound_to_one_source_one_frame_and_one_visual_window(self):
        block = {"policy": "exact-duplicate-video-PTS-quarantine-v1", "source_sha256": qa.RECOVERY_SOURCE,
            "decoded_video_frames": 3991, "presented_video_frames": 3990, "discarded_zero_exposure_frame_indices": [31],
            "retained_duplicate_frame_index": 32, "duplicate_pts_seconds": 1.09986, "masked_visual_windows": [[0, 5]],
            "original_media_status": "fail", "original_media_issues": ["Nonmonotonic video PTS"],
            "no_source_bytes_changed": True, "no_clock_shift": True, "runtime_trace_sha256": "trace", "runtime_full_trace_checked": True}
        self.assertTrue(qa.timing_block_valid(block, "trace"))
        for field, wrong in [("source_sha256", "another-source"), ("presented_video_frames", 3991),
                             ("retained_duplicate_frame_index", 31), ("masked_visual_windows", [[0, 1.1]]),
                             ("original_media_status", "pass"), ("no_clock_shift", False), ("runtime_full_trace_checked", False)]:
            bad = deepcopy(block);bad[field] = wrong
            with self.subTest(field=field):self.assertFalse(qa.timing_block_valid(bad, "trace"))
        self.assertFalse(qa.timing_block_valid(block, "different-runtime-trace"))

    def test_source_exposure_does_not_double_count_overlaps(self):
        self.assertEqual(qa.exposure([[0, 2], [1, 3], [4, 5]], 0, 5), 4)
        self.assertEqual(qa.exposure([[0, 1], [4, 5]], 1, 4), 0)

    def test_selected_boundary_does_not_invalidate_full_source_word(self):
        words = [{"start": 1.5, "end": 2.5}, {"start": 3., "end": 4.}]
        selected = qa.boundary_word_profile(words, [[2., 5.]], [[0., 5.]])
        full = qa.boundary_word_profile(words, [[0., 5.]], [[0., 5.]])
        self.assertEqual(selected["boundary_word_count"], 1)
        self.assertEqual(selected["retained_timed_words"], 1)
        self.assertEqual(full["boundary_word_count"], 0)
        self.assertEqual(full["retained_timed_words"], 2)

    def test_midpoint_outside_selected_region_is_not_a_selected_drop(self):
        profile = qa.boundary_word_profile([{"start": 1., "end": 2.1}], [[2., 5.]], [[0., 5.]])
        self.assertEqual(profile["boundary_word_count"], 0)
        self.assertEqual(profile["retained_timed_words"], 0)

    def test_touching_regions_preserve_boundary_and_source_gaps_are_not_whole_words(self):
        words = [{"start": 1.5, "end": 2.5}]
        self.assertEqual(qa.boundary_word_profile(words, [[0., 2.], [2., 5.]], [[0., 5.]])["boundary_word_count"], 1)
        self.assertEqual(qa.boundary_word_profile(words, [[0., 5.]], [[0., 2.2], [3., 5.]])["boundary_word_count"], 1)

    def test_untimed_word_masks_segment_not_fabricated_word_duration(self):
        result = qa.localize_asr_uncertainty([{"start": 6., "end": 6.}], [{"start": 5., "end": 9.}])
        self.assertEqual(result, {"global_mask": False, "intervals": [[5., 9.]]})
        self.assertEqual(qa.exposure(result["intervals"], 0, 5), 0)
        self.assertEqual(qa.exposure(result["intervals"], 5, 10), 4)

    def test_shared_segment_boundary_masks_both_and_unknown_anchor_global(self):
        segments = [{"start": 0., "end": 5.}, {"start": 5., "end": 10.}]
        self.assertEqual(qa.localize_asr_uncertainty([{"start": 5., "end": 5.}], segments)["intervals"], [[0., 10.]])
        self.assertTrue(qa.localize_asr_uncertainty([{"start": 12., "end": 12.}], segments)["global_mask"])

    def test_partial_admission_requires_sealed_successful_raw_inputs(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            files = {}
            audio = {"status": "complete", "vad_status": "complete", "pitch_status": "complete", "asr_status": "complete_with_untimed_words"}
            for field in ("words_file", "untimed_words_file", "transcript_segments_file"):
                path = root / (field + ".jsonl");path.write_text('{"start":1,"end":1}\n')
                audio[field] = str(path);files[path.name] = {"size": path.stat().st_size, "sha256": qa.sha(path)}
            receipt = {"audio": audio, "suite_steps_finished": False, "extractors_completed": True}
            for field in ("visual", "openface", "visual_events", "openface_summaries", "acoustics"):
                receipt[field] = {"status": "complete"}
            receipt["language"] = {"status": "partial", "metadata": {"source_asr_status": audio["asr_status"]}}
            receipt["research"] = {"status": "partial", "components": {k: {"status": "partial" if k == "research_speech" else "complete"} for k in ("research_visual", "research_speech", "research_activity")}}
            receipt["all_content"] = {k: receipt[k] for k in ("visual_events", "openface_summaries", "acoustics", "language")}
            components = {k: receipt[k] for k in ("visual", "openface", "audio", "visual_events", "openface_summaries", "acoustics", "language", "research")}
            components.update({"all_content." + k: v for k, v in receipt["all_content"].items()})
            receipt["quality"] = {"component_statuses": {k: v["status"] for k, v in components.items()}}
            self.assertTrue(qa.partial_candidate(receipt, files, root)["eligible_known_timing_partial"])
            Path(audio["words_file"]).write_text("")
            self.assertTrue(qa.partial_candidate(receipt, files, root)["eligible_known_timing_partial"])
            receipt["visual"]["status"] = "failed"
            self.assertFalse(qa.partial_candidate(receipt, files, root)["eligible_known_timing_partial"])
            receipt["visual"]["status"] = "complete"
            files.pop(Path(audio["untimed_words_file"]).name)
            self.assertFalse(qa.partial_candidate(receipt, files, root)["eligible_known_timing_partial"])

    def test_short_source_is_not_a_license_to_admit_ASR_failures_or_make_windows(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp);files = {}
            def save(name, body):
                path = root / name;path.write_text(body);files[name] = {"size": path.stat().st_size, "sha256": qa.sha(path)};return str(path)
            audio = {"status": "complete", "vad_status": "complete", "pitch_status": "complete", "asr_status": "insufficient_speech",
                     "speech_intervals": [[2.3, 2.716]], "valid_intervals": [[.1, 2.8]]}
            for field in ("words_file", "untimed_words_file", "transcript_segments_file"):audio[field] = save(field + ".jsonl", "")
            windows = save("windows.jsonl.gz", "")
            # Plain JSONL is sufficient for fixture inputs; the raw primary grid
            # is a real empty gzip because its filename is fixed by the format.
            with gzip.open(windows, "wt") as stream:stream.write("")
            save("media.json", json.dumps({"container_duration_seconds": 2.9}))
            receipt = {"audio": audio, "suite_steps_finished": False, "extractors_completed": True, "window_count": 0,
                       "regions": [[0., 2.9]], "language": {"status": "unavailable"}}
            for field in ("visual", "openface", "visual_events", "openface_summaries", "acoustics"):receipt[field] = {"status": "complete"}
            receipt["research"] = {"status": "partial", "windows_file": windows, "window_count": 0,
                "components": {k: {"status": "partial" if k == "research_speech" else "complete", "windows_file": windows}
                               for k in ("research_visual", "research_speech", "research_activity")}}
            receipt["all_content"] = {k: receipt[k] for k in ("visual_events", "openface_summaries", "acoustics", "language")}
            components = {k: receipt[k] for k in ("visual", "openface", "audio", "visual_events", "openface_summaries", "acoustics", "language", "research")}
            components.update({"all_content." + k: v for k, v in receipt["all_content"].items()})
            receipt["quality"] = {"component_statuses": {k: v["status"] for k, v in components.items()}}
            control = qa.partial_candidate(receipt, files, root)
            self.assertTrue(control["eligible_known_timing_partial"])
            self.assertEqual(control["policy"], "successful-raw-inference-with-no-full-window-v1")
            self.assertFalse(receipt["suite_steps_finished"])
            save("media.json", json.dumps({"container_duration_seconds": 5.}))
            self.assertFalse(qa.partial_candidate(receipt, files, root)["eligible_known_timing_partial"])
            save("media.json", json.dumps({"container_duration_seconds": 2.9}))
            audio["speech_intervals"] = [[2., 2.5]]
            self.assertFalse(qa.partial_candidate(receipt, files, root)["eligible_known_timing_partial"])
            audio["speech_intervals"] = [[2.3, 2.716]]
            save("words_file.jsonl", '{"start":1,"end":2}\n')
            self.assertFalse(qa.partial_candidate(receipt, files, root)["eligible_known_timing_partial"])
            save("words_file.jsonl", "");receipt["window_count"] = 1
            self.assertFalse(qa.partial_candidate(receipt, files, root)["eligible_known_timing_partial"])
            receipt["window_count"] = 0
            files.pop(Path(audio["untimed_words_file"]).name)
            self.assertFalse(qa.partial_candidate(receipt, files, root)["eligible_known_timing_partial"])

    def test_numeric_zero_is_not_evidence_of_source_qualification(self):
        result = self.native("silent_pause_count", 0., [[0, .4]], vad="complete")
        self.assertEqual(result["numeric_without_source_audio_exposure"], 1)

    def test_incomplete_asr_cannot_become_a_valid_zero(self):
        result = self.native("immediate_repetition_count", 0., [[0, 5]], asr="complete_with_untimed_words")
        self.assertEqual(result["numeric_without_complete_timed_asr"], 1)

    def test_partial_asr_nulls_are_not_numeric_cell_failures(self):
        self.assertEqual(self.native("immediate_repetition_count", None, [[0, 5]], asr="complete_with_untimed_words"), {})

    def test_f0_requires_real_voiced_exposure(self):
        result = self.native("f0_speech_median_hz", 120., [[0, 5]], opportunities={"acoustic_track_s": 5., "speech_voiced_s": .2})
        self.assertEqual(result["numeric_pitch_without_voiced_opportunity"], 1)

    def test_seal_tamper_and_symlink_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = root / "evidence.json"
            data.write_text('{"real":1}')
            manifest = {"format": "interview-derived-artifacts-v1", "files": {"evidence.json": {"size": data.stat().st_size, "sha256": qa.sha(data)}}}
            (root / "derived_manifest.json").write_text(json.dumps(manifest))
            good = qa.Audit();good.seal(root, True)
            self.assertTrue(all(c["passed"] for c in good.checks))
            data.write_text('{"real":2}')
            bad = qa.Audit();bad.seal(root, True)
            self.assertFalse(all(c["passed"] for c in bad.checks))
            real = root / "outside.json";data.rename(real);data.symlink_to(real)
            link = qa.Audit();link.seal(root, True)
            self.assertFalse(all(c["passed"] for c in link.checks))

    def test_swapping_source_block_person_is_detected(self):
        issues, _ = self.combined_fixture(wrong_person=True)
        self.assertEqual(issues["row_metadata_not_bound_to_parent_source"], 1)

    def test_short_source_keeps_metadata_but_cannot_receive_target_or_prediction_rows(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp);(root / "labels").mkdir();(root / "stage1").mkdir()
            (root / "run.json").write_text('{}')
            paths = ("labels/temporal_all_source_windows.jsonl.gz", "labels/temporal_training_windows.jsonl.gz",
                     "stage1/oof_probabilities.jsonl.gz", "stage1/final_model_probabilities.jsonl.gz")
            for name in paths:
                with gzip.open(root / name, "wt") as stream:stream.write("")
            (root / "labels/sources_recordings.json").write_text('[{"source_sha256":"short","role":"interview"}]')
            with gzip.open(root / "recording_probability_sequences.jsonl.gz", "wt") as stream:
                stream.write('{"source_sha256":"short","windows":[]}\n')
            audit = qa.Audit();qa.audit_zero_window_model_rows(audit, root, [{"source_sha256": "short", "role": "interview"}])
            self.assertTrue(all(c["passed"] for c in audit.checks))
            with gzip.open(root / "stage1/oof_probabilities.jsonl.gz", "wt") as stream:
                stream.write('{"source_sha256":"short","start":0,"end":5,"probabilities":{"taking-in":0.2}}\n')
            invalid = qa.Audit();qa.audit_zero_window_model_rows(invalid, root, [{"source_sha256": "short", "role": "interview"}])
            self.assertFalse(next(c["passed"] for c in invalid.checks if c["check"] == "zero_grid:no_target_or_prediction_rows:stage1/oof_probabilities.jsonl.gz"))

    def test_dropping_whole_feature_column_is_detected(self):
        issues, checks = self.combined_fixture(drop_field=True)
        self.assertEqual(issues["row_schema_differs_from_dictionary"], 1)
        self.assertFalse(next(c["passed"] for c in checks if c["check"] == "combined:frozen_18_schema_preserved"))

    def combined_fixture(self, *, wrong_person=False, drop_field=False):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            person = "P06"
            field = "research_visual.head_yaw_mean_deg"
            source = {"export_reference": {"participant_id": person, "response_id": "r1", "question_id": "q1", "role": "interview"}}
            parent = root / "extraction.json";parent.write_text(json.dumps(source))
            run = {"status": "complete", "recordings": [{"source_sha256": "one", "parent_receipt": str(parent),
                    "parent_receipt_sha256": qa.sha(parent), "full_five_second_windows": 1}]}
            (root / "run.json").write_text(json.dumps(run))
            (root / "feature_dictionary.json").write_text(json.dumps({"feature_families": {field: "FE02"}, "feature_definitions": {field: {"definition": "angle"}}}))
            row = {"start": 0, "end": 5, "source_sha256": "one", **source["export_reference"],
                   "features": {field: 3.}, "qualification": {field: True}, "valid_fraction": {field: 1.}}
            if wrong_person:row["participant_id"] = "P03"
            if drop_field:row["features"].clear()
            with gzip.open(root / "all_source_windows.jsonl.gz", "wt") as stream:stream.write(json.dumps(row) + "\n")
            audit = qa.Audit();result = qa.audit_features(audit, root, {"one": source})
            return result["feature_cell_issues"], audit.checks

    def native(self, name, value, valid, *, asr="complete", vad="complete", opportunities=None):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            field = "research_speech." + name
            row = {"start": 0., "end": 5., "features": {field: value},
                   "qualification": {field: value is not None}, "valid_fraction": {field: 1.},
                   "missing_reasons": {field: "incomplete_asr"} if value is None else {}}
            windows = root / "windows.jsonl";windows.write_text(json.dumps(row) + "\n")
            native = root / "speech.jsonl"
            native.write_text(json.dumps({"start": 0., "end": 5., "opportunities": opportunities or {}}) + "\n")
            receipt = {"audio": {"valid_intervals": valid, "vad_status": vad, "asr_status": asr},
                       "source": {"sha256": "fixture-source"},
                       "research": {"windows_file": str(windows), "window_count": 1,
                           "source_sha256": "fixture-source",
                           "metadata": {"feature_families": {field: "FE18"}},
                           "components": {"research_speech": {"windows_file": str(native)}}}}
            audit = qa.Audit();qa.audit_native_research(audit, receipt, "fixture")
            return next(c["detail"] for c in audit.checks if c["check"].endswith(":native_research_numeric_prerequisites"))


if __name__ == "__main__":
    unittest.main()
