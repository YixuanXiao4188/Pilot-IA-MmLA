"""Export-integrity regressions using synthetic metadata and opaque media bytes.

All audits use decode=False: these tests make no media/detector accuracy claim.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import stat
import tempfile
import unittest
import uuid
import warnings
import zipfile

from pilot_features.exports import ExportSource, audit_export


WHEN = "2026-12-06T20:00:00Z"
PARTICIPANT = "00dc5416-a78e-4c0e-93fe-c9a51688ec0c"
RESPONSE = "67851eba-47d8-428b-864c-b8cd45d2dacb"


def annotation(start=0., end=5., label="thinking", *, uncertain=False):
    return {"id": str(uuid.uuid4()), "start": start, "end": end,
            "labelID": label, "labelText": label, "isUncertain": uncertain,
            "createdAt": WHEN}


def response(*, identifier=RESPONSE, role="interview", duration=10., question="q1", annotations=None):
    return {"id": identifier, "questionID": question, "role": role,
            "relativeFile": f"recordings/{role}-{identifier}.mov", "duration": duration,
            "startedAt": WHEN, "annotations": [] if annotations is None else annotations,
            "followUpShown": False}


def session():
    return {"schemaVersion": 1,
            "assignment": {"participantID": PARTICIPANT, "participantCode": "SYNTHETIC",
                           "condition": "unassisted", "source": "researcherAssigned", "assignedAt": WHEN},
            "bank": {"version": "synthetic-test", "isPlaceholder": False,
                     "questions": [{"id": "q1", "kind": "caseStudy", "difficulty": "easy", "prompt": "Synthetic question"}],
                     "readingText": "Synthetic text", "readingPrompt": "Read."},
            "startedAt": WHEN, "stage": "complete", "questionIndex": 1,
            "responses": [response(annotations=[annotation()])],
            "interruptedRecordings": [], "preflightVerified": True,
            "annotationProtocolVersion": "quotes-10s-union80-v1"}


def write_export(root: Path, record=None) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    record = session() if record is None else copy.deepcopy(record)
    (root / "session.json").write_text(json.dumps(record))
    event = {"type": "synthetic_test", "wall_time": WHEN, "host_uptime_seconds": 10.,
             "app_elapsed_seconds": 1., "details": {}}
    (root / "events.jsonl").write_text(json.dumps(event) + "\n")
    for item in record["responses"]:
        media = root / item["relativeFile"]
        media.parent.mkdir(parents=True, exist_ok=True)
        media.write_bytes(b"opaque test bytes; decode is intentionally disabled")
    files = {}
    for file in root.rglob("*"):
        if file.is_file() and file.name != "manifest.json":
            data = file.read_bytes()
            files[file.relative_to(root).as_posix()] = {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    manifest = {"format": "interview-pilot-export-v1", "participant_id": PARTICIPANT,
                "exported_at": WHEN, "metadata": {"annotation_protocol": "quotes-10s-union80-v1"},
                "files": files}
    (root / "manifest.json").write_text(json.dumps(manifest))
    return root


def zip_export(root: Path, target: Path, *, extra=None, duplicate=False):
    with zipfile.ZipFile(target, "w") as archive:
        for file in sorted(root.rglob("*")):
            if file.is_file():
                archive.write(file, f"{PARTICIPANT}/{file.relative_to(root).as_posix()}")
        if extra:
            archive.writestr(extra[0], extra[1])
        if duplicate:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                archive.writestr(f"{PARTICIPANT}/session.json", (root / "session.json").read_bytes())
    return target


class ExportAuditTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)

    def audit(self, path):
        return audit_export(path, self.base / "audit-output", decode=False)

    def test_valid_directory_and_zip_have_equal_metadata_audits(self):
        root = write_export(self.base / "participant")
        directory = self.audit(root)
        archive = self.audit(zip_export(root, self.base / "export.zip"))
        for result in (directory, archive):
            self.assertTrue(result["integrity_pass"], result)
            self.assertFalse(result["extraction_accuracy_verified"])
            self.assertEqual(result["main_interview"]["duration_seconds"], 10)
            self.assertEqual(result["main_interview"]["coverage_fraction"], .5)

    def test_outputs_cannot_modify_manifest_governed_source_tree(self):
        root = write_export(self.base / "participant")
        original = {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}
        for out in (root, root / "derived"):
            with self.subTest(out=out):
                with self.assertRaisesRegex(ValueError, "outside"):
                    audit_export(root, out, decode=False)
        after = {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}
        self.assertEqual(original, after)

    def test_boolean_duration_and_schema_are_not_valid_numbers(self):
        record = session()
        record["responses"][0]["duration"] = True
        result = self.audit(write_export(self.base / "bad-duration", record))
        self.assertFalse(result["integrity_pass"])
        record = session()
        record["schemaVersion"] = True
        result = self.audit(write_export(self.base / "bad-schema", record))
        self.assertFalse(result["integrity_pass"])

    def test_coverage_unions_different_labels_and_separates_uncertain_from_uncovered(self):
        record = session()
        record["responses"][0]["annotations"] = [
            annotation(0, 5, "thinking"), annotation(4, 7, "speaking"),
            annotation(6, 9, "cannot-remember", uncertain=True)]
        result = self.audit(write_export(self.base / "participant", record))
        self.assertTrue(result["integrity_pass"], result)
        profile = result["responses"][0]["annotations"]
        self.assertEqual(profile["covered_seconds"], 9)
        self.assertEqual(profile["substantive_seconds"], 7)
        self.assertEqual(profile["uncertain_only_seconds"], 2)
        self.assertEqual(profile["coverage_fraction"], .9)
        # One second is unannotated, distinct from two uncertain-only seconds.
        self.assertEqual(result["main_interview"]["duration_seconds"] - profile["covered_seconds"], 1)

    def test_practice_and_reading_do_not_change_main_interview_coverage(self):
        record = session()
        for role in ("practice", "reading"):
            record["responses"].append(response(identifier=str(uuid.uuid4()), role=role,
                                                 duration=20., question=role,
                                                 annotations=[annotation(0, 10), annotation(10, 20)]))
        result = self.audit(write_export(self.base / "participant", record))
        self.assertTrue(result["integrity_pass"], result)
        self.assertEqual(result["main_interview"], {"clips": 1, "duration_seconds": 10.,
                                                    "covered_seconds": 5., "coverage_fraction": .5})

    def test_checksum_mutation_is_detected(self):
        root = write_export(self.base / "participant")
        media = root / session()["responses"][0]["relativeFile"]
        media.write_bytes(b"changed after export")
        result = self.audit(root)
        self.assertFalse(result["integrity_pass"])
        self.assertTrue(any("Checksum/size mismatch" in issue for issue in result["issues"]))

    def test_missing_response_media_is_detected(self):
        root = write_export(self.base / "participant")
        name = session()["responses"][0]["relativeFile"]
        (root / name).unlink()
        result = self.audit(root)
        self.assertFalse(result["integrity_pass"])
        self.assertIn(name, result["missing_files"])
        self.assertTrue(any("media" in issue.lower() for issue in result["responses"][0]["issues"]))

    def test_incomplete_questions_and_interrupted_recordings_are_visible(self):
        record = session()
        record["stage"] = "question"
        record["bank"]["questions"].append({"id": "q2", "kind": "logic", "prompt": "Pending", "difficulty": "easy"})
        draft = {"id": str(uuid.uuid4()), "questionID": "q2", "role": "interview",
                 "relativeFile": "recordings/interrupted.mov", "startedAt": WHEN, "followUpShown": False}
        record["interruptedRecordings"] = [draft]
        record["activeRecording"] = dict(draft, id=str(uuid.uuid4()), relativeFile="recordings/active.mov")
        result = self.audit(write_export(self.base / "participant", record))
        self.assertEqual(result["missing_questions"], ["q2"])
        self.assertEqual(result["interrupted_recordings"], 1)
        self.assertTrue(result["active_recording"])
        self.assertTrue(result["warnings"])
        self.assertEqual(result["main_interview"]["clips"], 1)

    def test_annotations_missing_required_identity_uncertainty_or_date_fail_audit(self):
        for field in ("id", "isUncertain", "createdAt"):
            with self.subTest(field=field):
                record = session()
                record["responses"][0]["annotations"][0].pop(field)
                root = write_export(self.base / field, record)
                result = self.audit(root)
                self.assertFalse(result["integrity_pass"], result)
                self.assertTrue(result["responses"][0]["issues"])

    def test_invalid_annotation_types_fail_audit(self):
        for field, value in (("id", "not-a-uuid"), ("isUncertain", "false"),
                             ("createdAt", "not-a-date"), ("start", True)):
            with self.subTest(field=field):
                record = session()
                record["responses"][0]["annotations"][0][field] = value
                result = self.audit(write_export(self.base / field, record))
                self.assertFalse(result["integrity_pass"], result)

    def test_same_label_overlap_fails_but_adjacency_is_valid(self):
        record = session()
        record["responses"][0]["annotations"] = [annotation(0, 4), annotation(3, 6)]
        result = self.audit(write_export(self.base / "overlap", record))
        self.assertFalse(result["integrity_pass"])
        record["responses"][0]["annotations"] = [annotation(0, 4), annotation(4, 6)]
        result = self.audit(write_export(self.base / "adjacent", record))
        self.assertTrue(result["integrity_pass"], result)
        self.assertEqual(result["main_interview"]["covered_seconds"], 6)

    def test_wrapper_directory_rejects_symlink_participant_root(self):
        root = write_export(self.base / "outside")
        wrapper = self.base / "wrapper"
        wrapper.mkdir()
        (wrapper / "linked-participant").symlink_to(root, target_is_directory=True)
        with self.assertRaises(ValueError):
            with ExportSource(wrapper):
                pass

    def test_directory_media_path_rejects_traversal_and_unlisted_member(self):
        root = write_export(self.base / "participant")
        for name in ("../outside.mov", "missing.mov", "/tmp/outside.mov"):
            with self.subTest(name=name), ExportSource(root) as source:
                with self.assertRaises(ValueError):
                    with source.media_path(name, self.base / "cache"):
                        pass

    def test_zip_rejects_path_traversal_absolute_and_backslash_entries(self):
        root = write_export(self.base / "participant")
        for index, name in enumerate((f"{PARTICIPANT}/../escape.txt", "/outside.txt", f"{PARTICIPANT}\\escape.txt")):
            archive = zip_export(root, self.base / f"unsafe-{index}.zip", extra=(name, b"unsafe"))
            with self.subTest(name=name), self.assertRaises(ValueError):
                with ExportSource(archive):
                    pass

    def test_zip_rejects_duplicate_members(self):
        root = write_export(self.base / "participant")
        archive = zip_export(root, self.base / "duplicate.zip", duplicate=True)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            with ExportSource(archive):
                pass

    def test_zip_rejects_symlink_member(self):
        root = write_export(self.base / "participant")
        link = zipfile.ZipInfo(f"{PARTICIPANT}/link")
        link.create_system = 3
        link.external_attr = (stat.S_IFLNK | 0o777) << 16
        archive = zip_export(root, self.base / "symlink.zip", extra=(link, b"../../outside"))
        with self.assertRaises(ValueError):
            with ExportSource(archive):
                pass


if __name__ == "__main__":
    unittest.main()
