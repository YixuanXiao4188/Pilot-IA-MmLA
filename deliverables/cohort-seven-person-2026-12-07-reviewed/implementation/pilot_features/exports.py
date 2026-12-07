"""Read-only export verification with bounded, traversal-safe ZIP reads."""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import shutil
import stat
import tempfile
import uuid
import zipfile
from datetime import datetime
from pathlib import Path, PurePosixPath

from .intervals import duration, union
from .media import probe_media


def safe_relative(name):
    p = PurePosixPath(name)
    return bool(name) and not p.is_absolute() and "\\" not in name and ":" not in name and all(x not in {"", ".", ".."} for x in name.split("/"))


class ExportSource:
    def __init__(self, path):
        self.path, self.archive, self.root = Path(path), None, None

    def __enter__(self):
        if self.path.is_symlink():
            raise ValueError("Export must not be a symbolic link")
        if self.path.is_file():
            self.archive = zipfile.ZipFile(self.path)
            infos = self.archive.infolist()
            if len(infos) > 10000 or sum(i.file_size for i in infos) > 50 * 1024**3:
                self.archive.close()
                raise ValueError("Export exceeds 10,000 entries or 50 GiB uncompressed")
            names = []
            for i in infos:
                if not safe_relative(i.filename.rstrip("/")) or stat.S_ISLNK(i.external_attr >> 16):
                    self.archive.close()
                    raise ValueError(f"Unsafe archive entry: {i.filename}")
                if not i.is_dir():
                    names.append(i.filename)
            if len(names) != len(set(names)):
                self.archive.close()
                raise ValueError("Duplicate ZIP member names")
            manifests = [n for n in names if PurePosixPath(n).name == "manifest.json"]
            if len(manifests) != 1:
                self.archive.close()
                raise ValueError("Expected exactly one export manifest")
            prefix = manifests[0][:-len("manifest.json")]
            if any(not n.startswith(prefix) for n in names):
                self.archive.close()
                raise ValueError("Entries outside the manifest root")
            self.prefix = prefix
            self.names = {n[len(prefix):] for n in names}
        elif self.path.is_dir():
            candidates = [self.path] if (self.path / "manifest.json").is_file() else [p.parent for p in self.path.glob("*/manifest.json")]
            if len(candidates) != 1:
                raise ValueError("Expected one participant export directory")
            if candidates[0].is_symlink():
                raise ValueError("Participant export root must not be a symbolic link")
            self.root = candidates[0].resolve()
            paths = list(self.root.rglob("*"))
            if any(p.is_symlink() for p in paths):
                raise ValueError("Symbolic links are not allowed in exports")
            self.names = {p.relative_to(self.root).as_posix() for p in paths if p.is_file()}
        else:
            raise FileNotFoundError(self.path)
        return self

    def __exit__(self, *args):
        if self.archive:
            self.archive.close()

    def open(self, name):
        if not safe_relative(name) or name not in self.names:
            raise ValueError(f"Missing/unsafe export entry: {name}")
        return self.archive.open(self.prefix + name) if self.archive else (self.root / name).open("rb")

    def json(self, name):
        with self.open(name) as stream:
            raw = stream.read(16 * 1024**2 + 1)
            if len(raw) > 16 * 1024**2:
                raise ValueError("Metadata file exceeds 16 MiB")
            return json.loads(raw)

    @contextlib.contextmanager
    def media_path(self, name, cache_dir):
        if not safe_relative(name) or name not in self.names:
            raise ValueError(f"Missing/unsafe export entry: {name}")
        if not self.archive:
            yield self.root / name
            return
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="clip-", dir=cache_dir) as directory:
            target = Path(directory) / ("source" + PurePosixPath(name).suffix)
            with self.open(name) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=1024**2)
            yield target


def _annotation_profile(response, issues):
    clip_duration = response.get("duration")
    if isinstance(clip_duration, bool) or not isinstance(clip_duration, (int, float)) or not math.isfinite(clip_duration) or clip_duration <= 0:
        issues.append("Response duration is invalid")
        clip_duration = 0
    valid, substantive, identifiers, per_label = [], [], set(), {}
    for annotation in response.get("annotations", []):
        start, end = annotation.get("start"), annotation.get("end")
        identifier, label = annotation.get("id"), annotation.get("labelID")
        try:
            uuid.UUID(identifier)
            if not isinstance(annotation.get("isUncertain"), bool):
                raise ValueError("missing uncertainty flag")
            datetime.fromisoformat(annotation["createdAt"].replace("Z", "+00:00"))
        except (ValueError, TypeError, KeyError, AttributeError):
            issues.append("Missing/malformed annotation ID, uncertainty flag or creation time")
            continue
        if identifier in identifiers:
            issues.append("Duplicate annotation ID")
        identifiers.add(identifier)
        if (isinstance(start, bool) or isinstance(end, bool) or not isinstance(start, (int, float)) or not isinstance(end, (int, float))
                or not math.isfinite(start) or not math.isfinite(end) or start < 0
                or end <= start or end > clip_duration + 1e-6 or end - start > 10 + 1e-6):
            issues.append("Invalid/out-of-bounds annotation interval")
            continue
        if not label or not annotation.get("labelText"):
            issues.append("Empty annotation label")
        if any(max(start, a) < min(end, b) - 1e-9 for a, b in per_label.setdefault(label, [])):
            issues.append("Overlapping intervals with the same label")
        per_label[label].append([start, end])
        valid.append([start, end])
        if annotation.get("isUncertain") is False:
            substantive.append([start, end])
    covered, known = duration(valid), duration(substantive)
    return {"selections": len(response.get("annotations", [])), "covered_seconds": covered,
            "substantive_seconds": known, "uncertain_only_seconds": max(0, covered - known),
            "coverage_fraction": covered / clip_duration if clip_duration else None}


def audit_export(path, output_dir, *, decode=True):
    output_dir = Path(output_dir)
    result = {"source": str(Path(path).resolve()), "issues": [], "warnings": [], "files": [], "responses": [],
              "check_scope": "manifest_session_and_full_media_decode" if decode else "manifest_session_only",
              "media_decode_requested": bool(decode)}
    with ExportSource(path) as source:
        if source.root is not None and (output_dir.resolve() == source.root or source.root in output_dir.resolve().parents):
            raise ValueError("Audit/extraction outputs must be outside the original export directory")
        manifest = source.json("manifest.json")
        result["participant_id"] = manifest.get("participant_id")
        if manifest.get("format") != "interview-pilot-export-v1":
            result["issues"].append("Unsupported manifest format")
        records = manifest.get("files", {})
        if not isinstance(records, dict):
            raise ValueError("Manifest files must be an object")
        expected, actual = set(records), source.names - {"manifest.json"}
        result["missing_files"] = sorted(expected - actual)
        result["unexpected_files"] = sorted(actual - expected)
        if expected != actual:
            result["issues"].append("Archive file list differs from manifest")
        for name, record in sorted(records.items()):
            if not isinstance(record, dict) or type(record.get("size")) is not int or record["size"] < 0 or not isinstance(record.get("sha256"), str):
                result["issues"].append(f"Malformed manifest file record: {name}")
                continue
            if name not in actual or not safe_relative(name):
                result["issues"].append("Missing/unsafe manifest entry")
                continue
            digest, size = hashlib.sha256(), 0
            try:
                with source.open(name) as stream:
                    for chunk in iter(lambda: stream.read(1024**2), b""):
                        digest.update(chunk)
                        size += len(chunk)
                correct = digest.hexdigest() == record.get("sha256") and size == record.get("size")
            except Exception as exc:
                correct = False
                result["issues"].append(f"Entry read/CRC failure: {name}: {exc}")
            result["files"].append({"path": name, "size_bytes": size, "sha256": digest.hexdigest(), "verified": correct})
            if not correct:
                result["issues"].append(f"Checksum/size mismatch: {name}")
        session = source.json("session.json")
        result["schema_version"] = session.get("schemaVersion")
        if type(session.get("schemaVersion")) is not int or session.get("schemaVersion") != 1:
            result["issues"].append("Unsupported session schema")
        assignment = session.get("assignment", {})
        if str(assignment.get("participantID", "")).lower() != str(result["participant_id"]).lower():
            result["issues"].append("Session/manifest participant mismatch")
        if assignment.get("condition") not in {"assisted", "unassisted"}:
            result["issues"].append("Invalid assignment condition")
        result["assignment"] = {k: assignment.get(k) for k in ("condition", "source", "assignedAt")}
        responses = session.get("responses", [])
        ids, files = set(), set()
        for response in responses:
            issues = []
            row = {k: response.get(k) for k in ("id", "questionID", "role", "relativeFile", "duration")}
            if response.get("id") in ids or response.get("relativeFile") in files:
                issues.append("Duplicate response ID or media path")
            ids.add(response.get("id")); files.add(response.get("relativeFile"))
            if response.get("role") not in {"practice", "interview", "reading"}:
                issues.append("Invalid response role")
            row["annotations"] = _annotation_profile(response, issues)
            name = response.get("relativeFile", "")
            if not safe_relative(name) or name not in actual:
                issues.append("Missing/unsafe response media")
            elif decode:
                with source.media_path(name, output_dir / ".media-cache") as media:
                    row["media"] = probe_media(media, full_decode=True)
                    # Avoid recording an ephemeral extraction path as provenance.
                    row["media"]["path"] = name
                issues.extend(row["media"]["issues"])
                actual_duration = row["media"].get("container_duration_seconds")
                if actual_duration is not None and isinstance(response.get("duration"), (int, float)) and abs(actual_duration - response["duration"]) > 0.5:
                    issues.append("Recorded/media duration differs by more than 0.5 s")
                saved = response.get("mediaMetadata")
                if isinstance(saved, dict):
                    streams = row["media"].get("streams", [])
                    video = next((s for s in streams if s["type"] == "video"), {})
                    audio = next((s for s in streams if s["type"] == "audio"), {})
                    checks = []
                    for field, measured, tolerance in (
                        ("videoWidth", video.get("width"), 0), ("videoHeight", video.get("height"), 0),
                        ("audioSampleRate", audio.get("sample_rate"), 1), ("audioChannels", audio.get("channels"), 0),
                    ):
                        value = saved.get(field)
                        if isinstance(value, (int, float)) and not isinstance(value, bool) and measured is not None:
                            match = math.isfinite(value) and abs(value - measured) <= tolerance
                            checks.append({"field": field, "saved": value, "decoded": measured, "match": match})
                            if not match:
                                issues.append(f"Saved media metadata differs from decoded {field}")
                    row["media_metadata_checks"] = checks
            row["issues"] = issues
            result["responses"].append(row)
        interrupted = session.get("interruptedRecordings", [])
        result["interrupted_recordings"] = len(interrupted)
        result["active_recording"] = bool(session.get("activeRecording"))
        if interrupted or result["active_recording"]:
            result["warnings"].append("Interrupted/active recordings are excluded from completed responses")
        questions = {q.get("id") for q in session.get("bank", {}).get("questions", [])}
        observed = [r.get("questionID") for r in responses if r.get("role") == "interview"]
        result["missing_questions"] = sorted(questions - set(observed))
        result["unexpected_questions"] = sorted(set(observed) - questions)
        if len(observed) != len(set(observed)):
            result["issues"].append("Duplicate completed interview question")
        if result["missing_questions"] or result["unexpected_questions"]:
            result["warnings"].append("Completed interviews differ from saved question bank")
        main = [r for r in result["responses"] if r.get("role") == "interview"]
        seconds = sum(r["duration"] for r in main if isinstance(r.get("duration"), (int, float)) and math.isfinite(r["duration"]) and r["duration"] > 0)
        covered = sum(r["annotations"]["covered_seconds"] for r in main)
        result["main_interview"] = {"clips": len(main), "duration_seconds": seconds,
                                    "covered_seconds": covered, "coverage_fraction": covered / seconds if seconds else None}
        if "events.jsonl" not in actual:
            result["issues"].append("Missing event log")
        else:
            event_count, previous = 0, None
            with source.open("events.jsonl") as stream:
                for line in stream:
                    if not line.strip():
                        continue
                    try:
                        event = json.loads(line)
                        if not isinstance(event.get("type"), str):
                            raise ValueError("missing type")
                        uptime = event.get("host_uptime_seconds")
                        if isinstance(uptime, (int, float)) and previous is not None and uptime < previous:
                            result["warnings"].append("Event uptime reset/nonmonotonic (possible app/system restart)")
                        previous = uptime
                        event_count += 1
                    except Exception:
                        result["issues"].append("Malformed event log row")
            result["event_count"] = event_count
        result["unreferenced_media"] = sorted(n for n in actual - files if PurePosixPath(n).suffix.lower() in {".mov", ".mp4", ".wav", ".m4a"})
    result["integrity_pass"] = not result["issues"] and all(not r["issues"] for r in result["responses"])
    result["extraction_accuracy_verified"] = False
    result["limitations"] = ["Integrity/decoding is distinct from detector accuracy.", "Audiovisual synchronization and behavioral measurements require independent review."]
    return result
