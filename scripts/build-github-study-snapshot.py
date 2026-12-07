#!/usr/bin/env python3
"""Build a source-preserving, privacy-filtered publication tree for GitHub.

This program never adds, commits or pushes Git objects. Run from the original
research workspace. Published copies intentionally differ from sealed sources:
participant IDs and local locators are remapped, and transcript/context fields
are removed. The generated publication manifest records both byte hashes.
"""
from __future__ import annotations

import argparse
import ast
import collections
import csv
import datetime as dt
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import stat
import struct
import tempfile
import zipfile


DEFAULT_ROOT = Path(__file__).resolve().parents[1]
PROTECTED = {
    ".local-data/models/cohort-seven-person-2026-12-07/run.json":
        "0157ad2706e87dcafc05d9153c38ca5df59ebda4a6613d36e9d44267836a7134",
    ".local-data/results/cohort-seven-person-features-2026-12-07/run.json":
        "b205af65ed234fd07235fbd22f1b2f6ffda33b926ec5a863aa12f6e64d9da739",
}
MEDIA_EXTENSIONS = {".mov", ".mp4", ".m4v", ".avi", ".mkv", ".webm", ".wav",
                    ".m4a", ".mp3", ".aac", ".caf", ".aiff"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".tif", ".tiff"}
TEXT_EXTENSIONS = {".md", ".txt", ".py", ".js", ".mjs", ".cjs", ".json",
                   ".jsonl", ".csv", ".tsv", ".yaml", ".yml", ".toml",
                   ".swift", ".sh", ".xml", ".html", ".css", ".bib", ".ris",
                   ".sha256", ".lock", ".svg", ".h", ".c"}
CODE_EXTENSIONS = {".py", ".js", ".mjs", ".cjs", ".sh", ".swift", ".c", ".h"}
APP_KITS = {"InterviewPilot-Mac-Participant-Kit.zip",
            "InterviewPilot-Mac-Participant-Kit-0.1.1.zip"}
TRANSCRIPT_FILES = {"events.jsonl.gz", "research_speech_asr_uncertainty.jsonl.gz"}
PRIVATE_FIELDS = {
    "nativeeventtext", "matchedlexicalphrase", "nativecontextbefore",
    "nativecontextafter", "contextbefore", "contextafter", "rawwordindicesjson",
    "rawasrmatchedwordsjson", "rawasrcontextjson", "rawasrcontext", "rawwords",
    "rawcontextwords", "transcript", "transcription", "transcriptions",
    "transcriptsegments", "recognizedwords", "verbatim", "transcripttext",
    "sourcearchive", "sourcezip", "sourcezipfile", "archivepath", "zippath",
    "sourcemember", "sourcemembers", "exportrelativefile", "sourcelocator",
    "participantcode", "studycode", "participantname", "personname",
    "humanverdict", "humannotes",
}
KNOWN_FIGURES = {
    "research/feature-relatedness-2026-12-07/reported_mode_profiles",
    "research/feature-relatedness-2026-12-07/feature_rank_separation",
    "research/pilot-report-readiness-2026-12-07/data-diagnostics/gaze_interview_reading",
    "research/pilot-report-readiness-2026-12-07/data-diagnostics/conditional_by_task",
}
FEATURE_TOP_FILES = {
    "analysis_features.csv", "input_exclusions.json", "interview_features.csv",
    "coverage_all_source.csv", "feature_dictionary.json", "all_source_windows.jsonl.gz",
    "analysis_windows.jsonl.gz", "all_source_features.csv", "coverage_analysis.csv",
    "run.json", "coverage_interview.csv", "progress.json",
}
FROZEN_CODE = ".local-data/extraction-audit/new-cohort-2026-12-07/model-code-freeze-v4/pilot_features"
REPRO = "reproducibility/cohort-seven-person-2026-12-07"
SECRET = re.compile(
    rb"(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,}|"
    rb"AKIA[0-9A-Z]{16}|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----|"
    rb"(?<![A-Za-z])sk-(?:proj-)?[A-Za-z0-9_-]{35,})")


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def normalized_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.lower())


class SnapshotBuilder:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.events = collections.Counter()
        self.excluded = collections.defaultdict(lambda: {"files": 0, "bytes": 0})
        self.entries = []
        self.transform_cache = {}
        self.problems = []
        self.seen_sources = set()
        self.protected_before = self.check_protected()
        status = json.loads((root / "research/pilot-report-2026-12-07/contributions/study-information-status.json").read_text())
        self.id_map = {r["participant_id"].lower(): r["alias"] for r in status["participants"]}
        if len(self.id_map) != 7 or set(self.id_map.values()) != {f"P{i:02d}" for i in range(1, 8)}:
            raise ValueError("The seven-person alias reference is incomplete")
        # Recover abbreviated original directory codes without publishing a crosswalk.
        self.short_map = {k[:8]: v for k, v in self.id_map.items()}
        run = json.loads((root / ".local-data/results/cohort-seven-person-features-2026-12-07/run.json").read_text())
        for r in run["recordings"]:
            match = re.search(r"/new-cohort-2026-12-07/([^/]+)/clips/", r.get("parent_receipt", ""))
            alias = self.id_map.get(r.get("participant_id", "").lower())
            if match and alias:
                self.short_map[match.group(1).lower()] = alias
        self.original_id_patterns = [re.compile(re.escape(k), re.I) for k in self.id_map]
        self.short_patterns = [(re.compile(r"(?<![A-Za-z0-9])" + re.escape(k) + r"(?![A-Za-z0-9])", re.I), v)
                               for k, v in self.short_map.items()]
        self.text_trigger = re.compile(r"/Users/|InterviewPilot-|" + "|".join(re.escape(k) for k in self.short_map), re.I)

    def check_protected(self):
        got = {}
        for path, expected in PROTECTED.items():
            source = self.root / path
            if not source.exists():
                raise FileNotFoundError(f"Sealed original required: {path}. Run this builder from the original local study workspace.")
            value = sha(source.read_bytes())
            if value != expected:
                raise ValueError(f"Protected source manifest changed unexpectedly: {path}")
            got[path] = value
        return got

    def clean_text(self, value: str) -> str:
        if not self.text_trigger.search(value):
            return value
        original = value
        for pattern, alias in zip(self.original_id_patterns, self.id_map.values()):
            value, n = pattern.subn(alias, value)
            self.events["original_participant_id_replacements"] += n
        for pattern, alias in self.short_patterns:
            value, n = pattern.subn(alias, value)
            self.events["abbreviated_participant_code_replacements"] += n
        value, n = re.subn(re.escape(str(self.root)), "$PROJECT_ROOT", value)
        self.events["project_root_replacements"] += n
        # Only actual local-user strings match this pattern, not generic regex source.
        value, n = re.subn(r"/Users/[A-Za-z0-9_.-]+", "$LOCAL_HOME", value)
        self.events["local_home_replacements"] += n
        value, n = re.subn(r"InterviewPilot-[A-Za-z0-9-]{30,}\.zip", "[PRIVATE_STUDY_ARCHIVE].zip", value, flags=re.I)
        self.events["private_archive_locator_replacements"] += n
        if original != value:
            self.events["changed_text_values"] += 1
        return value

    def clean_code(self, value: str) -> str:
        """Keep executable/path semantics; only remap cohort-provenance literals.

        The published numeric dataset uses the same P01–P07 identifiers, so
        development-person constants and their matching tests remain aligned.
        Raw collection queue defaults become explicit required caller input.
        Absolute installed-helper paths remain byte-identical.
        """
        for pattern, alias in zip(self.original_id_patterns, self.id_map.values()):
            value, n = pattern.subn(alias, value)
            self.events["code_provenance_id_replacements"] += n
        for pattern, alias in self.short_patterns:
            value, n = pattern.subn(alias, value)
            self.events["code_provenance_prefix_replacements"] += n
        # This exact argument declaration occurs in the original private queue
        # orchestrator and mirrored implementation snapshots. No source is lost.
        value, n = re.subn(
            r"p\.add_argument\('--queue',nargs='\+',default=\[[^\n]+?\],metavar='UUID_PREFIX'\)",
            "p.add_argument('--queue',nargs='+',required=True,metavar='LOCAL_INPUT_PREFIX',help='Explicit researcher-authorized local export prefixes; no participant registry is bundled')",
            value)
        self.events["code_explicit_input_queue_parameterizations"] += n
        value, n = re.subn(
            r"p\.add_argument\('--downloads',type=Path,default=Path\('/Users/[^']+/Downloads'\)\)",
            "p.add_argument('--downloads',type=Path,default=Path.home()/'Downloads')", value)
        self.events["code_downloads_home_parameterizations"] += n
        return value

    def clean_object(self, obj):
        if isinstance(obj, dict):
            result = {}
            for k, value in obj.items():
                if normalized_key(str(k)) in PRIVATE_FIELDS:
                    self.events["removed_private_structured_fields"] += 1
                    continue
                result[self.clean_text(k) if isinstance(k, str) else k] = self.clean_object(value)
            # Timed word objects can appear in nested context not named by its parent.
            if isinstance(result.get("word"), str) and any(k in result for k in ("start", "end", "probability", "raw_word_index")):
                for k in ("word", "token", "text"):
                    if k in result:
                        result.pop(k)
                        self.events["removed_timed_word_fields"] += 1
            return result
        if isinstance(obj, list):
            return [self.clean_object(x) for x in obj]
        return self.clean_text(obj) if isinstance(obj, str) else obj

    def clean_csv(self, raw: bytes, delimiter=",") -> bytes:
        text = raw.decode("utf-8-sig")
        reader = csv.DictReader(io.StringIO(text), delimiter=delimiter)
        if reader.fieldnames is None:
            return self.clean_text(text).encode()
        columns = [x for x in reader.fieldnames if normalized_key(x) not in PRIVATE_FIELDS]
        self.events["removed_private_csv_columns"] += len(reader.fieldnames) - len(columns)
        buf = io.StringIO(newline="")
        writer = csv.DictWriter(buf, fieldnames=[self.clean_text(k) for k in columns], delimiter=delimiter, lineterminator="\n")
        writer.writeheader()
        for row in reader:
            # csv.DictReader's None key signals a broken row; never silently discard it.
            if None in row:
                raise ValueError("CSV row has more fields than its header")
            writer.writerow({self.clean_text(k): self.clean_text(row[k] or "") for k in columns})
        return buf.getvalue().encode()

    def clean_zip_document(self, raw: bytes) -> bytes:
        buf = io.BytesIO()
        with zipfile.ZipFile(io.BytesIO(raw)) as inp, zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as out:
            for item in inp.infolist():
                data = inp.read(item.filename)
                if item.filename.endswith((".xml", ".rels")):
                    data = self.clean_text(data.decode("utf-8")).encode()
                elif item.filename.endswith((".xlsx", ".docx", ".pptx")):
                    data = self.clean_zip_document(data)
                out.writestr(item, data)
        self.events["office_documents_checked"] += 1
        return buf.getvalue()

    def clean_numpy_archive(self, raw: bytes) -> bytes:
        """Remap fixed-width text arrays without loading or changing numeric arrays."""
        output = io.BytesIO()
        with zipfile.ZipFile(io.BytesIO(raw)) as inp, zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as out:
            for item in inp.infolist():
                data = inp.read(item.filename)
                if data.startswith(b"\x93NUMPY"):
                    version = data[6:8]
                    count_bytes = 2 if version[0] == 1 else 4
                    length = int.from_bytes(data[8:8 + count_bytes], "little")
                    start = 8 + count_bytes + length
                    header = ast.literal_eval(data[8 + count_bytes:start].decode("utf-8").strip())
                    descriptor = header.get("descr")
                    match = re.fullmatch(r"([<>=|])([US])(\d+)", descriptor) if isinstance(descriptor, str) else None
                    if match:
                        endian, kind, width = match.groups();width = int(width)
                        encoding = ("utf-32-be" if endian == ">" else "utf-32-le") if kind == "U" else "utf-8"
                        stride = width * (4 if kind == "U" else 1)
                        payload = data[start:]
                        if not stride or len(payload) % stride:
                            raise ValueError("Invalid fixed-width NumPy text array")
                        chunks = []
                        for offset in range(0, len(payload), stride):
                            original = payload[offset:offset + stride]
                            value = original.decode(encoding).rstrip("\x00")
                            new = self.clean_text(value).encode(encoding)
                            if len(new) > stride:
                                raise ValueError("Remapped NumPy text exceeds its existing dtype width")
                            chunks.append(new + b"\x00" * (stride - len(new)))
                        data = data[:start] + b"".join(chunks)
                        self.events["numpy_text_arrays_checked"] += 1
                out.writestr(item, data)
        return output.getvalue()

    def transform(self, source: Path, raw: bytes) -> tuple[bytes, str]:
        name = source.name.lower()
        suffix = source.suffix.lower()
        if suffix in CODE_EXTENSIONS:
            return self.clean_code(raw.decode("utf-8-sig")).encode(), "code-provenance-aliases-or-explicit-input-defaults-only"
        if suffix in {".docx", ".pptx", ".xlsx"}:
            return self.clean_zip_document(raw), "office-xml-locator-remapping"
        if suffix == ".npz":
            return self.clean_numpy_archive(raw), "numpy-text-aliases-numeric-payloads-unchanged"
        if name.endswith(".jsonl.gz"):
            lines = []
            with gzip.GzipFile(fileobj=io.BytesIO(raw)) as stream:
                for line in io.TextIOWrapper(stream, encoding="utf-8-sig"):
                    if line.strip():
                        lines.append(json.dumps(self.clean_object(json.loads(line)), ensure_ascii=False, separators=(",", ":")))
            return gzip.compress(("\n".join(lines) + "\n").encode(), mtime=0), "jsonl-private-field-remapping"
        if suffix == ".json":
            return (json.dumps(self.clean_object(json.loads(raw.decode("utf-8-sig"))), ensure_ascii=False, indent=2) + "\n").encode(), "json-private-field-remapping"
        if suffix == ".jsonl":
            lines = [json.dumps(self.clean_object(json.loads(x)), ensure_ascii=False, separators=(",", ":"))
                     for x in raw.decode("utf-8-sig").splitlines() if x.strip()]
            return ("\n".join(lines) + "\n").encode(), "jsonl-private-field-remapping"
        if suffix in {".csv", ".tsv"}:
            return self.clean_csv(raw, "\t" if suffix == ".tsv" else ","), "csv-private-column-remapping"
        if suffix in TEXT_EXTENSIONS or name in {".gitignore", ".gitattributes", "license", "makefile"}:
            return self.clean_text(raw.decode("utf-8-sig")).encode(), "text-locator-remapping"
        return raw, "unchanged-reviewed-binary"

    def permitted_figure(self, relative: str) -> bool:
        stem = str(Path(relative).with_suffix(""))
        if stem in KNOWN_FIGURES:
            return True
        if relative.startswith("research/pilot-report-2026-12-07/figures/"):
            return True
        # New deck figures/exports are independently reviewed by the parent author.
        if ("presentation" in relative or "pilot-slides" in relative) and relative.startswith(("research/", "deliverables/")):
            return not any(x in relative.lower() for x in ("contact_sheet", "contact-sheet", "thumbnail", "face-crop"))
        return False

    def exclusion(self, relative: str) -> str | None:
        p = Path(relative);parts = p.parts;lower = relative.lower();name = p.name.lower();ext = p.suffix.lower()
        if parts[0] == ".git": return "git-infrastructure"
        if parts[0] == ".local-data": return "private-inputs-runtime-model-caches-and-audits"
        if any(x in parts for x in ("__pycache__", ".pytest_cache", "node_modules", ".build", ".codex-finalizer")) or ext == ".pyc" or name == ".ds_store":
            return "disposable-build-runtime-cache"
        if ext in MEDIA_EXTENSIONS: return "raw-participant-or-test-media"
        if ext == ".zip" and not (parts[0] == "dist" and p.name in APP_KITS): return "study-or-research-package-archives"
        if parts[0] == "dist" and p.name not in APP_KITS and not p.name.endswith(".zip.sha256"):
            return "unreviewed-distribution-file"
        if parts[0] == "research" and "sources" in parts:
            if "metadata" not in parts or ext not in {".json", ".bib", ".ris", ".csv"}:
                return "downloaded-third-party-fulltext-or-source-extract"
        if "fonts" in parts: return "third-party-fonts-and-font-cache"
        if any(x.startswith("rendered") for x in parts): return "disposable-intermediate-render"
        if any(x.startswith(".build") or x.startswith(".tmp") for x in parts): return "disposable-build-runtime-cache"
        if name in TRANSCRIPT_FILES or name.endswith("_tracks.jsonl.gz") or name.endswith("_events.jsonl.gz") or "asr_uncertainty" in name:
            return "raw-transcript-or-event-context-stream"
        if ext in IMAGE_EXTENSIONS or ext == ".pdf":
            if not self.permitted_figure(relative): return "unreviewed-image-contactsheet-or-intermediate-pdf"
        if ext in {".ttf", ".otf", ".woff", ".woff2", ".dylib", ".so", ".pth", ".onnx", ".task", ".pkl", ".joblib"}:
            return "third-party-runtime-weights-or-opaque-serialization"
        if name in {"github-snapshot-receipt.json", "github-snapshot-local-manifest.json"}:
            return "local-publication-build-receipt"
        return None

    def write_source(self, source: Path, relative: str, staging: Path, *, portable=False):
        raw = source.read_bytes()
        published_relative = self.clean_text(relative)
        canonical_hash = sha(raw)
        cache_key = (canonical_hash, ".jsonl.gz" if source.name.endswith(".jsonl.gz") else source.suffix)
        if cache_key in self.transform_cache:
            data, kind = self.transform_cache[cache_key]
            self.events["identical_source_transform_cache_hits"] += 1
        else:
            data, kind = self.transform(source, raw)
            self.transform_cache[cache_key] = (data, kind)
        destination = staging / published_relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
        destination.chmod(stat.S_IMODE(source.stat().st_mode))
        self.entries.append({"published_path": published_relative, "canonical_source_sha256": canonical_hash,
                             "published_sha256": sha(data), "canonical_source_bytes": len(raw),
                             "published_bytes": len(data), "transformation": kind,
                             "bytes_changed": raw != data, "portable_reproducibility_copy": portable})
        self.seen_sources.add(source.resolve())

    def copy_tree(self, staging: Path):
        for dp, dirs, names in os.walk(self.root, followlinks=False):
            here = Path(dp);rel = here.relative_to(self.root)
            # Local inputs are counted below, not traversed for publication copying.
            dirs[:] = [x for x in dirs if x not in {".git", ".local-data"}]
            for name in names:
                source = here / name
                if source.is_symlink():
                    self.excluded["symbolic-links"]["files"] += 1
                    continue
                if not source.is_file(): continue
                path = source.relative_to(self.root).as_posix()
                reason = self.exclusion(path)
                if reason:
                    self.excluded[reason]["files"] += 1;self.excluded[reason]["bytes"] += source.stat().st_size
                    continue
                try:
                    self.write_source(source, path, staging)
                except (UnicodeDecodeError, json.JSONDecodeError, csv.Error, ValueError) as err:
                    self.problems.append({"path": self.clean_text(path), "error_type": type(err).__name__, "message": str(err)[:160]})
        # Account for local retained material exactly, without retaining a public identity crosswalk.
        for dp, dirs, names in os.walk(self.root / ".local-data", followlinks=False):
            dirs[:] = [x for x in dirs if not x.startswith(("github-publication-tree", ".github-publication-staging-"))]
            for name in names:
                source = Path(dp) / name
                if source.is_symlink() or not source.is_file(): continue
                self.excluded["private-inputs-runtime-model-caches-and-audits"]["files"] += 1
                self.excluded["private-inputs-runtime-model-caches-and-audits"]["bytes"] += source.stat().st_size

    def add_reproducibility(self, staging: Path):
        model = self.root / ".local-data/models/cohort-seven-person-2026-12-07"
        for source in sorted(model.rglob("*")):
            if source.is_file() and source.suffix.lower() in {".json", ".csv", ".gz", ".md"}:
                self.write_source(source, f"{REPRO}/models/{source.relative_to(model).as_posix()}", staging, portable=True)
        feature = self.root / ".local-data/results/cohort-seven-person-features-2026-12-07"
        for source in sorted(feature.rglob("*")):
            if not source.is_file(): continue
            rel = source.relative_to(feature)
            if (len(rel.parts) == 1 and source.name in FEATURE_TOP_FILES) or (rel.parts[0] == "ml" and source.suffix in {".json", ".csv", ".gz"}):
                self.write_source(source, f"{REPRO}/features/{rel.as_posix()}", staging, portable=True)
        frozen = self.root / FROZEN_CODE
        if frozen.exists():
            for source in sorted(frozen.rglob("*.py")):
                self.write_source(source, f"{REPRO}/frozen_model_code/pilot_features/{source.relative_to(frozen).as_posix()}", staging, portable=True)
        summary = """# Portable seven-person analysis snapshot

These files preserve the fitted logistic-model parameters, feature policies,
numeric feature/window tables, report targets, out-of-participant predictions,
and the frozen model implementation used by the completed pilot analyses.

Participant identifiers use P01–P07. Original identities, source archive/member
locators, transcript/event wording, and private local paths are omitted or
remapped. Numeric measurements, target fractions, probabilities, coefficients,
and event/window times are retained. No raw recordings or pretrained model
weights are included. This is a transformed publication copy, not the canonical
sealed extraction/model run. Legacy source hashes refer to canonical originals;
PUBLICATION-MANIFEST.json records the actual published byte hashes separately.

The generic extraction/training CLI is documented in analysis/README.md. Full
re-extraction requires authorized local recordings and installed pretrained
dependencies. Analyses using source audio/text/context cannot be rerun from
this numeric publication snapshot alone. Existing audit receipts describe
checks on the canonical originals, not new checks on re-extracted public data.
"""
        path = staging / REPRO / "README.md";path.parent.mkdir(parents=True, exist_ok=True);path.write_text(summary)
        self.entries.append({"published_path": f"{REPRO}/README.md", "canonical_source_sha256": None,
                             "published_sha256": sha(summary.encode()), "published_bytes": len(summary.encode()),
                             "transformation": "publication-scope-explanation", "bytes_changed": True,
                             "portable_reproducibility_copy": True})

    def scan_published(self, staging: Path):
        problems = []
        seen_bytes = set()
        patterns = self.original_id_patterns
        def check(data: bytes, path: str, *, code=False):
            for participant_id in self.id_map:
                for encoding in ("utf-8", "utf-16-le", "utf-16-be", "utf-32-le", "utf-32-be"):
                    if participant_id.upper().encode(encoding) in data or participant_id.lower().encode(encoding) in data:
                        problems.append({"path": path, "kind": "original-participant-id-binary"})
                        break
            try: text = data.decode("utf-8")
            except UnicodeDecodeError: return
            if any(p.search(text) for p in patterns): problems.append({"path": path, "kind": "original-participant-id"})
            if not code and re.search(r"/Users/[A-Za-z0-9_.-]+", text): problems.append({"path": path, "kind": "unredacted-local-home"})
            if SECRET.search(data): problems.append({"path": path, "kind": "credential-pattern"})
        for path in staging.rglob("*"):
            if not path.is_file(): continue
            rel = path.relative_to(staging).as_posix();raw = path.read_bytes()
            digest = sha(raw)
            if digest in seen_bytes: continue
            seen_bytes.add(digest)
            if path.name.endswith(".jsonl.gz"):
                check(gzip.decompress(raw), rel)
            elif path.suffix in {".docx", ".pptx", ".xlsx", ".npz"}:
                with zipfile.ZipFile(io.BytesIO(raw)) as z:
                    for name in z.namelist():
                        if name.endswith((".xml", ".rels", ".npy")): check(z.read(name), rel + "!" + name)
            elif path.suffix in TEXT_EXTENSIONS or path.name.startswith(".git"):
                check(raw, rel, code=path.suffix in CODE_EXTENSIONS)
        return problems

    def build(self, destination: Path, receipt: Path):
        destination = destination.resolve()
        local = self.root / ".local-data"
        if destination.parent != local or destination.name != "github-publication-tree":
            raise ValueError("Output must be this workspace's .local-data/github-publication-tree")
        if destination.exists() and not (destination / ".publication-snapshot.json").exists():
            raise ValueError("Refusing to replace an output directory without its generated-snapshot marker")
        local.mkdir(exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=".github-publication-staging-", dir=local))
        try:
            self.copy_tree(staging)
            self.add_reproducibility(staging)
            scan = self.scan_published(staging)
            if self.problems or scan:
                result = {"status": "blocked", "transform_errors": self.problems, "scan_findings": scan,
                          "staging": str(staging), "canonical_manifests_unchanged": self.check_protected() == self.protected_before}
                receipt.parent.mkdir(parents=True, exist_ok=True);receipt.write_text(json.dumps(result, indent=2))
                raise ValueError(f"Publication checks require review; see {receipt}")
            protected_after = self.check_protected()
            if protected_after != self.protected_before: raise ValueError("Canonical manifests changed during publication build")
            # The private-input exclusion bucket counts retained originals. Portable
            # copies are a separately recorded transformed subset, not a data loss.
            timestamp = dt.datetime.now(dt.timezone.utc).isoformat()
            manifest = {"schema": "pilot-ia-mmla-publication-v1", "created_utc": timestamp,
                        "scope": "Remapped publication copies. Legacy manifests/source-hash fields refer to sealed canonical original bytes, not these published copies.",
                        "participant_aliases": [f"P{i:02d}" for i in range(1, 8)],
                        "canonical_protected_manifest_sha256": PROTECTED,
                        "files": sorted(self.entries, key=lambda r: r["published_path"]),
                        "excluded_categories": dict(sorted(self.excluded.items())),
                        "transformation_counts": dict(sorted(self.events.items())),
                        "originals_unchanged": True, "raw_media_and_transcript_context_included": False}
            (staging / "PUBLICATION-MANIFEST.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
            marker = {"generated_by": "scripts/build-github-study-snapshot.py", "created_utc": timestamp,
                      "raw_sources_preserved_locally": True}
            (staging / ".publication-snapshot.json").write_text(json.dumps(marker, indent=2))
            if destination.exists(): shutil.rmtree(destination)
            staging.rename(destination)
            paths = [p for p in destination.rglob("*") if p.is_file()]
            result = {"status": "passed", "created_utc": timestamp, "destination": str(destination),
                      "published_files": len(paths), "published_bytes": sum(p.stat().st_size for p in paths),
                      "transformed_source_files": sum(r["bytes_changed"] for r in self.entries),
                      "portable_reproducibility_copies": sum(r["portable_reproducibility_copy"] for r in self.entries),
                      "excluded_categories": dict(sorted(self.excluded.items())),
                      "transformation_counts": dict(sorted(self.events.items())),
                      "scan_findings": [], "canonical_manifests_unchanged": True,
                      "publication_manifest_sha256": sha((destination / "PUBLICATION-MANIFEST.json").read_bytes()),
                      "no_git_mutation_performed": True}
            receipt.parent.mkdir(parents=True, exist_ok=True);receipt.write_text(json.dumps(result, indent=2))
            return result
        except Exception:
            # Retain blocked staging for review, never mutate the canonical source.
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    out = args.out or root / ".local-data/github-publication-tree"
    receipt = args.receipt or root / "research/presentation-release-2026-12-07/github-snapshot-receipt.json"
    result = SnapshotBuilder(root).build(out, receipt)
    print(json.dumps({k: result[k] for k in ("status", "published_files", "published_bytes", "portable_reproducibility_copies", "canonical_manifests_unchanged")}, indent=2))


if __name__ == "__main__":
    main()
