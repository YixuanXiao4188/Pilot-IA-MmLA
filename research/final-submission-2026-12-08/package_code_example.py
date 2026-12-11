#!/usr/bin/env python3
"""Build a deterministic faculty code/data ZIP from the aliased repository copy.

Python standard library only. The input repository must already be sanitized;
this additional archive-local pass removes opaque UUID references retained in
the frozen numeric snapshot. It does not authorize sharing new source media.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import tempfile
import uuid
import zipfile


ROOTS = (
    "analysis", "Sources", "Tests", "Package.swift", "scripts", "protocol",
    "reproducibility/cohort-seven-person-2026-12-07",
)
ILLUSTRATED = "research/final-paper-illustrated-2026-12-10"
PAPER_DEPENDENCIES = (
    "research/pilot-report-2026-12-07/contributions/feature-appendix.json",
    "research/pilot-report-2026-12-07/contributions/numeric-manifest.json",
    "research/pilot-report-readiness-2026-12-07/ia-design/protocol-audit.md",
    "research/feature-relatedness-2026-12-07/reported-modes/participant_mode_profiles.csv",
    "research/feature-relatedness-2026-12-07/redundancy/selected_person_feature_matrix.csv",
)
PAPER_SUFFIXES = {".py", ".md", ".json", ".csv", ".svg", ".png"}
SKIP_PARTS = {
    ".git", ".build", ".swiftpm", ".pytest_cache", "__pycache__", ".mypy_cache",
    ".ruff_cache", "node_modules", "dist", "build", "distkits", ".DS_Store",
}
SKIP_SUFFIXES = {".pyc", ".pyo", ".o", ".a", ".so", ".dylib"}
MEDIA_SUFFIXES = {
    ".mov", ".mp4", ".m4v", ".avi", ".mkv", ".webm", ".wav", ".mp3",
    ".m4a", ".aac", ".flac", ".zip", ".dmg", ".pkg", ".app", ".pt",
    ".pth", ".onnx", ".task",
}
UUID_RE = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)
# Exclude literal regex syntax used by the sanitization/verification source.
PRIVATE_PATH_RE = re.compile(r"/(?:Users|home)/[^/\s\"'<>()[\]{}|;]+")
FIXTURE_FILES = ("analysis/tests/test_exports.py", "analysis/tests/test_runner.py")
FROZEN = "reproducibility/cohort-seven-person-2026-12-07"

README = """# Code and real example data

This archive accompanies the seven-participant exploratory mock-interview
pilot: three assigned assistance and four assigned no assistance. The modeled
outcome is assigned condition, not authenticated AI exposure or uptake. Paper
PDF and Word files are supplied separately.

## Route 1: inspect the retained analysis and run the small example

- `final-submission/example-data/` contains seven real aliased participant
  summaries, all eighteen original numeric input features, a dictionary,
  source provenance and saved descriptive output. These are derived measured
  values, not synthetic data, recordings or an independent test cohort.
- `reproducibility/cohort-seven-person-2026-12-07/` preserves frozen model code,
  numeric window features and targets, fitted parameters and saved held-out
  predictions. Start with its `README.md`. It is an aliased publication copy
  of already completed analyses, not a sealed canonical extraction run.
- From this extracted folder, run the dependency-free demonstration:

  ```sh
  python3 final-submission/example-data/demo.py
  ```

The demo requires Python 3.9+, checks participant rows and missingness, and
prints equal-participant group means. It does not fit a new model or perform
significance testing. Its output should match `demo-output.csv`.

## Route 2: inspect the collection and full extraction implementation

- `analysis/pilot_features/`: extraction, measurement qualification, independent
  mode models, sequence summaries, direct and sparse assignment models.
- `analysis/README.md`, `analysis/pyproject.toml` and `analysis/tests/`: setup,
  dependencies, CLI instructions and tests. Full analysis requires Python
  3.11+; the full extract dependency set includes pretrained tools/weights.
- `Sources/`, `Tests/` and `Package.swift`: the macOS collection application and
  its tests. `Sources/InterviewPilot/Resources/questions.json` is the task bank.
- `protocol/` and `scripts/`: collection protocol and operational/recovery
  scripts. Historical recovery scripts are source examples; archived original
  media paths are not available in this folder.

Full re-extraction requires authorized original recordings and installed
pretrained dependencies. Original participant/session exports, raw recordings,
transcript context, identity crosswalks and pretrained model weights are
excluded. Numeric tables cannot reproduce audio/text/context judgments that
require those excluded materials. Some existing source instructions document
historical development runs; use the frozen snapshot for the reported cohort.

## Illustrated final-paper source

When present, `research/final-paper-illustrated-2026-12-10/` includes the revised
manuscript JSON/Markdown, build scripts, three scientific figures in SVG/PNG,
their real aliased window/person data and provenance, and feature inventories.
The figures contain no faces, source recordings or transcript context. Small
aliased research dependencies used to rebuild the figures/inventories are
included at their original repository-relative locations.

Read that folder's `PAPER-BUILD.md` for the verified template hash and build
instructions. Composition from the included `manuscript.json` requires the
course's original **10-point SIGCHI Word template**, supplied separately; the
template and the separately delivered paper PDF/Word files are not in this ZIP.
Python packages for paper/figure building are `lxml`, `Pillow`, `matplotlib` and
`numpy`. From the extracted root, a composition command is:

```sh
python3 research/final-paper-illustrated-2026-12-10/compose_illustrated_paper.py \\
  --template /path/to/course-template.docx --output FINAL-PAPER.docx
```

The generated manuscript can be composed without Git history. Regenerating its
text with `prepare_manuscript.py` also requires a Git clone containing its
pinned base commit `fcf300040946a639c0f2bee36aad875a619119bb`; this ZIP excludes
`.git`. Use the provided manuscript for the portable composition route.

## Integrity and privacy transformation

`ZIP-CONTENTS.json` lists every other archive member with SHA-256 and byte
count, plus its source-relative location/hash when copied. No absolute source
paths are included. The manifest cannot contain its own hash.

All UUID-shaped references retained in the input publication copy are further
remapped consistently for this archive: recording/reference IDs and explicitly
synthetic test-fixture IDs receive deterministic UUID5 pseudonyms so
UUID-validation tests remain meaningful. Participant aliases
P01–P07 and numeric measurements are unchanged. This is not a map to identities.
The manifest reports which members were transformed. Compressed JSONL members
are deterministically recompressed only if their content changes. Legacy
source hashes inside old analysis files still describe their historical source
artifacts; archive byte hashes in `ZIP-CONTENTS.json` describe this copy.

`packaging/package_code_example.py` is the reproducible standard-library
builder. Supply an already aliased worktree and this example-data folder:

```sh
python3 packaging/package_code_example.py --worktree /path/to/aliased-repository \\
  --example-data final-submission/example-data --output CODE-AND-EXAMPLE.zip
```

Archive entries have fixed timestamps and permissions, are sorted, and exclude
builds, caches, raw media and pretrained weights. This package's integrity and
demo checks do not establish measurement accuracy or generalizable prediction.
"""


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def source_text(name: str, data: bytes) -> str:
    if name.endswith(".png"):
        if not data.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError(f"Invalid scientific-figure PNG: {name}")
        # Scan ASCII metadata without changing binary image bytes.
        return data.decode("latin-1")
    if name.endswith(".gz"):
        if not name.endswith(".jsonl.gz"):
            raise ValueError(f"Unrecognized compressed input: {name}")
        data = gzip.decompress(data)
    return data.decode("utf-8")


def included(relative: Path) -> bool:
    return not any(p in SKIP_PARTS for p in relative.parts) and relative.suffix not in SKIP_SUFFIXES


def collect(worktree: Path, example_data: Path, illustrated_paper: Path | None = None) -> dict[str, tuple[bytes, str]]:
    files: dict[str, tuple[bytes, str]] = {}
    for item in ROOTS:
        base = worktree / item
        if not base.exists():
            raise ValueError(f"Required publication source missing: {item}")
        for path in sorted(base.rglob("*") if base.is_dir() else [base]):
            rel = path.relative_to(worktree)
            if not included(rel):
                continue
            if path.is_symlink():
                raise ValueError(f"Symbolic links are not accepted: {rel}")
            if not path.is_file():
                continue
            if path.suffix.lower() in MEDIA_SUFFIXES:
                raise ValueError(f"Media/model/archive artifact inside source selection: {rel}")
            files[rel.as_posix()] = (path.read_bytes(), "aliased-worktree/" + rel.as_posix())
    if illustrated_paper is not None:
        if not illustrated_paper.is_dir():
            raise ValueError("Illustrated-paper source must be a directory")
        for path in sorted(illustrated_paper.rglob("*")):
            rel = path.relative_to(illustrated_paper)
            if not included(rel):
                continue
            if len(rel.parts) > 1 and rel.parts[0] not in {"figures", "figure-data"}:
                continue
            if path.is_symlink():
                raise ValueError(f"Symbolic links are not accepted: {rel}")
            if not path.is_file() or path.suffix.lower() not in PAPER_SUFFIXES:
                continue
            entry = ILLUSTRATED + "/" + rel.as_posix()
            files[entry] = (path.read_bytes(), "illustrated-paper/" + rel.as_posix())
        for name in PAPER_DEPENDENCIES:
            path = worktree / name
            if not path.is_file() or path.is_symlink():
                raise ValueError(f"Required aliased paper dependency missing: {name}")
            files[name] = (path.read_bytes(), "aliased-worktree/" + name)
    expected = {
        "real-data-example.csv", "DATA-DICTIONARY.md", "PROVENANCE.json",
        "demo.py", "demo-output.csv",
    }
    for name in sorted(expected):
        path = example_data / name
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"Required example file missing or symlinked: {name}")
        entry = "final-submission/example-data/" + name
        files[entry] = (path.read_bytes(), "example-data/" + name)
    script = Path(__file__)
    files["packaging/package_code_example.py"] = (script.read_bytes(), "archive-builder/package_code_example.py")
    return files


def transform(name: str, data: bytes, aliases: dict[str, str]) -> tuple[bytes, bool]:
    text = source_text(name, data)
    if name.endswith(".png"):
        if UUID_RE.search(text) or PRIVATE_PATH_RE.search(text):
            raise ValueError(f"Scientific-figure PNG contains private metadata: {name}")
        return data, False
    changed = UUID_RE.sub(lambda m: aliases[m.group().lower()], text)
    if PRIVATE_PATH_RE.search(changed):
        raise ValueError(f"Private machine path retained: {name}")
    if changed == text:
        return data, False
    encoded = changed.encode("utf-8")
    if name.endswith(".gz"):
        out = io.BytesIO()
        with gzip.GzipFile(filename="", mode="wb", fileobj=out, mtime=0, compresslevel=9) as stream:
            stream.write(encoded)
        encoded = out.getvalue()
    return encoded, True


def safe_name(name: str) -> None:
    p = PurePosixPath(name)
    if p.is_absolute() or ".." in p.parts or "\\" in name:
        raise ValueError(f"Unsafe ZIP entry: {name}")


def write_entry(archive: zipfile.ZipFile, name: str, data: bytes) -> None:
    safe_name(name)
    info = zipfile.ZipInfo(name, date_time=(2026, 12, 10, 0, 0, 0))
    info.create_system = 3
    info.external_attr = 0o100644 << 16
    info.compress_type = zipfile.ZIP_DEFLATED
    archive.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)


def build(worktree: Path, example_data: Path, output: Path, illustrated_paper: Path | None = None) -> dict:
    files = collect(worktree, example_data, illustrated_paper)
    originals: set[str] = set()
    for name, (data, _) in files.items():
        originals.update(s.lower() for s in UUID_RE.findall(source_text(name, data)))
    fixture_ids = set()
    for name in FIXTURE_FILES:
        fixture_ids.update(s.lower() for s in UUID_RE.findall(source_text(name, files[name][0])))
    aliases = {
        value: str(uuid.uuid5(uuid.NAMESPACE_URL, "interview-pilot-final-submission:" + value))
        for value in sorted(originals)
    }
    if set(aliases.values()) & originals or len(set(aliases.values())) != len(aliases):
        raise ValueError("UUID pseudonym collision")
    payload: dict[str, bytes] = {"README.md": README.encode("utf-8")}
    records = []
    for name, (data, source) in sorted(files.items()):
        aliased_name = UUID_RE.sub(lambda m: aliases[m.group().lower()], name)
        content, changed = transform(name, data, aliases)
        payload[aliased_name] = content
        records.append({
            "path": aliased_name, "bytes": len(content), "sha256": sha256(content),
            "source": source, "source_bytes": len(data), "source_sha256": sha256(data),
            "uuid_references_remapped": changed or aliased_name != name,
        })
    records.append({"path": "README.md", "bytes": len(payload["README.md"]), "sha256": sha256(payload["README.md"]), "source": "generated-by-archive-builder"})
    manifest = {
        "format": "interview-pilot-code-example-zip-v2", "prepared_date": "2026-12-10",
        "source_scope": "Aliased repository publication copy, real derived example data and optional illustrated-paper source; no raw recordings",
        "source_file_count": len(files), "manifested_file_count": len(records),
        "illustrated_paper_file_count": sum(name.startswith(ILLUSTRATED + "/") for name in files),
        "paper_dependency_file_count": sum(name in PAPER_DEPENDENCIES for name in files),
        "opaque_uuid_alias_count": len(originals - fixture_ids), "synthetic_fixture_uuid_count": len(fixture_ids),
        "uuid_mapping": "Deterministic UUID5 pseudonyms preserve UUID syntax; original-ID mapping intentionally excluded",
        "uuid_mapping_sha256": sha256(json.dumps(aliases, sort_keys=True, separators=(",", ":")).encode("utf-8")),
        "numeric_values": "No numeric measurement strings changed; only UUID-shaped references remapped",
        "excluded": ["raw media", "pretrained weights", "build outputs", "caches", "papers supplied separately", "course template supplied separately", "paper prerenders"],
        "manifest_self_hash": "Excluded to avoid self-reference; every other archive entry is listed",
        "entries": sorted(records, key=lambda r: r["path"]),
    }
    payload["ZIP-CONTENTS.json"] = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", allowZip64=True) as archive:
        for name, data in sorted(payload.items()):
            write_entry(archive, name, data)
    with zipfile.ZipFile(output) as archive:
        if archive.testzip() is not None:
            raise ValueError("ZIP CRC integrity check failed")
        listed = {r["path"]: r for r in manifest["entries"]}
        if set(archive.namelist()) != set(listed) | {"ZIP-CONTENTS.json"}:
            raise ValueError("Manifest membership mismatch")
        for name in archive.namelist():
            safe_name(name)
            data = archive.read(name)
            if name in listed:
                if sha256(data) != listed[name]["sha256"] or len(data) != listed[name]["bytes"]:
                    raise ValueError(f"Manifest byte/hash mismatch: {name}")
            text = source_text(name, data)
            retained = {s.lower() for s in UUID_RE.findall(text)} & originals
            if retained or PRIVATE_PATH_RE.search(text):
                raise ValueError(f"Private ID or machine path scan failed: {name}")
        with tempfile.TemporaryDirectory(prefix="pilot-code-example-check-") as tmp:
            archive.extractall(tmp)
            run = subprocess.run(
                [sys.executable, "final-submission/example-data/demo.py"], cwd=tmp,
                capture_output=True, text=True, check=True,
            )
            expected = Path(tmp, "final-submission/example-data/demo-output.csv").read_text()
            if run.stdout != expected:
                raise ValueError("Extracted demo does not match saved output")
    return {
        "archive_bytes": output.stat().st_size, "archive_sha256": sha256(output.read_bytes()),
        "source_file_count": len(files), "zip_entry_count": len(payload),
        "illustrated_paper_file_count": manifest["illustrated_paper_file_count"],
        "paper_dependency_file_count": manifest["paper_dependency_file_count"],
        "uuid_reference_alias_count": len(originals - fixture_ids),
        "synthetic_fixture_uuid_count": len(fixture_ids),
        "transformed_file_count": sum(bool(r.get("uuid_references_remapped")) for r in records),
        "checks": ["CRC testzip", "all entry hashes", "safe relative paths", "no original UUIDs", "no private machine paths", "extracted demo exact output"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worktree", required=True, type=Path, help="Already aliased publishing worktree, never canonical source media")
    parser.add_argument("--example-data", required=True, type=Path, help="Completed real-data example folder")
    parser.add_argument("--output", required=True, type=Path, help="Output ZIP")
    candidates = (Path.cwd(), *Path(__file__).resolve().parents)
    default_paper = next((root / ILLUSTRATED for root in candidates if (root / ILLUSTRATED).is_dir()), None)
    parser.add_argument("--illustrated-paper", type=Path, default=default_paper,
                        help="Illustrated-paper source directory; defaults to repository research source if present")
    args = parser.parse_args()
    print(json.dumps(build(args.worktree, args.example_data, args.output, args.illustrated_paper), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
