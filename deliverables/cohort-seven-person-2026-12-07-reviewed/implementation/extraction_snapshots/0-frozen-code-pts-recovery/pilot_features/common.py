"""Small, dependency-free artifact and provenance helpers."""
from __future__ import annotations

import gzip
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def clean_json(value):
    if isinstance(value, dict):
        return {str(k): clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(v) for v in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if hasattr(value, "item"):
        return clean_json(value.item())
    if hasattr(value, "tolist"):
        return clean_json(value.tolist())
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path: str | Path, data) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    partial.write_text(json.dumps(clean_json(data), indent=2, allow_nan=False) + "\n")
    partial.replace(path)


def write_jsonl(path: str | Path, rows) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(clean_json(row), separators=(",", ":"), allow_nan=False) + "\n")


def read_jsonl(path: str | Path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def versions(names):
    result = {}
    for name in names:
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    return result


def code_fingerprint():
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def seal_artifacts(directory):
    directory = Path(directory)
    records = {}
    for path in sorted(directory.rglob("*")):
        if path.is_symlink():
            raise ValueError("Derived artifacts must not be symbolic links")
        if not path.is_file() or path.name in {"extraction.json", "derived_manifest.json"} or path.name.endswith(".partial"):
            continue
        records[path.relative_to(directory).as_posix()] = {"sha256": sha256(path), "size": path.stat().st_size}
    result = {"format": "interview-derived-artifacts-v1", "files": records,
              "policy": "Checks immutable artifacts created by this attempt; later independently versioned reference additions are allowed."}
    write_json(directory / "derived_manifest.json", result)
    return result


def verify_artifacts(directory):
    directory = Path(directory)
    try:
        manifest = json.loads((directory / "derived_manifest.json").read_text())
        if not isinstance(manifest, dict) or manifest.get("format") != "interview-derived-artifacts-v1" or not isinstance(manifest.get("files"), dict) or not manifest["files"]:
            return False
        for name, record in manifest["files"].items():
            relative = Path(name)
            if relative.is_absolute() or any(part in {"..", "."} for part in relative.parts) or "\\" in name:
                return False
            path = directory / relative
            if (directory.resolve() not in path.resolve().parents or not isinstance(record, dict) or type(record.get("size")) is not int
                    or not isinstance(record.get("sha256"), str) or path.is_symlink() or not path.is_file()
                    or path.stat().st_size != record.get("size") or sha256(path) != record.get("sha256")):
                return False
        return True
    except (OSError, ValueError, TypeError, AttributeError):
        return False
