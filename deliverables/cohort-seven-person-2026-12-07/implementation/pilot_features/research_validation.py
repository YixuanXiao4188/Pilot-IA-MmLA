"""Read the actual source archives again and retain fresh local QA frames."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .common import read_jsonl, write_json
from .exports import ExportSource
from .quality import contact_sheet


def verify_recorded_sources(dataset_file, output_dir):
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = sorted({row["receipt"] for row in read_jsonl(dataset_file)})
    results = []
    for path in paths:
        receipt_path = Path(path)
        receipt = json.loads(receipt_path.read_text())
        ref = receipt["export_reference"]
        name, digest = ref["relative_file"], receipt["source"]["sha256"]
        with ExportSource(ref["archive"]) as source:
            hasher = hashlib.sha256()
            with source.open(name) as stream:
                while block := stream.read(1024 * 1024):
                    hasher.update(block)
            if hasher.hexdigest() != digest:
                raise ValueError(f"Original recording hash mismatch: {name}")
            duration = json.loads((receipt_path.parent / "media.json").read_text())["container_duration_seconds"]
            with source.media_path(name, output_dir / ".temporary-media") as media:
                qa = contact_sheet(media, output_dir / digest[:16], duration, count=3)
        results.append({"source_sha256": digest, "archive": ref["archive"], "relative_file": name,
                        "role": ref["role"], "source_bytes_rehashed": True, "source_hash_match": True,
                        "fresh_source_frame_qa": qa})
        print(f"Verified original recording {len(results)}/{len(paths)}: {ref['role']} {ref['response_id']}", flush=True)
        write_json(output_dir / "source_verification.progress.json", results)
    result = {"status": "passed", "recordings": results, "recording_count": len(results),
              "scope": "Fresh reads and SHA256 checks of every original recording, plus newly decoded representative frames. This verifies source binding and decodability, not event detection accuracy."}
    write_json(output_dir / "source_verification.json", result)
    return result
