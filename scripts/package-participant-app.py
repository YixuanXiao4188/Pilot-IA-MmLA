#!/usr/bin/env python3
"""Package the already-tested production app; never include local study data."""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import plistlib
import shutil
import stat
import subprocess
import tempfile
import zipfile


PROJECT = Path(__file__).resolve().parent.parent
APP_FILES = {
    "Contents/Info.plist",
    "Contents/MacOS/InterviewPilot",
    "Contents/_CodeSignature/CodeResources",
    "Contents/Resources/InterviewPilot_InterviewPilot.bundle/Info.plist",
    "Contents/Resources/InterviewPilot_InterviewPilot.bundle/Resources/questions.json",
}


def run(*args: str) -> str:
    result = subprocess.run(args, check=True, capture_output=True, text=True)
    return result.stdout.strip()


def record(path: Path) -> dict:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return {
        "sha256": digest.hexdigest(),
        "size": path.stat().st_size,
        "mode": f"{stat.S_IMODE(path.stat().st_mode):04o}",
    }


def regular_files(root: Path) -> dict[str, dict]:
    result = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Unexpected symbolic link: {path.relative_to(root)}")
        if path.is_dir():
            continue
        if not path.is_file():
            raise ValueError(f"Unexpected special file: {path.relative_to(root)}")
        result[path.relative_to(root).as_posix()] = record(path)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=PROJECT / "dist/InterviewPilot-Mac-Participant-Kit.zip")
    args = parser.parse_args()
    app = PROJECT / "dist/InterviewPilot.app"
    binary = app / "Contents/MacOS/InterviewPilot"
    guide = PROJECT / "packaging/participant/START HERE.txt"
    source_bank = PROJECT / "Sources/InterviewPilot/Resources/questions.json"
    bundled_bank = app / "Contents/Resources/InterviewPilot_InterviewPilot.bundle/Resources/questions.json"
    if not app.is_dir() or app.is_symlink() or not guide.is_file():
        raise ValueError("Build the production app and provide the participant guide first.")
    info = plistlib.loads((app / "Contents/Info.plist").read_bytes())
    if info.get("CFBundleIdentifier") != "org.interviewpilot.prototype":
        raise ValueError("Refusing to package a testing or unexpected application.")
    if "InterviewPilotTestDataDirectory" in info or "LSEnvironment" in info:
        raise ValueError("The app contains a development data override.")
    newer = [p for p in (PROJECT / "Sources").rglob("*")
             if p.is_file() and p.suffix in {".swift", ".json"}
             and p.stat().st_mtime_ns > binary.stat().st_mtime_ns]
    if newer:
        raise ValueError(f"Rebuild before packaging: newer source/resource {newer[0]}")
    bank = json.loads(bundled_bank.read_text())
    if bank != json.loads(source_bank.read_text()):
        raise ValueError("The packaged question bank is stale.")
    expected_ids = [f"{category}-{index:02d}"
                    for category in ("case", "fermi", "logic", "behavioral")
                    for index in range(1, 4)]
    if bank.get("isPlaceholder") is not False or [q["id"] for q in bank["questions"]] != expected_ids:
        raise ValueError("Expected the confirmed twelve-question pilot bank and section order.")
    if sum(bool(q.get("followUp")) for q in bank["questions"]) != 3:
        raise ValueError("Expected the three behavioral follow-ups.")
    run("/usr/bin/codesign", "--verify", "--deep", "--strict", str(app))
    architectures = sorted(run("/usr/bin/lipo", "-archs", str(binary)).split())
    if architectures != ["arm64", "x86_64"]:
        raise ValueError("The participant app must contain both Mac architectures.")
    before = regular_files(app)
    if set(before) != APP_FILES:
        raise ValueError(f"Unexpected app contents: {set(before) ^ APP_FILES}")

    output = args.output.expanduser().absolute()
    if output.is_symlink():
        raise ValueError("Refusing a symbolic-link output destination.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".participant-kit-", dir=output.parent) as temporary:
        stage = Path(temporary)
        root = stage / "Interview Pilot"
        root.mkdir()
        packaged_app = root / "InterviewPilot.app"
        run("/usr/bin/ditto", "--norsrc", "--noextattr", str(app), str(packaged_app))
        shutil.copyfile(guide, root / "START HERE.txt")
        (root / "START HERE.txt").chmod(0o644)
        if regular_files(packaged_app) != before or regular_files(app) != before:
            raise ValueError("The source app changed or the staged copy differs.")
        run("/usr/bin/codesign", "--verify", "--deep", "--strict", str(packaged_app))
        manifest = {
            "format": "interview-pilot-participant-package-v1",
            "created_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "app_version": info["CFBundleShortVersionString"],
            "app_build": info["CFBundleVersion"],
            "question_bank_version": bank["version"],
            "minimum_macos": info["LSMinimumSystemVersion"],
            "architectures": architectures,
            "signing": "ad-hoc (not notarized)",
            "files": regular_files(root),
        }
        (root / "package-manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        (root / "package-manifest.json").chmod(0o644)
        archive = stage / "package.zip"
        run("/usr/bin/ditto", "-c", "-k", "--norsrc", "--noextattr", "--keepParent",
            str(root), str(archive))
        with zipfile.ZipFile(archive) as package:
            if package.testzip() is not None:
                raise ValueError("The ZIP failed its CRC check.")
            members = [n for n in package.namelist() if not n.endswith("/")]
            expected = {"Interview Pilot/" + p for p in manifest["files"]}
            expected.add("Interview Pilot/package-manifest.json")
            if len(members) != len(set(members)) or set(members) != expected:
                raise ValueError("The ZIP contains missing, duplicate or unexpected files.")
            for name, item in manifest["files"].items():
                content = package.read("Interview Pilot/" + name)
                if len(content) != item["size"] or hashlib.sha256(content).hexdigest() != item["sha256"]:
                    raise ValueError(f"ZIP payload mismatch: {name}")
        os.replace(archive, output)
    digest = record(output)
    checksum = output.with_suffix(output.suffix + ".sha256")
    checksum.write_text(f"{digest['sha256']}  {output.name}\n")
    print(json.dumps({"archive": str(output), "size_bytes": digest["size"],
                      "sha256": digest["sha256"], "checksum_file": str(checksum),
                      "app_version": info["CFBundleShortVersionString"],
                      "question_bank_version": bank["version"],
                      "architectures": architectures, "signing": manifest["signing"]}, indent=2))


if __name__ == "__main__":
    main()
