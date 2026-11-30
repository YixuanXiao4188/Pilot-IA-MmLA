#!/usr/bin/env python3
"""Inspect a participant ZIP without launching the app or reading study data.

Uses only Python's standard library and read-only macOS codesign/lipo/otool
inspection. The optional receipt is written outside the archive.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import plistlib
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import zipfile


ROOT_NAME = "Interview Pilot"
APP = "InterviewPilot.app"
EXECUTABLE = APP + "/Contents/MacOS/InterviewPilot"
APP_INFO = APP + "/Contents/Info.plist"
RESOURCE_ROOT = APP + "/Contents/Resources/InterviewPilot_InterviewPilot.bundle"
RESOURCE_INFO = RESOURCE_ROOT + "/Info.plist"
BANK = RESOURCE_ROOT + "/Resources/questions.json"
MANIFEST = "package-manifest.json"
ALLOWED_FILES = {
    APP_INFO,
    EXECUTABLE,
    RESOURCE_INFO,
    BANK,
    APP + "/Contents/_CodeSignature/CodeResources",
    "START HERE.txt",
    MANIFEST,
}
EXPECTED_IDS = [f"{category}-{index:02d}" for category in ("case", "fermi", "logic", "behavioral") for index in range(1, 4)]
PROJECT = Path(__file__).resolve().parents[1]


class VerificationError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise VerificationError(message)


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_components(name):
    require(name and not name.startswith("/"), f"Unsafe archive path: {name!r}")
    require("\\" not in name and not any(ord(char) < 32 or ord(char) == 127 for char in name), f"Unsafe archive path: {name!r}")
    components = name.rstrip("/").split("/")
    require(all(part and part not in (".", "..") for part in components), f"Unsafe archive path: {name!r}")
    require(components[0] == ROOT_NAME, f"Unexpected archive root: {name!r}")
    return components


def check_no_reference_answers(text, location):
    for expression in (r"\b539\b", r"\b450\s*(?:m|million)\b", r"\b450000000\b", r"\b770\b"):
        require(re.search(expression, text, re.IGNORECASE) is None, f"Researcher reference answer found in {location}")


def check_bank(bank, expected):
    require(bank == expected, "Packaged question bank differs from the expected bank, including order or instructions")
    require(bank.get("version") == "pilot-interview-1" and bank.get("isPlaceholder") is False, "Question bank version/placeholder status is wrong")
    questions = bank.get("questions")
    require(isinstance(questions, list) and len(questions) == 12, "Expected exactly 12 interview questions")
    ids = [question.get("id") for question in questions]
    require(len(set(ids)) == 12 and set(ids) == set(EXPECTED_IDS), "Unexpected or duplicated question IDs")
    require(ids == [question["id"] for question in expected["questions"]], "Question order differs from the expected protocol")
    followups = {question["id"]: question["followUp"] for question in questions if question.get("followUp")}
    require(set(followups) == {"behavioral-01", "behavioral-02", "behavioral-03"}, "Expected only the three behavioral follow-ups")
    for question in questions:
        require(isinstance(question.get("prompt"), str) and question["prompt"].strip(), "A question prompt is missing")
        require(all(question.get(key) for key in ("sectionID", "sectionTitle", "sectionInstructions")), "Question category instructions are incomplete")
        require(not any(key.lower() in {"answer", "answers", "answerkey", "correctanswer", "referenceanswer", "scoringkey"} for key in question), "Participant question includes an answer-key field")
        require(not question.get("mediaFile"), "This package unexpectedly references a video asset; review its payload before distribution")
    text = json.dumps(bank, ensure_ascii=False)
    check_no_reference_answers(text, "participant question bank")
    for unfinished in ("DEVELOPMENT PLACEHOLDER", "DEVELOPMENT REFERENCE", "[name]", "[X]", "[wait for yes]", "Any estions"):
        require(unfinished not in text, f"Unfinished participant script: {unfinished}")

    # Independently compare prompts with the researcher's script when this
    # verifier is used in its source workspace. No answer-key text is exported.
    source = PROJECT / "protocol/researcher-supplied-interview.md"
    wording_source = "expected-bank"
    if source.is_file():
        supplied = source.read_text(encoding="utf-8")
        prompts = re.findall(r"^\d+\. “(.+)”$", supplied, re.MULTILINE)
        supplied_followups = re.findall(r"^\s+- Follow-up: “(.+)”$", supplied, re.MULTILINE)
        require(len(prompts) == 12 and len(supplied_followups) == 3, "Researcher script could not be parsed unambiguously")
        by_id = dict(zip(EXPECTED_IDS, prompts))
        require(all(question["prompt"] == by_id[question["id"]] for question in questions), "A packaged prompt differs from the researcher-supplied wording")
        require(all(followups[f"behavioral-{index + 1:02d}"] == value for index, value in enumerate(supplied_followups)), "A behavioral follow-up differs from the researcher-supplied wording")
        wording_source = "researcher-script-and-expected-bank"
    return {"version": bank["version"], "question_ids": ids, "followup_ids": list(followups), "wording_checked_against": wording_source}


def inspect_info(info, manifest):
    require(info.get("CFBundleIdentifier") == "org.interviewpilot.prototype", "App has a testing or unexpected bundle identifier")
    require(info.get("CFBundleExecutable") == "InterviewPilot" and info.get("CFBundlePackageType") == "APPL", "Unexpected app executable/package type")
    require(info.get("CFBundleShortVersionString") == manifest["app_version"], "App version differs from package manifest")
    require(info.get("LSMinimumSystemVersion") == manifest["minimum_macos"] == "13.0", "Minimum macOS version differs from the protocol package")
    require(info.get("CFBundleVersion") == manifest["app_build"], "App build differs from package manifest")
    for key in ("NSCameraUsageDescription", "NSMicrophoneUsageDescription"):
        require(isinstance(info.get(key), str) and info[key].strip(), f"Missing {key}")
    for forbidden in ("LSEnvironment", "InterviewPilotTestDataDirectory"):
        require(forbidden not in info, f"Testing/environment override in participant Info.plist: {forbidden}")
    serialized = json.dumps(info)
    require(".testing" not in serialized and ".local-data" not in serialized and "/Users/" not in serialized, "Participant Info.plist contains local/test configuration")


def run_tool(arguments):
    result = subprocess.run(arguments, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60, check=False)
    require(result.returncode == 0, f"Read-only tool failed: {' '.join(arguments[:2])}: {result.stderr.strip()}")
    return result.stdout, result.stderr


def inspect_native(app_path, expected_architectures):
    require(sys.platform == "darwin", "Native package verification requires macOS codesign/lipo/otool")
    for name in ("codesign", "lipo", "otool", "strings"):
        require(Path("/usr/bin", name).is_file(), f"Required read-only inspection tool is unavailable: {name}")
    executable = app_path / "Contents/MacOS/InterviewPilot"
    run_tool(["/usr/bin/codesign", "--verify", "--deep", "--strict", str(app_path)])
    _, signing = run_tool(["/usr/bin/codesign", "-dvvv", str(app_path)])
    require("Signature=adhoc" in signing and "TeamIdentifier=not set" in signing, "Signing differs from the declared ad-hoc development package")
    architectures, _ = run_tool(["/usr/bin/lipo", "-archs", str(executable)])
    actual_architectures = architectures.split()
    require(set(actual_architectures) == set(expected_architectures) and len(actual_architectures) == 2, "Executable architectures differ from the package manifest")
    minimums = {}
    dependencies = set()
    for architecture in actual_architectures:
        load_commands, _ = run_tool(["/usr/bin/otool", "-arch", architecture, "-l", str(executable)])
        versions = re.findall(r"\bcmd LC_BUILD_VERSION\s+cmdsize \d+\s+platform \d+\s+minos ([\d.]+)", load_commands)
        versions += re.findall(r"\bcmd LC_VERSION_MIN_MACOSX\s+cmdsize \d+\s+version ([\d.]+)", load_commands)
        require(versions == ["13.0"], f"Unexpected deployment target for {architecture}: {versions}")
        require("cmd LC_RPATH" not in load_commands, f"Unexpected runtime search path in {architecture}; inspect before packaging")
        minimums[architecture] = versions[0]
        linked, _ = run_tool(["/usr/bin/otool", "-arch", architecture, "-L", str(executable)])
        for line in linked.splitlines():
            match = re.match(r"\s+(\S+)\s+\(compatibility version", line)
            if match:
                dependency = match.group(1)
                require(dependency.startswith(("/System/Library/", "/usr/lib/")), f"Non-system runtime dependency: {dependency}")
                dependencies.add(dependency)
    strings, _ = run_tool(["/usr/bin/strings", "-a", str(executable)])
    local_paths = [line for line in strings.splitlines() if any(prefix in line for prefix in ("/Users/", "/private/tmp/", "/var/folders/"))]
    require(all(line.endswith("resource_bundle_accessor.swift") for line in local_paths), "Unexpected embedded local path; inspect whether it is a runtime dependency")
    return {
        "codesign_deep_strict": "passed",
        "signing": "ad-hoc (not notarized)",
        "architectures": sorted(actual_architectures),
        "minimum_macos_by_architecture": minimums,
        "system_dependencies_only": True,
        "dependency_count": len(dependencies),
        "runtime_search_paths": [],
        "resource_accessor_source_path_strings": len(local_paths),
        "note": "Source-path strings are a resource-accessor fallback; the required resource bundle is present inside the app. No app execution or Gatekeeper/notarization assessment was performed.",
    }


def verify(archive_path, expected_bank_path):
    require(archive_path.is_file(), "Participant ZIP does not exist")
    expected_bank = json.loads(expected_bank_path.read_text(encoding="utf-8"))
    expected_info = plistlib.loads((PROJECT / "packaging/Info.plist").read_bytes())
    expected_directories = {ROOT_NAME}
    for relative in ALLOWED_FILES:
        parent = PurePosixPath(ROOT_NAME, relative).parent
        while str(parent) != ".":
            expected_directories.add(str(parent))
            parent = parent.parent

    with zipfile.ZipFile(archive_path) as archive:
        infos = archive.infolist()
        names = [info.filename for info in infos]
        require(len(names) == len(set(names)) == len({name.casefold() for name in names}), "Duplicated/case-colliding ZIP members")
        require(sum(info.file_size for info in infos) <= 256 * 1024 * 1024, "Unexpectedly large participant payload")
        files = {}
        for info in infos:
            require(info.filename == info.orig_filename, "NUL-truncated ZIP member name")
            parts = safe_components(info.filename)
            mode = (info.external_attr >> 16) & 0xFFFF
            require(not stat.S_ISLNK(mode), f"Symbolic link in participant ZIP: {info.filename}")
            require(not info.flag_bits & 1, "Encrypted ZIP members cannot be verified")
            if info.is_dir():
                require(stat.S_IFMT(mode) in (0, stat.S_IFDIR), f"Irregular directory entry: {info.filename}")
                require(info.filename.rstrip("/") in expected_directories, f"Unexpected directory: {info.filename}")
                continue
            require(stat.S_IFMT(mode) in (0, stat.S_IFREG), f"Non-regular ZIP member: {info.filename}")
            relative = "/".join(parts[1:])
            require(relative in ALLOWED_FILES, f"Unexpected/private/test file in participant ZIP: {relative}")
            files[relative] = info
        require(set(files) == ALLOWED_FILES, f"Missing participant files: {sorted(ALLOWED_FILES - set(files))}")
        require(archive.testzip() is None, "ZIP CRC validation failed")
        manifest = json.loads(archive.read(files[MANIFEST]))
        require(manifest.get("format") == "interview-pilot-participant-package-v1", "Unknown participant package format")
        require(manifest.get("app_version") == expected_info["CFBundleShortVersionString"], "Unexpected participant app version")
        require(manifest.get("app_build") == expected_info["CFBundleVersion"], "Unexpected participant app build")
        require(manifest.get("question_bank_version") == "pilot-interview-1", "Unexpected manifest question-bank version")
        require(manifest.get("minimum_macos") == "13.0", "Unexpected manifest minimum macOS")
        require(manifest.get("architectures") == ["arm64", "x86_64"], "Unexpected manifest architectures")
        require(manifest.get("signing") == "ad-hoc (not notarized)", "Unexpected manifest signing declaration")
        records = manifest.get("files")
        require(isinstance(records, dict) and set(records) == ALLOWED_FILES - {MANIFEST}, "Manifest membership differs from ZIP payload")
        for relative, info in files.items():
            mode = stat.S_IMODE((info.external_attr >> 16) & 0xFFFF)
            required_mode = "0755" if relative == EXECUTABLE else "0644"
            require(mode == int(required_mode, 8), f"ZIP permissions differ for {relative}: {mode:o}")
            if relative == MANIFEST:
                continue
            record = records[relative]
            require(isinstance(record, dict) and record.get("mode") == required_mode, f"Manifest mode differs for {relative}")
            require(type(record.get("size")) is int and record["size"] == info.file_size, f"Manifest size differs for {relative}")
            require(isinstance(record.get("sha256"), str) and re.fullmatch(r"[0-9a-f]{64}", record["sha256"]), f"Invalid SHA-256 field for {relative}")
            require(hashlib.sha256(archive.read(info)).hexdigest() == record["sha256"], f"Manifest hash differs for {relative}")

        info = plistlib.loads(archive.read(files[APP_INFO]))
        inspect_info(info, manifest)
        resource_info = plistlib.loads(archive.read(files[RESOURCE_INFO]))
        require(resource_info.get("CFBundleIdentifier") == "org.interviewpilot.prototype.resources", "Unexpected resource bundle identifier")
        require("LSEnvironment" not in resource_info and "InterviewPilotTestDataDirectory" not in resource_info, "Testing override in resource bundle")
        bank = json.loads(archive.read(files[BANK]))
        bank_receipt = check_bank(bank, expected_bank)
        guide = archive.read(files["START HERE.txt"]).decode("utf-8")
        require(guide.strip(), "Participant guide is empty")
        check_no_reference_answers(guide, "participant guide")
        require(not any(token in guide for token in ("/Users/", ".local-data/", "researcher-supplied-interview.md")), "Participant guide contains local/researcher-only references")

        with tempfile.TemporaryDirectory(prefix="interview-pilot-package-check-") as temporary:
            destination = Path(temporary)
            # Names/types were checked before extraction. No symlinks or arbitrary
            # extractall paths are accepted; restore the already verified modes.
            for relative, member in files.items():
                target = destination / ROOT_NAME / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as source, target.open("xb") as output:
                    shutil.copyfileobj(source, output)
                os.chmod(target, 0o755 if relative == EXECUTABLE else 0o644)
            native = inspect_native(destination / ROOT_NAME / APP, manifest["architectures"])

    return {
        "verified": True,
        "archive": str(archive_path.resolve()),
        "archive_sha256": sha256_file(archive_path),
        "regular_file_count_including_manifest": len(files),
        "payload_files": sorted(files),
        "zip_crc": "passed",
        "manifest_hashes_sizes_modes": "passed",
        "no_study_data_or_researcher_references": True,
        "normal_bundle_identifier": info["CFBundleIdentifier"],
        "app_version": info["CFBundleShortVersionString"],
        "app_build": info["CFBundleVersion"],
        "no_bundled_testing_data_override": True,
        "question_bank": bank_receipt,
        "native_inspection": native,
        "limitations": ["Static package inspection only; this does not establish execution on another Mac or Cluely compatibility there.", "Ad-hoc signature verification is not notarization or Gatekeeper approval."],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip", type=Path)
    parser.add_argument("--receipt", type=Path, help="Optional JSON receipt written outside the ZIP")
    parser.add_argument("--expected-bank", type=Path, default=PROJECT / "Sources/InterviewPilot/Resources/questions.json")
    arguments = parser.parse_args()
    if arguments.receipt:
        require(arguments.receipt.resolve() not in {arguments.zip.resolve(), arguments.expected_bank.resolve()}, "Receipt must not overwrite a verification input")
    try:
        result = verify(arguments.zip, arguments.expected_bank)
    except Exception as error:
        result = {"verified": False, "archive": str(arguments.zip), "error": str(error)}
        status = 1
    else:
        status = 0
    if arguments.receipt:
        arguments.receipt.parent.mkdir(parents=True, exist_ok=True)
        arguments.receipt.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return status


if __name__ == "__main__":
    sys.exit(main())
