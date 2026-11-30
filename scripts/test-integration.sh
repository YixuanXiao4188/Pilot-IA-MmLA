#!/bin/bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ "$#" -gt 1 ] || { [ "$#" -eq 1 ] && [ "$1" != --seed-ui ]; }; then
  echo "Usage: $0 [--seed-ui]" >&2
  exit 2
fi
cd "$project_dir"
build_dir="$project_dir/.build/integration"
test_dir="$project_dir/.local-data/fulltest"
mkdir -p "$build_dir/ModuleCache" "$test_dir/fixtures" "$test_dir/integration"

ffmpeg_bin="${FFMPEG_BIN:-}"
if [ -z "$ffmpeg_bin" ]; then ffmpeg_bin="$(command -v ffmpeg || true)"; fi
if [ -z "$ffmpeg_bin" ] && [ -x "$HOME/.local/bin/ffmpeg" ]; then ffmpeg_bin="$HOME/.local/bin/ffmpeg"; fi
if [ ! -x "$ffmpeg_bin" ]; then
  echo "An existing ffmpeg executable is required; set FFMPEG_BIN. No installation is performed." >&2
  exit 1
fi
fixture="$test_dir/fixtures/synthetic-av.mov"
"$ffmpeg_bin" -hide_banner -loglevel error -y \
  -f lavfi -i 'testsrc2=size=640x360:rate=30' \
  -f lavfi -i 'sine=frequency=440:sample_rate=48000' \
  -t 12 -c:v libx264 -pix_fmt yuv420p -c:a aac \
  -metadata comment='Synthetic generated test fixture; no camera or microphone' \
  -movflags +faststart "$fixture"

swift_compiler="$(xcrun --find swiftc)"
sdk_dir="$(xcrun --sdk macosx --show-sdk-path)"
compiler_options=(-sdk "$sdk_dir" -target "$(uname -m)-apple-macosx13.0" -swift-version 5 -Onone -g -module-cache-path "$build_dir/ModuleCache")
core_log="$build_dir/core-build.log"
if ! "$swift_compiler" "${compiler_options[@]}" -parse-as-library -module-name StudyCore \
    -enable-testing -emit-module -emit-module-path "$build_dir/StudyCore.swiftmodule" \
    -emit-library -static Sources/StudyCore/*.swift -o "$build_dir/libStudyCore.a" >"$core_log" 2>&1; then
  if ! grep -q "redefinition of module 'SwiftBridging'" "$core_log"; then cat "$core_log" >&2; exit 1; fi
  swift_include="$(cd "$(dirname "$swift_compiler")/../include/swift" && pwd)"
  printf '// Local duplicate SwiftBridging declaration overlay.\n' > "$build_dir/empty.modulemap"
  python3 - "$swift_include/module.modulemap" "$build_dir/empty.modulemap" "$build_dir/module-overlay.json" <<'PY'
import json, sys
with open(sys.argv[3], 'w') as handle:
    json.dump({'version': 0, 'roots': [{'type': 'file', 'name': sys.argv[1], 'external-contents': sys.argv[2]}]}, handle)
PY
  compiler_options+=(-vfsoverlay "$build_dir/module-overlay.json" -Xcc -ivfsoverlay -Xcc "$build_dir/module-overlay.json")
  "$swift_compiler" "${compiler_options[@]}" -parse-as-library -module-name StudyCore \
    -enable-testing -emit-module -emit-module-path "$build_dir/StudyCore.swiftmodule" \
    -emit-library -static Sources/StudyCore/*.swift -o "$build_dir/libStudyCore.a"
fi

resource_bundle="$build_dir/InterviewPilot_InterviewPilot.bundle"
mkdir -p "$resource_bundle"
ditto Sources/InterviewPilot/Resources "$resource_bundle/Resources"
cat > "$resource_bundle/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict><key>CFBundleIdentifier</key><string>org.interviewpilot.integration.resources</string><key>CFBundlePackageType</key><string>BNDL</string></dict></plist>
PLIST
cat > "$build_dir/resource_bundle_accessor.swift" <<'SWIFT'
import Foundation
extension Foundation.Bundle {
    static let module = Bundle(url: URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("InterviewPilot_InterviewPilot.bundle"))!
}
SWIFT
"$swift_compiler" "${compiler_options[@]}" -D INTEGRATION_TEST -parse-as-library \
  -module-name InterviewPilotIntegration -I "$build_dir" Sources/InterviewPilot/*.swift \
  Tests/Integration/StudyModelIntegration.swift "$build_dir/resource_bundle_accessor.swift" \
  "$build_dir/libStudyCore.a" -o "$build_dir/model-integration"

run_dir="$(mktemp -d "$test_dir/integration/run.XXXXXX")"
if [ "${1:-}" = --seed-ui ]; then
  "$build_dir/model-integration" "$run_dir" "$fixture" "$test_dir/ui"
else
  "$build_dir/model-integration" "$run_dir" "$fixture"
fi

# Verify the exported artifact independently of the Swift exporter/model.
python3 - "$run_dir/integration-receipt.json" <<'PY'
import hashlib, json, pathlib, sys, zipfile
receipt_path = pathlib.Path(sys.argv[1])
receipt = json.loads(receipt_path.read_text())
archive = pathlib.Path(receipt['export_path'])
with zipfile.ZipFile(archive) as package:
    assert package.testzip() is None, 'ZIP CRC validation failed'
    manifests = [n for n in package.namelist() if n.endswith('/manifest.json') and not n.startswith('__MACOSX/')]
    assert len(manifests) == 1, 'Expected exactly one manifest'
    manifest_name = manifests[0]
    prefix = manifest_name.rsplit('/', 1)[0] + '/'
    manifest = json.loads(package.read(manifest_name))
    assert manifest['format'] == 'interview-pilot-export-v1'
    expected = {manifest_name}
    for relative, description in manifest['files'].items():
        assert not relative.startswith('/') and '..' not in pathlib.PurePosixPath(relative).parts, 'Unsafe manifest path'
        name = prefix + relative
        expected.add(name)
        content = package.read(name)
        assert len(content) == description['size'], f'Size mismatch: {relative}'
        assert hashlib.sha256(content).hexdigest() == description['sha256'], f'Hash mismatch: {relative}'
    actual = {n for n in package.namelist() if not n.endswith('/') and not n.startswith('__MACOSX/')}
    assert actual == expected, f'Unexpected/missing ZIP members: {actual ^ expected}'
    session = json.loads(package.read(prefix + 'session.json'))
    assert session['stage'] == 'complete'
    assert len(session['responses']) == 4
    for response in session['responses']:
        assert prefix + response['relativeFile'] in actual
        assert all(0 <= a['start'] < a['end'] <= response['duration'] + 0.001 and a['end'] - a['start'] <= 10.000000001 for a in response['annotations'])
    events = [json.loads(line) for line in package.read(prefix + 'events.jsonl').decode().splitlines()]
    required = {'participant_opened', 'annotation_added', 'annotation_edited', 'annotation_removed', 'annotation_undo_redo', 'review_completed', 'session_completed', 'export_requested'}
    assert required <= {e['type'] for e in events}
    assert all('annotation_id' in event['details'] and 'created_at' in event['details'] for event in events if event['type'] == 'annotation_added')
    snapshots = [event['details'] for event in events if event['type'] == 'annotation_undo_redo']
    assert snapshots and all(isinstance(snapshot['annotations'], list) and snapshot['response_id'] for snapshot in snapshots)
    assert manifest['metadata']['question_bank'] == session['bank']['version']
    assert manifest['metadata']['annotation_protocol'] == session['annotationProtocolVersion']
receipt['independent_zip_verification'] = {'status': 'passed', 'manifest_files': len(manifest['files']), 'events': len(events)}
receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
print(f"PASS: independent ZIP, manifest, SHA-256, session and event verification ({len(manifest['files'])} files)")
print(f'Receipt: {receipt_path}')
PY
