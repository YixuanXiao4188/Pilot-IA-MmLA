#!/bin/bash
set -euo pipefail
project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
test_dir="$project_dir/.build/capture-integration"
mkdir -p "$test_dir/ModuleCache" "$test_dir/fixtures"
compiler="$(xcrun --find swiftc)"
sdk="$(xcrun --sdk macosx --show-sdk-path)"
flags=(-swift-version 5 -target "$(uname -m)-apple-macosx13.0" -sdk "$sdk" -module-cache-path "$test_dir/ModuleCache")
swift_include="$(cd "$(dirname "$compiler")/../include/swift" && pwd)"
if [ -f "$swift_include/module.modulemap" ] && [ -f "$swift_include/bridging.modulemap" ] && /usr/bin/grep -q 'module SwiftBridging' "$swift_include/module.modulemap" && /usr/bin/grep -q 'module SwiftBridging' "$swift_include/bridging.modulemap"; then
    printf '// Duplicate legacy module map hidden only for this test compiler.\n' > "$test_dir/empty.modulemap"
    /usr/bin/python3 - "$test_dir" "$swift_include" <<'PY'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
(root / "overlay.json").write_text(json.dumps({"version": 0, "roots": [{"type": "file", "name": str(pathlib.Path(sys.argv[2]) / "module.modulemap"), "external-contents": str(root / "empty.modulemap") }]}))
PY
    flags+=(-vfsoverlay "$test_dir/overlay.json" -Xcc -ivfsoverlay -Xcc "$test_dir/overlay.json")
fi
"$compiler" "${flags[@]}" -parse-as-library "$project_dir/Sources/InterviewPilot/CaptureEngine.swift" "$project_dir/Tests/Integration/CaptureEngineIntegration.swift" -o "$test_dir/CaptureIntegrationTests"
"$test_dir/CaptureIntegrationTests" "$test_dir/fixtures/$(date +%Y%m%d-%H%M%S)-$$"
