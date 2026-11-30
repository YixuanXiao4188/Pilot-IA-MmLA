#!/bin/bash
set -euo pipefail

# Native XCTest is the primary path. A narrow, honestly labeled fallback executes
# the SAME source test methods when this Mac's SwiftPM/XCTest installation fails.
project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mode="${1:-auto}"
case "$mode" in
  auto|native|compatibility) ;;
  *) echo "Usage: bash scripts/test-core.sh [auto|native|compatibility]" >&2; exit 2 ;;
esac
if [ "$#" -gt 1 ]; then
  echo "Usage: bash scripts/test-core.sh [auto|native|compatibility]" >&2
  exit 2
fi

work_dir="$(mktemp -d "${TMPDIR:-/private/tmp}/interview-pilot-core-tests.XXXXXX")"
echo "Core test receipts: $work_dir"
mkdir -p "$work_dir/package/Sources" "$work_dir/package/Tests" "$work_dir/ModuleCache"
cp -R "$project_dir/Sources/StudyCore" "$work_dir/package/Sources/StudyCore"
cp -R "$project_dir/Tests/StudyCoreTests" "$work_dir/package/Tests/StudyCoreTests"
cat > "$work_dir/package/Package.swift" <<'PACKAGE'
// swift-tools-version: 5.9
import PackageDescription
let package = Package(name: "StudyCoreChecks", platforms: [.macOS(.v13)], targets: [
    .target(name: "StudyCore"),
    .testTarget(name: "StudyCoreTests", dependencies: ["StudyCore"])
])
PACKAGE

export CLANG_MODULE_CACHE_PATH="$work_dir/ModuleCache"
export SWIFT_MODULE_CACHE_PATH="$work_dir/ModuleCache"
if [ "$mode" != compatibility ]; then
  if swift test --package-path "$work_dir/package" --disable-sandbox \
      --scratch-path "$work_dir/swiftpm" --cache-path "$work_dir/cache" \
      --config-path "$work_dir/config" --security-path "$work_dir/security" \
      --manifest-cache local > "$work_dir/native-test.log" 2>&1; then
    cat "$work_dir/native-test.log"
    echo "Native XCTest passed."
    exit 0
  fi
  if [ "$mode" = native ] || ! grep -Eq "Invalid manifest|no such module 'XCTest'|could not build module 'XCTest'|redefinition of module 'SwiftBridging'" "$work_dir/native-test.log"; then
    cat "$work_dir/native-test.log" >&2
    echo "Native tests failed; not masking an unrecognized build or test failure." >&2
    exit 1
  fi
  echo "Native failure details: $work_dir/native-test.log"
  echo "Native SwiftPM/XCTest is unavailable on this toolchain. Running compatibility checks; this is NOT a native XCTest result."
fi

swift_compiler="$(xcrun --find swiftc)"
sdk_dir="$(xcrun --sdk macosx --show-sdk-path)"
swift_include="$(cd "$(dirname "$swift_compiler")/../include/swift" && pwd)"
compiler_options=(-sdk "$sdk_dir" -target "$(uname -m)-apple-macosx13.0" -swift-version 5 -module-cache-path "$work_dir/ModuleCache")
if [ -f "$swift_include/module.modulemap" ] && [ -f "$swift_include/bridging.modulemap" ] \
    && grep -q 'module SwiftBridging' "$swift_include/module.modulemap" \
    && grep -q 'module SwiftBridging' "$swift_include/bridging.modulemap"; then
  printf '// Hide duplicate SwiftBridging declaration for this test process only.\n' > "$work_dir/empty.modulemap"
  python3 - "$swift_include/module.modulemap" "$work_dir/empty.modulemap" "$work_dir/overlay.json" <<'OVERLAY'
import json, pathlib, sys
pathlib.Path(sys.argv[3]).write_text(json.dumps({"version": 0, "roots": [
    {"type": "file", "name": sys.argv[1], "external-contents": sys.argv[2]}
]}))
OVERLAY
  compiler_options+=(-vfsoverlay "$work_dir/overlay.json" -Xcc -ivfsoverlay -Xcc "$work_dir/overlay.json")
fi

"$swift_compiler" "${compiler_options[@]}" -parse-as-library -module-name StudyCore \
  -enable-testing -emit-module -emit-module-path "$work_dir/StudyCore.swiftmodule" \
  -emit-library -static "$work_dir"/package/Sources/StudyCore/*.swift -o "$work_dir/libStudyCore.a"
cp "$project_dir/scripts/test-support/XCTestCompatibility.swift.txt" "$work_dir/XCTest.swift"
"$swift_compiler" "${compiler_options[@]}" -parse-as-library -module-name XCTest \
  -emit-module -emit-module-path "$work_dir/XCTest.swiftmodule" \
  -emit-library -static "$work_dir/XCTest.swift" -o "$work_dir/libXCTest.a"
python3 "$project_dir/scripts/test-support/make-compatibility-runner.py" \
  "$work_dir/main.swift" "$work_dir"/package/Tests/StudyCoreTests/*.swift
"$swift_compiler" "${compiler_options[@]}" -I "$work_dir" \
  "$work_dir"/package/Tests/StudyCoreTests/*.swift "$work_dir/main.swift" \
  "$work_dir/libStudyCore.a" "$work_dir/libXCTest.a" -o "$work_dir/run-core-tests"
"$work_dir/run-core-tests" | tee "$work_dir/compatibility-test.log"
