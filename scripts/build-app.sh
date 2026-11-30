#!/bin/bash
set -euo pipefail

# Build a development .app using only the local Apple toolchain.
project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
configuration="${1:-release}"
architecture_mode="${2:-native}"

case "$configuration" in
  debug|release) ;;
  *)
    echo "Usage: $0 [debug|release] [native|universal]" >&2
    exit 2
    ;;
esac
case "$architecture_mode" in
  native|universal) ;;
  *)
    echo "Usage: $0 [debug|release] [native|universal]" >&2
    exit 2
    ;;
esac
if [ "$#" -gt 2 ]; then
  echo "Usage: $0 [debug|release] [native|universal]" >&2
  exit 2
fi

cd "$project_dir"
mkdir -p "$project_dir/.build"
export CLANG_MODULE_CACHE_PATH="$project_dir/.build/clang-cache"
export SWIFT_MODULE_CACHE_PATH="$project_dir/.build/swift-cache"
swiftpm_options=(
  --disable-sandbox
  --cache-path "$project_dir/.build/swiftpm-cache"
  --config-path "$project_dir/.build/swiftpm-config"
  --security-path "$project_dir/.build/swiftpm-security"
  --manifest-cache local
)

json_string() {
  local escaped="${1//\\/\\\\}"
  escaped="${escaped//\"/\\\"}"
  printf '"%s"' "$escaped"
}

direct_build() {
  # Some CLT installations have mismatched SwiftPM ManifestAPI binaries. The
  # app has no external packages, so compiling the same source files directly
  # is a bounded fallback that does not alter the installed Apple toolchain.
  local build_arch="$1"
  build_dir="$project_dir/.build/direct-$configuration-$build_arch"
  mkdir -p "$build_dir/ModuleCache"
  local swift_compiler sdk_dir
  swift_compiler="$(xcrun --find swiftc)"
  sdk_dir="$(xcrun --sdk macosx --show-sdk-path)"
  local compiler_options=(
    -sdk "$sdk_dir" -target "$build_arch-apple-macosx13.0"
    -swift-version 5 -module-cache-path "$build_dir/ModuleCache"
  )
  if [ "$configuration" = release ]; then
    compiler_options+=(-O)
  else
    compiler_options+=(-Onone -g)
  fi

  local core_log="$build_dir/core-build.log"
  if ! "$swift_compiler" "${compiler_options[@]}" -parse-as-library \
      -module-name StudyCore -enable-testing -emit-module \
      -emit-module-path "$build_dir/StudyCore.swiftmodule" \
      -emit-library -static Sources/StudyCore/*.swift \
      -o "$build_dir/libStudyCore.a" >"$core_log" 2>&1; then
    if grep -q "redefinition of module 'SwiftBridging'" "$core_log"; then
      # Affected CLT releases declare SwiftBridging twice. Hide only the old
      # declaration through a local compiler overlay; do not edit SDK files.
      local swift_include overlay_path empty_modulemap
      swift_include="$(cd "$(dirname "$swift_compiler")/../include/swift" && pwd)"
      overlay_path="$build_dir/module-overlay.json"
      empty_modulemap="$build_dir/empty.modulemap"
      printf '// Duplicate SwiftBridging declaration hidden for this build.\n' > "$empty_modulemap"
      {
        printf '{"version":0,"roots":[{"type":"file","name":'
        json_string "$swift_include/module.modulemap"
        printf ',"external-contents":'
        json_string "$empty_modulemap"
        printf '}]}'
      } > "$overlay_path"
      compiler_options+=(-vfsoverlay "$overlay_path" -Xcc -ivfsoverlay -Xcc "$overlay_path")
      "$swift_compiler" "${compiler_options[@]}" -parse-as-library \
        -module-name StudyCore -enable-testing -emit-module \
        -emit-module-path "$build_dir/StudyCore.swiftmodule" \
        -emit-library -static Sources/StudyCore/*.swift \
        -o "$build_dir/libStudyCore.a"
    else
      cat "$core_log" >&2
      return 1
    fi
  fi

  local resource_bundle="$build_dir/InterviewPilot_InterviewPilot.bundle"
  mkdir -p "$resource_bundle"
  ditto Sources/InterviewPilot/Resources "$resource_bundle/Resources"
  cat > "$resource_bundle/Info.plist" <<'RESOURCE_PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleIdentifier</key><string>org.interviewpilot.prototype.resources</string>
<key>CFBundleName</key><string>InterviewPilot resources</string>
<key>CFBundlePackageType</key><string>BNDL</string>
<key>CFBundleVersion</key><string>1</string>
</dict></plist>
RESOURCE_PLIST
  cat > "$build_dir/resource_bundle_accessor.swift" <<'RESOURCE_ACCESSOR'
import Foundation

extension Foundation.Bundle {
    static let module: Bundle = {
        let name = "InterviewPilot_InterviewPilot.bundle"
        let candidates = [
            Bundle.main.resourceURL?.appendingPathComponent(name),
            Bundle.main.bundleURL.appendingPathComponent(name),
            URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent(name)
        ]
        for candidate in candidates {
            if let candidate, let bundle = Bundle(url: candidate) { return bundle }
        }
        fatalError("InterviewPilot resource bundle is missing.")
    }()
}
RESOURCE_ACCESSOR
  "$swift_compiler" "${compiler_options[@]}" -parse-as-library \
    -module-name InterviewPilot -I "$build_dir" \
    Sources/InterviewPilot/*.swift "$build_dir/resource_bundle_accessor.swift" \
    "$build_dir/libStudyCore.a" -o "$build_dir/InterviewPilot"
}

build_one_architecture() {
  local build_arch="$1"
  local package_log="$project_dir/.build/package-build-$configuration-$build_arch.log"
  echo "Building $configuration for $build_arch..."
  if [ "${INTERVIEW_PILOT_DIRECT_BUILD:-0}" = 1 ]; then
    direct_build "$build_arch"
  elif swift build "${swiftpm_options[@]}" --configuration "$configuration" --arch "$build_arch" 2>&1 | tee "$package_log"; then
    build_dir="$(swift build "${swiftpm_options[@]}" --configuration "$configuration" --arch "$build_arch" --show-bin-path)"
  elif grep -q 'Invalid manifest' "$package_log" && grep -q 'PackageDescription' "$package_log"; then
    echo "SwiftPM manifest tooling is incompatible; compiling dependency-free sources directly."
    direct_build "$build_arch"
  else
    echo "Build failed; see $package_log." >&2
    return 1
  fi
}

if [ "$architecture_mode" = universal ]; then
  build_one_architecture arm64
  arm_build_dir="$build_dir"
  build_one_architecture x86_64
  intel_build_dir="$build_dir"
  build_dir="$project_dir/.build/universal-$configuration"
  mkdir -p "$build_dir"
  xcrun lipo -create "$arm_build_dir/InterviewPilot" "$intel_build_dir/InterviewPilot" -output "$build_dir/InterviewPilot"
  xcrun lipo "$build_dir/InterviewPilot" -verify_arch arm64 x86_64
  # The JSON/media resource bundle is architecture-independent.
  for resource_bundle in "$arm_build_dir"/*.bundle; do
    if [ -d "$resource_bundle" ]; then
      ditto "$resource_bundle" "$build_dir/$(basename "$resource_bundle")"
    fi
  done
else
  build_one_architecture "$(uname -m)"
fi

dist_dir="$project_dir/dist"
mkdir -p "$dist_dir"
staging_dir="$(mktemp -d "$dist_dir/.package.XXXXXX")"
trap 'rm -rf "$staging_dir"' EXIT

staged_app="$staging_dir/InterviewPilot.app"
contents_dir="$staged_app/Contents"
mkdir -p "$contents_dir/MacOS" "$contents_dir/Resources"
install -m 755 "$build_dir/InterviewPilot" "$contents_dir/MacOS/InterviewPilot"
cp "$project_dir/packaging/Info.plist" "$contents_dir/Info.plist"

# Keep SwiftPM resource bundles intact so Bundle.module can locate them.
for resource_bundle in "$build_dir"/*.bundle; do
  if [ -d "$resource_bundle" ]; then
    ditto "$resource_bundle" "$contents_dir/Resources/$(basename "$resource_bundle")"
  fi
done

plutil -lint "$contents_dir/Info.plist"
codesign --force --deep --sign - "$staged_app"
codesign --verify --deep --strict "$staged_app"

# Replace only this script's generated application after staging succeeds.
app_dir="$dist_dir/InterviewPilot.app"
rm -rf "$app_dir"
mv "$staged_app" "$app_dir"
echo "Built: $app_dir"
echo "Architectures: $(xcrun lipo -archs "$app_dir/Contents/MacOS/InterviewPilot")"
echo "Development signature only; this app is not Developer ID-signed or notarized."
