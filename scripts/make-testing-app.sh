#!/bin/bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source_app="$project_dir/dist/InterviewPilot.app"
test_data_dir="${1:-$project_dir/.local-data/fulltest/ui}"
if [ "$#" -gt 1 ]; then
  echo "Usage: $0 [isolated-test-data-directory]" >&2
  exit 2
fi
if [ ! -d "$source_app" ]; then
  echo "Build dist/InterviewPilot.app before making the separate testing app." >&2
  exit 1
fi
source_binary="$source_app/Contents/MacOS/InterviewPilot"
if [ ! -f "$source_binary" ]; then
  echo "The source application is missing its executable." >&2
  exit 1
fi
newer_source="$(find "$project_dir/Sources" -type f \( -name '*.swift' -o -name '*.json' \) -newer "$source_binary" -print -quit)"
if [ -n "$newer_source" ]; then
  echo "Rebuild the main application before making a testing copy; a source/resource file is newer:" >&2
  echo "$newer_source" >&2
  exit 1
fi
if ! /usr/bin/strings "$source_binary" | grep -F 'InterviewPilotTestDataDirectory' > /dev/null; then
  echo "The source executable does not contain the isolated testing-data override. Rebuild it first." >&2
  exit 1
fi
mkdir -p "$test_data_dir"
staging_dir="$(mktemp -d "$project_dir/dist/.testing-package.XXXXXX")"
trap 'rm -rf "$staging_dir"' EXIT
staged_app="$staging_dir/InterviewPilot-Testing.app"
ditto "$source_app" "$staged_app"
plist="$staged_app/Contents/Info.plist"
plutil -replace CFBundleIdentifier -string org.interviewpilot.prototype.testing "$plist"
plutil -replace CFBundleDisplayName -string 'Interview Pilot Testing' "$plist"
plutil -replace CFBundleName -string InterviewPilotTesting "$plist"
plutil -insert InterviewPilotTestDataDirectory -string "$test_data_dir" "$plist"
plutil -lint "$plist"
codesign --force --deep --sign - "$staged_app"
codesign --verify --deep --strict "$staged_app"
destination="$project_dir/dist/InterviewPilot-Testing.app"
rm -rf "$destination"
mv "$staged_app" "$destination"
echo "Testing app: $destination"
echo "Isolated data: $test_data_dir"
echo "The production application and its participant data were not changed."
