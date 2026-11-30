#!/usr/bin/env python3
"""Generate method invocations only; never copy or rewrite test bodies."""

import pathlib
import re
import sys

destination = pathlib.Path(sys.argv[1])
source_files = [pathlib.Path(value) for value in sys.argv[2:]]
tests = []
for path in source_files:
    source = path.read_text()
    declarations = list(re.finditer(r"\bclass\s+(\w+)\s*:\s*XCTestCase\b", source))
    for method in re.finditer(r"\bfunc\s+(test\w+)\s*\(([^)]*)\)([^\{]*)\{", source):
        owners = [item for item in declarations if item.start() < method.start()]
        if not owners or method.group(2).strip() or "async" in method.group(3):
            raise SystemExit(f"Compatibility runner cannot execute {path}:{method.group(1)}; use native XCTest.")
        tests.append((owners[-1].group(1), method.group(1)))

if not tests:
    raise SystemExit("No XCTest methods found; refusing an empty compatibility run.")
if len(tests) != len(set(tests)):
    raise SystemExit("Duplicate XCTest method identity found.")

lines = [
    "import Foundation",
    "import XCTest",
    "var completed = 0",
    "func run<T: XCTestCase>(_ name: String, _ instance: T, _ body: () throws -> Void) {",
    "    let before = TestHarness.failures",
    "    do {",
    "        try instance.setUpWithError()",
    "        do { try body() } catch { XCTFail(\"Test threw: \\(error)\") }",
    "        try instance.tearDownWithError()",
    "    } catch { XCTFail(\"Setup/teardown threw: \\(error)\") }",
    "    completed += 1",
    '    print("\\(TestHarness.failures == before ? "PASS" : "FAIL") \\(name)")',
    "}",
]
for index, (owner, name) in enumerate(tests):
    lines += [f"let instance{index} = {owner}()", f'run("{owner}.{name}", instance{index}, instance{index}.{name})']
lines += [
    'print("Executed \\(completed) existing test methods, \\(TestHarness.assertions) assertions, \\(TestHarness.failures) failures (compatibility runner; NOT native XCTest).")',
    "exit(TestHarness.failures == 0 ? 0 : 1)",
]
destination.write_text("\n".join(lines) + "\n")
print(f"Discovered {len(tests)} existing synchronous XCTest methods.")
