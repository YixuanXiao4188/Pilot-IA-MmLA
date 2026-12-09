#!/usr/bin/env python3
"""Render the frozen manuscript JSON as readable Markdown."""
import json
from pathlib import Path

root = Path(__file__).resolve().parent
paper = json.loads((root / "manuscript.json").read_text())

lines = ["# " + paper["title"], "", "## Authors", ", ".join(paper["authors"]), "", "## Abstract", paper["abstract"], ""]
if paper.get("keywords"):
    lines += ["**Author Keywords:** " + paper["keywords"], ""]

for section in paper["sections"]:
    lines += ["## " + section["heading"], ""]
    for block in section["blocks"]:
        if block["type"] == "paragraph":
            lines += [block["text"], ""]
        elif block["type"] == "table":
            lines += [
                "| " + " | ".join(block["columns"]) + " |",
                "| " + " | ".join(["---"] * len(block["columns"])) + " |",
            ]
            lines += ["| " + " | ".join(row) + " |" for row in block["rows"]]
            lines += ["", block["caption"], ""]

lines += ["## References", ""]
for reference in paper["references"]:
    lines += [f"[{reference['number']}] {reference['text']}"]

(root / "manuscript.md").write_text("\n".join(lines) + "\n")
