# Reproduction notes

Run commands from the repository root. Keep the unmodified individual records, source archive and archived bibliographic metadata when regenerating the source-dependent exports. Run each step only if its inputs changed.

```sh
python3 research/feature-evidence-review-2026-12-06/protocol/normalize_records.py
python3 research/feature-evidence-review-2026-12-06/protocol/build_bibliography.py
python3 research/feature-evidence-review-2026-12-06/protocol/build_feature_framework.py
```

`compose_report.py` writes the English report content JSON. `build_documents.py` uses that content plus the individually reviewed records to create both Word documents with native footnotes. It uses `python-docx` and bundled Documents skill helpers; its original absolute `PYTHON` and `SKILL` paths must be adapted outside this machine. Earlier retrieval/drafting scripts are historical process records, not prerequisites for reading or using the completed research.

The Chinese document names the font **Noto Serif CJK SC**, freely available under the SIL Open Font License from the official `notofonts/noto-cjk` repository. For the final local render, Regular and Bold OTF files were placed under `protocol/fonts/` and a task-local fontconfig file supplied through `FONTCONFIG_FILE`; no system font installation was needed. Those large binaries and machine-specific cache/config files are not in the portable ZIP. Word can substitute another suitable Chinese serif font; inspect the result after changing fonts.

After any document change, run the Documents skill's `footnotes_report.py --require-footnotes`, render with its bundled `render_docx.py`, and inspect **every** final page. The completed documents were visually inspected as 10 English and 4 Chinese pages. Page counts can change with another renderer or substituted font.

`finalize_package.py` performs focused consistency checks, writes the artifact receipt and packages review-owned outputs. Its recorded visual-review status applies only to the inspected DOCX hashes and becomes invalid when those bytes change. It does not independently re-read the papers, assess correctness or render the documents. A fresh visual review is required before recording a new visual-review receipt.
