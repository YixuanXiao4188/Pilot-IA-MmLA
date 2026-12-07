# Feature evidence review — 6 December 2026

This is a literature-derived research package for publicly observable thinking, planning and reading interactional displays. It reviews Heller and Nielsen plus 18 additional papers. It deliberately does not select features according to the existing extraction pipeline or recordings.

## Start here

1. `outputs/Feature-Research-Summary-ZH.docx`: Chinese decision summary.
2. `outputs/Feature-Evidence-Review.docx`: English critical synthesis, proposed measurement and validation framework, native Word footnotes and 20 references.
3. `outputs/feature_framework.csv` or `.json`: 18 proposed feature families, with definitions, units, opportunity denominators, measurement requirements, missingness, alternative explanations and claim boundaries.
4. `outputs/evidence_matrix.csv` or `.json`: one record per paper, linking the supporting findings to design limits and feature decisions. The JSON retains the complete individual appraisal records.
5. `appraisals/H01.md`, `N01.md`, and `R01.md`–`R18.md`: 20 individual critical appraisals. Structured records for R06–R10 are in `records/`; the other individual JSON records are in `appraisals/`.
6. `outputs/references.bib` and `.ris`: importable bibliography using the stable paper IDs above.

## Research record and interpretation

`protocol/review_protocol.md` records the target, selection process and appraisal approach. Search/retrieval logs retain access failures, replacements and source versions. `outputs/source_register.csv` records 79 local source/support artifacts and their hashes; these are not 79 papers. `outputs/README.md` explains normalization and bibliography provenance in detail.

This is a targeted, AI-assisted critical review, not an exhaustive or preregistered systematic review and not a two-human independent screening exercise. Twenty papers are not twenty independent replications. Qualitative interactional evidence, controlled manipulations, model fits, meta-analytic contrasts and detector evaluations have different inferential roles. Recommendations are candidate measurements rather than validated diagnostic rules. The proposed public-display target must not be replaced by private mind-wandering reports or by circular labels defined from the same predictors.

Nineteen references have established DOIs. R08 uses its original institutional proceedings permalink; no DOI was invented. Some full texts are author versions or complete web texts. R09's accessible author manuscript lacks Figures 1–4; its appraisal relies on the visible body and table and does not reconstruct missing figures. These limits remain in the individual records and matrix.

## Reproduction and archive boundaries

The package includes the builders, content JSON, individual appraisals, normalized exports and audit receipts. Normalization and bibliography builders use Python's standard library; Word creation additionally uses the bundled `python-docx` runtime and the Documents skill's native-footnote helpers. The builders record the original machine's absolute runtime/helper paths; adapt those paths on another machine. Do not rerun the original drafting scripts to overwrite the reviewed individual records. Read `protocol/reproduction.md` before regenerating outputs.

Original source PDFs/HTML/text and their reading images remain in the local `sources/` archive. They, font binaries and internal document renders are excluded from the portable research ZIP. Source URLs, identifiers, read scopes and hashes are retained so the evidence can be located and checked. The ZIP contains this review's own research outputs; it is not a redistribution of the collected papers.

`outputs/final_audit_receipt.json` records the completed structural checks and the separately performed visual review of every final report page. These checks establish artifact consistency, not scientific validity or human verification. `outputs/research-package-manifest.json` lists the portable files and SHA256 hashes.
