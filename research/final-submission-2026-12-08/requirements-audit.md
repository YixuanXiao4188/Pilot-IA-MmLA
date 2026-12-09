# Final-submission requirements audit

Prepared 8 December 2026 from the existing audited project materials. This map
identifies what the short paper must contain; it does not certify its eventual
page count, author line, external access or final rendering.

## Current integration status

The final PDF and editable Word document are complete: five Letter pages,
including fourteen references and two native tables. All five pages were
visually reviewed; final file hashes match the reviewed render. The evidence
review resolved its two wording findings and found no numerical mismatches.
A portable code/example ZIP passes its manifest/CRC checks, an extracted demo
comparison and 39 relevant tests; its repeated build produces identical bytes.

The Drive submission folder contains seven files. Metadata readback verifies
faculty reader permission on every file, using
`marcelo.worsley@u.northwestern.edu`. **The folder itself remains unshared.**
The connector cannot share folder URLs, and Chrome's saved security policy
blocks Drive. GitHub rejected read-only permission for `tiiltlab` (422); no
write access was granted as a substitute. The parent requested a final access
choice from the user. The submission is not yet confirmed accessible through
its required folder link. See `submission-access.json` and
`drive-files-verification.json` for the exact state.

## Required materials

| Requirement | Existing evidence and concrete submission action |
| --- | --- |
| Introduction, motivation and research questions | The long report sections 1 and 3 distinguish measurement feasibility, activity/behavior associations, mode recognition and assigned-condition prediction. The short paper should state these as explicit questions and make each result answer one of them. |
| Background theories and computational techniques | Long-report section 2 and the recorded literature matrix ground IA-informed interpretation, multimodal measurement, speech candidates and gaze limits. Faculty feedback requires an additional explicit explanation of why regularized logistic models, engineered fusion, participant holdout and nested selection fit this dataset. A generic reference to IA/MMLA is insufficient. |
| Data collection methods | Long-report section 4 records seven people, 3 assigned assisted/4 unassisted, twelve fixed-order questions, 84 interview responses and 127.43 media minutes. Assignment is researcher-assigned; external randomization remains undocumented. Both groups could write notes. Actual suggestion exposure/uptake was not authenticated. |
| Analysis pipeline and hypotheses | Long-report section 5 documents qualification/missingness, five-second alignment, eighteen original inputs, independent soft-occupancy sigmoid models, sequence summaries, direct/sparse models, fold-local preprocessing and participant holdout. Distinguish post hoc generated hypotheses from an unverified preregistration or advance confirmatory plan. |
| Preliminary results, including weak/negative outcomes | Long-report section 6 contains coverage, reported profiles, per-feature ordering, task/gaze diagnostics and held-out performance. Include weak mode recognition and the 1/7 direct result, rather than selecting only the 5/7 outcomes. Compare 5/7 with the 4/7 always-unassisted reference and report the class-specific errors. |
| Discussion and future work | Relate descriptive wording differences to a formulation/adaptation hypothesis; task reversal and gaze context motivate validation rather than a psychological conclusion. Specify measurement/event review, synchronized IA cases, authenticated assistance exposure, screen geometry and a frozen model tested on new people. Explain how another researcher could reuse the extraction/qualification code and the contextual checks. |
| Limitations and generalizability | Long-report section 7 supplies seven independent people, between-person allocation, fixed task order, repeated cohort inspection, missing calibrated reference data, retrospective labels and uncertain event accuracy. More windows do not increase the independent participant count. Current prediction targets assignment, not verified use. |
| Conclusion | State extraction feasibility, context-sensitive candidate associations and current recognition/validation limits. A completed sequence-level IA explanation, causal redistribution and reliable actual-use detection are not established. |
| Approximately five pages | The existing report is 42 pages and should serve as a supplement, not the primary short-paper substitute. The final short paper should be rendered and counted; targeting about five pages including references is a conservative interpretation. The user permits the supplied Canvas template or an ACM proceedings format. |
| Any code | The repository already contains `analysis/pilot_features/`, its CLI/tests, the native application and frozen model code under `reproducibility/cohort-seven-person-2026-12-07/`. Give the faculty a clear entry link and distinguish current source from historical inventories. The example includes a dependency-free `demo.py` for immediate inspection without private media or a new ML fit. |
| Example data | `final-submission/example-data/real-data-example.csv` contains real selected-response summaries from the aliased repository copies for all seven participants and eighteen original model-input features, joined to repository assigned-condition targets. All 126 numeric feature strings retain source precision. Dictionary, pinned-commit provenance and a runnable descriptive demonstration are included. No raw media, transcript context, original UUIDs or local paths are supplied. |
| Accessible folder link | The private GitHub repository rejects read-only access for `tiiltlab` (422); no write permission was substituted. All seven Drive files have verified reader permission for `marcelo.worsley@u.northwestern.edu`, but the folder itself remains unshared because Chrome blocks the required browser action and the connector does not share folders. A user access decision is pending. Availability of a link alone does not establish permission. |

## Missing or unresolved information

- **Author names and order:** not established by the exported study records.
  The parent is requesting the actual author line. Do not infer coauthors from
  repository ownership or the four-speaker division.
- **Recruitment, eligibility, demographics, compensation and allocation
  rationale:** not established by the audited exports. A short paper can
  acknowledge the corresponding limits; it should not invent a sample
  description or randomization procedure.
- **Ethics and consent documentation:** the application has permission/consent
  gates, but these do not establish an ethical-review approval/exemption,
  approved information sheet, sharing permission or retention policy. Separate
  records remain necessary for those claims.
- **Reference quality:** independent coder agreement, event precision/recall,
  calibrated gaze and answer-quality ratings remain incomplete. The lexical
  review packet exists, but empty human-verdict fields are not completed
  validation.
- **Prior-work scope:** report which claims derive from actually inspected
  papers or passages. Bibliographic metadata verification is not equivalent
  to reading a complete paper; do not transfer preprint effect sizes to a
  later journal version without checking it.
- **Actual-use ground truth and IA cases:** participant confirmations/custom
  reports do not authenticate tool exposure/uptake. The current work is
  IA-informed measurement and interpretation; detailed synchronized sequence
  analysis remains a next step.

## Example-data verification completed

- Source: aliased repository copy at commit
  `2a4d14ce0408c5289477f2d812c8bfa877ac7efc`, with individual source hashes in
  `final-submission/example-data/PROVENANCE.json`.
- Seven distinct aliases, three assigned-assisted and four unassisted rows;
  eighteen numeric feature columns, 126 cells and zero missing aggregate cells.
- Exact source numeric strings preserved; no re-extraction, model fitting,
  feature selection or significance tests performed.
- Standard-library demonstration ran successfully. Its participant-weighted
  gaze-pitch contrast is +3.6107364455501703 degrees, matching the audited
  +3.61-degree report value to floating-point precision.
- Identifier/private-path scan found no original UUIDs or machine paths in the
  example folder. Numeric zeros remain zeros. The dictionary explains why
  complete person summaries do not mean complete source-window measurements.

The example is a readable excerpt of already analyzed data, not a new external
test cohort or a replacement for the frozen evaluation records.
