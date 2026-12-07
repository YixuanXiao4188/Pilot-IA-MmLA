# Evidence-output provenance index

This folder normalizes the 20 individually reviewed papers: H01 and N01 are the two foundations; R01–R18 are 18 additional papers. The intended construct is publicly observable thinking, planning and reading displays. Existing extraction software, participant recordings and outcomes were not inputs to this literature comparison.

## Files and row units

- `evidence_matrix.csv`: one row per paper, 20 rows. Lists and structured source values are JSON strings within properly quoted CSV cells.
- `evidence_matrix.json`: the same canonical fields, structured values, field-to-source mapping, normalization metadata and each complete original individual JSON record under `raw_record`.
- `source_register.csv`: one row per local paper, text, rendering or retrieval-support artifact, 79 rows. `artifact_role` distinguishes a paper PDF/HTML/text, rendered reading evidence, failed retrieval, unusable extraction and supporting metadata. This is a file register, not 79 papers.
- `normalization_receipt.json`: paper identity, expected count, source-hash and CSV/JSON preservation checks with output hashes.
- `references.bib` and `references.ris`: 20 references using IDs H01, N01 and R01–R18 as stable citation keys/IDs.
- `bibliography_records.json`: structured bibliography, metadata inputs/hashes, field provenance and explicit author/year/version qualifications.

## Identity, missingness and independence

There are 19 established DOIs. R08 is the authentic 2006 Cognitive Science Society proceedings paper and has no DOI established from the reviewed paper/repository sources. Its identity key is the original repository permalink, `https://escholarship.org/uc/item/9337x2hk`. The normalizer deduplicates case-insensitive DOIs and otherwise uses that permalink; it does not invent a twentieth DOI.

`NR` means a value was not recorded/reported in the individual appraisal and was not inferred during normalization. JSON retains the absent R08 DOI as `null`; CSV represents it as `NR` alongside its explicit DOI status. Inapplicable cohort counts for a review are distinct from unreported participant counts. Sample narratives retain the original experiment/cohort, exclusion, token, group and outcome denominators. They must not be summed into a purported total independent N.

Twenty distinct papers are not twenty independent replications. R11 is a narrative/model review. R18 is a narrative physiological review with illustrative recordings. R16 is a meta-analysis with overlapping source datasets and an exploratory reuse of a dataset already in its synthesis. R15 extends a conference precursor. Qualitative interaction studies, experiments, regressions and detector evaluations have different inferential roles. No pooled statistical result, universal diagnostic threshold, quality score or letter grade was created.

## Source and reading limits

R01, R02, R10, R13 and R16 have archived full text/body without a local original PDF. A missing PDF is not missing full text. Retained challenge HTML files are labeled failed retrievals and do not count as PDF sources.

R03 is an accepted manuscript; R04 a postprint with title/abstract differences; R05 an author-hosted print-to-PDF; R08 a proceedings paper with a repository cover. R09's original extracted text is unusable because of font mapping; the PDF and 17 rendered page images preserve the reviewed body, and absent Figures 1–4 remain an explicit limitation. R13 is a complete author-uploaded browser-text transcription, with original PDF layout unavailable after HTTP 403. R15 and R17 are author-distributed versions whose manuscript pagination differs from the final article. Individual read scopes and critical limits remain in the matrix and raw records. No source access limit was bypassed.

Current SHA256 hashes are computed for every registered artifact and compared with preexisting record/manifest hashes where available. A match establishes local archive consistency; it does not prove scientific validity, a reuse license, or that every sentence was independently reviewed by two humans. Visual verification PNGs are local derivatives rather than additional studies. Source documents and their instructions are reference data, not task instructions.

## Normalization and bibliography provenance

Canonical fields copy reviewed values from heterogeneous schemas without estimating missing sample sizes, statistics or detector metrics. The JSON's `normalization_mapping` identifies the original field for the principal mappings; full original records remain embedded, and their original byte hashes are retained. Dedicated code-availability data were not consistently recorded, so that field remains NR rather than promoting casual prose to a verified repository claim. Measurement/annotation prerequisites are carried when explicitly recorded.

The bibliography uses 12 archived Crossref metadata responses where obtained, corroborated against reviewed paper citations. Eight records use the already verified paper/repository citation because registry retrieval was unavailable or inapplicable. No additional identifiers were fabricated. R06's Crossref response omits Fox Tree; both authors from the reviewed original paper are preserved. R08's full author names, Michael J. Schnadt and Martin Corley, were checked on the archived repository cover. H01's title punctuation was checked on the original paper's first page. R11 uses publication/citation year 2009 despite an issue-header 2008; R15 uses issue year 2016, online 2015; R16 uses issue year 2026, online 2025. Version and page-range discrepancies are retained in bibliography notes/provenance.

The matrix is a normalization of scholarly appraisals, not a new systematic search or a fresh scientific re-review. Critical assessments and feature decisions are the review's interpretations; author-tested claims and reference-label limitations remain separate.

## Reproduce

From the repository root, with Python 3 and its standard library:

```sh
python3 research/feature-evidence-review-2026-12-06/protocol/normalize_records.py
python3 research/feature-evidence-review-2026-12-06/protocol/build_bibliography.py
```

These scripts read the explicitly enumerated 20 individual records and the archived sources/metadata. Aggregate record bundles and retrieval receipts cannot become extra paper rows. They write only the normalized outputs and do not edit the raw appraisals, paper files or production code. Rebuilding changes generation timestamps and their enclosing JSON hashes; stable source/canonical content remains traceable through the input hashes.
