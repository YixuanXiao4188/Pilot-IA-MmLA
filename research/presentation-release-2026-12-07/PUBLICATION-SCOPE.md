# Scope of the GitHub study snapshot

The GitHub update preserves the completed implementation, analysis and report
work through a source-preserving publication copy. It does **not** mean that
every byte of the research machine has been uploaded.

## Included work

- Participant application, tests, packaging tools and the already-reviewed app kits.
- Feature extraction and ML implementation, tests, dependency declarations and
  analysis builders, including historical implementation snapshots.
- Original literature appraisals, bibliographies, source links and review records.
- Completed research narratives, aggregate tables, feature comparisons, model
  evaluations and independent arithmetic/method checks.
- The 42-page report and the presentation source/export when available.
- Reviewed plots from the report, feature-ranking/report-mode analysis and
  task/gaze context diagnostics.
- A portable numeric/model snapshot under
  `reproducibility/cohort-seven-person-2026-12-07/`: feature tables/windows,
  report targets, held-out mode/condition predictions, fitted model parameters,
  policies and frozen model code.

## Changes to publication copies

Seven original participant identifiers and their original local directory codes
use aliases P01–P07. Private archive/member locators and local home paths are
omitted or remapped. Raw transcript/event wording and nearby word context are
removed from structured records. Numeric feature values, probabilities, labels,
coefficients and event/window times remain available.

Implementation code keeps its original executable logic and installed-helper
paths. The narrowly identified cohort provenance constants and matching test
assertions use P01–P07 to agree with the published numeric inputs. The private
collection queue orchestrator and its historical copies require callers to
provide local input prefixes explicitly and use the current user's Downloads
directory. No participant-to-export registry is bundled. These publication-copy
changes are recorded as a distinct transformation; the canonical code is intact.
Some document/presentation builders still refer to the original installed Codex
helper locations, so their dependencies and paths must be configured on a new
machine rather than interpreted as a fully self-contained environment.

No original recording, data export, extraction output or model manifest is
overwritten. The publication builder checks the protected canonical extraction
and model manifest hashes before and after generation. The original manifest
hashes remain valid for the originals. Because published copies are remapped,
their byte hashes may differ. `PUBLICATION-MANIFEST.json` records both the
canonical source hash and the actual published hash for every included source.
Legacy hashes inside historical audit records describe the canonical source,
not a new audit of changed publication bytes.

## Retained locally

Raw participant videos/audio and original study ZIPs, private source/identity
locators, raw transcript/event streams, visual contact sheets and unreviewed
participant images stay local. Virtual environments, package/model caches and
third-party tool checkouts are installation inputs rather than authored study
work. Downloaded paper full texts/source extracts and bundled fonts are omitted
without a verified redistribution license; citations and source links remain.
Disposable intermediate document/slide renders and packaging archives are also
omitted. Reviewed participant app-kit ZIPs remain the established exception.

The generated publication manifest and local build receipt give exact excluded
file counts and apparent byte totals by category. The private-input bucket
counts retained originals, including the originals from which the separate
portable numeric/model copies were produced. It should not be interpreted as
the amount of completed analysis lost from the release.

## Interpretation and reproducibility

Aliasing and context removal reduce direct disclosure, but do not prove formal
anonymity. The report still concerns seven participants and assigned assistance
conditions. It preserves the limits of the exploratory analyses, missing
administrative/ethics records and uncompleted measurement validation.

The portable snapshot supports inspection of saved numeric inputs, targets,
parameters and out-of-participant predictions. Re-extracting measurements or
reviewing candidate events requires authorized local recordings and installed
dependencies. Actual source speech, physical gaze targets and assistance uptake
cannot be reconstructed from the publication snapshot.

Run `python3 scripts/build-github-study-snapshot.py` from the original workspace
to build `.local-data/github-publication-tree/`. The builder does not stage,
commit, push, change repository access or upload anything itself.
