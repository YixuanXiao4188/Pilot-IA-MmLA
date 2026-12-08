# Research and results index

Evidence cutoff: 7 December 2026. All findings concern seven independent people
and assigned condition. Historical packages remain available for provenance and
must not be substituted for the latest cohort report.

## Report and talk

- [Full academic report](deliverables/pilot-report-2026-12-07/AI-Assistance-Mock-Interview-Pilot-Report.docx).
- [Current online presentation, Google Slides](https://docs.google.com/presentation/d/1tRr_xpWn24j1PsNWF_5CIHJBB08hyJuqoMea5nKFSS4/edit?usp=drivesdk), the native online version of the 20-slide, four-speaker talk.
- [Editable PowerPoint source](deliverables/pilot-presentation-2026-12-07/Pilot-Study-Presentation-20-Slides.pptx), **20 slides total with no backups**, planned for **four speakers in 15–18 minutes**. Slides 2–4 connect motivation and the IA/MMLA and AI foundations to explicit feasibility, behavior and modeling questions. `Pilot-Study-Presentation.pptx` is the matching canonical copy.
- [English speaking script](deliverables/pilot-presentation-2026-12-07/SPEAKING-SCRIPT.md): presenter notes contain exactly its spoken paragraphs and handovers, without guide headings, source/reference blocks or reminders. Speaker ranges are **1–6, 7–10, 11–14 and 15–20**, with handovers after 6, 10 and 14. Timing and allocation remain on the slides and in documentation; source citations remain in visible slide footers, the report and reference ledgers.
- [Manuscript text](research/pilot-report-2026-12-07/manuscript.md), source manifests and reproducible document/figure builders in the same directory.
- [Current presentation revision](research/presentation-revision-20-2026-12-07/README.md): the motivation-to-findings argument map, four-speaker revision builders, source-preserving chart restoration and earlier 20-slide provenance. The [earlier presentation source data](research/presentation-release-2026-12-07/slide-content.json) retains the historical 32-slide plan; its counts describe that history, not the current talk. Presentation generation uses the bundled Codex Artifact Tool runtime; the numeric evidence itself does not depend on that runtime.

The current talk asks **F: which measurements are available under quality rules?**,
**B: which reports and behaviors differ across assigned groups?**, and **M: can
compact models recognize reports and predict held-out participants' condition?**
It is IA-informed, with contextual sequence analysis still to complete. Eventual
actual-use detection is the long-term motivation; assigned condition is the
current inferential target.

## Evidence and analyses

| Package | Contents |
| --- | --- |
| [Critical feature review](research/feature-evidence-review-2026-12-06/README.md) | Twenty paper appraisals, eighteen feature families, bibliography and source-reading records |
| [Offline extraction and ML](analysis/README.md) | Implementation, feature registry, quality/observability rules, tests and dependency locks |
| [Seven-person review](deliverables/cohort-seven-person-2026-12-07-reviewed/README-ZH.md) | Original packaged cohort results and implementation snapshots |
| [Direct feature analysis](deliverables/direct-feature-assistance-2026-12-07/README-ZH.md) | All fields, person summaries, one-feature models, token normalization and search-aware permutations |
| [Readable feature comparison](deliverables/readable-feature-comparison-2026-12-07/README-ZH.md) | Intuitive units and full feature inventory |
| [Sparse direct models](deliverables/sparse-direct-assistance-2026-12-07/README-ZH.md) | Within-fold feature selection, nested tuning and source-scope sensitivity |
| [Relatedness and mode insights](research/feature-relatedness-2026-12-07/RELATEDNESS-AND-INSIGHTS.md) | Eighteen-feature ranking, six reported-mode profiles, redundancy and representation errors |
| [Academic readiness examination](research/pilot-report-readiness-2026-12-07/PILOT-REPORT-READINESS.md) | Actual protocol, annotation timing, measurement provenance, task/gaze diagnostics and claim limits |
| [Numeric/model snapshot](reproducibility/cohort-seven-person-2026-12-07/README.md) | Alias-remapped saved features, targets, parameters, policies and held-out predictions |

## Reproduction and scope

Use `analysis/pyproject.toml` and the macOS lock files to prepare the analysis
environment. Run `.local-data/ml-env/bin/python -m pytest analysis/tests -q`
for the existing operational checks. The release check passed 488 tests and
154 subtests. This validates implementation contracts, not participant-event
accuracy or reliable assistance detection.

The [publication scope](research/presentation-release-2026-12-07/PUBLICATION-SCOPE.md)
defines the release boundary. `PUBLICATION-MANIFEST.json` in the published tree
records source and publication hashes. Numeric publication copies support
inspection of saved analyses; re-extraction, source event review and authenticated
assistance-use validation require separately authorized local inputs. Raw media,
transcripts, private archives, downloaded full texts, environments and pretrained
weights remain outside Git history. Source links, dependency declarations and
installation scripts preserve how to obtain appropriate inputs.
