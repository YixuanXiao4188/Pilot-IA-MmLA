# Current presentation revision: 20 slides

The current revision presents **20 slides total, with no backups**, planned for
**four speakers in 15–18 minutes**. Slides 2–4 connect motivation and prior work
to the feasibility, behavior and modeling questions that the findings answer.
It changes the deck and speaking script, not the research data, feature
measurements or ML results. All outcomes remain exploratory for seven independent
participants and target assigned condition rather than authenticated use.

## Deliverables

- [Preferred editable deck](../../deliverables/pilot-presentation-2026-12-07/Pilot-Study-Presentation-20-Slides.pptx).
- [Matching canonical copy](../../deliverables/pilot-presentation-2026-12-07/Pilot-Study-Presentation.pptx).
- [English speaking script](../../deliverables/pilot-presentation-2026-12-07/SPEAKING-SCRIPT.md): the exact spoken paragraphs and handovers also form the entire presenter-notes body on each slide.

## Speakers and argument

| Speaker | Slides | Responsibility | Planned time with pauses |
| --- | --- | --- | --- |
| Person 1 | 1–6 | Motivation, IA/MMLA foundations, questions and study design | 4–4.5 min |
| Person 2 | 7–10 | Extraction feasibility, model approach and reported activity | 3–3.5 min |
| Person 3 | 11–14 | Feature associations, task/gaze context and mode recognition | 4–4.5 min |
| Person 4 | 15–20 | Condition prediction, sparsity, reference quality and conclusions | 4–5 min |

Handovers occur at the end of slides 6, 10 and 14. The separate script contains
twenty slide headings and the spoken paragraphs only; headings are navigation
and are not spoken. Presenter notes contain those exact paragraphs and handovers
only, without guide headings, Notes/Sources sections, references or reminders.
Speaker assignment and timing remain on the slides and in this documentation,
outside the script and presenter notes. Source citations remain in visible slide
footers, the full report and reference ledgers. The 15–18-minute budget is a plan,
not a measured rehearsal result.

`argument-map.json` links every slide's evidence and claim boundary to:

- **F. Feasibility:** which measurements are available under explicit quality rules?
- **B. Behavior:** which reports and behavioral measures differ across assigned groups?
- **M. Modeling:** can compact models recognize reported modes and predict held-out condition?

This is an **IA-informed MMLA pilot**. Heller and Nielsen guide interpretation,
while detailed synchronized sequence analysis remains unfinished. Understanding
externally supported answering and eventual detection of undisclosed assistance
provide the long-term motivation. The current target is assigned condition;
suggestion exposure, reading and actual uptake were not authenticated.

## Outline

| Slides | Focus |
| --- | --- |
| 1 | AI assistance in mock interviews |
| 2 | Practical motivation and the academic research question |
| 3 | IA foundations: Heller's thinking displays and Nielsen's coordination of talk and notes |
| 4 | MMLA/EZ-MMLA, cognitive offloading and task-dependent AI-assisted work |
| 5–8 | Research relationships, seven-person design, extraction coverage and the two ML routes |
| 9–10 | Reported wording/working-out contrasts and the unassisted following-wording counterexample |
| 11–13 | Feature ranking, task-dependent conditional language and contextual limits of the gaze contrast |
| 14–16 | Mode-recognition limitations, person-level condition outcomes and sparse-feature sensitivity |
| 17 | Annotation coverage, interval cap and delayed review |
| 18 | Observed findings and explanations to test |
| 19–20 | Limitations, source validation and a prospective new-cohort test |

## Current four-speaker build

`revise-four-speakers.mjs` updates the argument, speaking arrangement and native
presenter notes. `build-four-speakers.mjs` exports and validates the PowerPoint.
`preserve-native-charts.py` restores unchanged native charts and their embedded
workbooks from the source deck. Runtime/skill paths can be configured with
`PILOT_RUNTIME_DEPENDENCIES` and `PILOT_PRESENTATIONS_SKILL`.

Restore the verified earlier 20-slide input from commit `320d745` for a fresh
build, keeping it separate from the current deck:

```sh
mkdir -p .local-data/presentation-four-speakers
git show 320d745:deliverables/pilot-presentation-2026-12-07/Pilot-Study-Presentation-20-Slides.pptx > .local-data/presentation-four-speakers/source-20.pptx
PILOT_PPTX_NAME=Pilot-Study-Presentation-Four-Speakers-Rebuilt.pptx node research/presentation-revision-20-2026-12-07/build-four-speakers.mjs
```

Choose a new output filename for each build because finalization deliberately
refuses to overwrite an existing output or validation receipt. The source deck
above is the earlier 20-slide revision, not the current four-speaker output.

Apply the current script-only presenter-notes step to a newly built file:

```sh
node research/presentation-revision-20-2026-12-07/update-script-only-notes.mjs deliverables/pilot-presentation-2026-12-07/Pilot-Study-Presentation-Four-Speakers-Rebuilt.pptx deliverables/pilot-presentation-2026-12-07/Pilot-Study-Presentation-Four-Speakers-Rebuilt-Script-Only.pptx
```

This step authors the exact spoken paragraphs from `SPEAKING-SCRIPT.md` and uses
`retain-script-only-notes.py` to retain only the new notes XML. Its checks require
exact script agreement and byte-identical non-note package parts, preserving
visible slides, native charts and embedded workbooks. The released Google Slides
and PowerPoint versions use this script-only notes policy. Historical builders
and receipts may describe earlier notes that also carried guidance or sources.

## Earlier revision provenance

`motivation-background.json` records the earlier opening's claims and citations.
`revise20.mjs` defines the earlier 20-slide titles, ordering, exhibits and notes.
`chart_sources20.py` preserves editable chart data and source notes.
`build20.mjs` preserves the earlier 32-to-20-slide export and validation workflow.
It is historical provenance rather than the current four-speaker build command.

That earlier revision reused the 32-slide deck as a build input. Its local build
keeps that input at `.local-data/presentation-20-build/original-32.pptx`; it is
separate from the current 20-slide deliverable. Building that earlier revision on a fresh
machine therefore requires restoring that original input or recreating it with
the earlier authoring workflow. The current 20-slide canonical copy cannot serve
as the required 32-slide input. Earlier source data and builders remain in
`research/presentation-release-2026-12-07/` for provenance, with their historical
slide-count metadata intact.

Restore the historical input from the verified initial publication commit before
rebuilding from a fresh checkout:

```sh
mkdir -p .local-data/presentation-20-build
git show c150bc04006dfd299a170e7bcb0dc5b46e7e0c9e:deliverables/pilot-presentation-2026-12-07/Pilot-Study-Presentation.pptx > .local-data/presentation-20-build/original-32.pptx
PILOT_PPTX_NAME=Pilot-Study-Presentation-Rebuilt.pptx node research/presentation-revision-20-2026-12-07/build20.mjs
```

Choose a new output filename for each build. Finalization deliberately refuses
to overwrite an existing deliverable or its validation receipt. Unchanged native
chart parts and embedded workbooks are retained from the historical input;
the final package is checked again after restoration.

The full 42-page report remains the detailed reference for methods, all 79
declared fields, missing information and interpretive limits. The compact talk
does not add new significance tests, model fits or confirmed psychological
explanations.
