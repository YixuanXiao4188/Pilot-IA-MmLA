# Current presentation revision: 20 slides

This revision condenses the presentation to **20 slides total, with no backups**.
Slides 2–4 foreground motivation and prior work before the study and results.
It changes the presentation, not the research data, feature measurements or ML
results. All outcomes remain exploratory for seven independent participants and
target assigned condition rather than authenticated assistance use.

## Deliverables

- [Preferred editable deck](../../deliverables/pilot-presentation-2026-12-07/Pilot-Study-Presentation-20-Slides.pptx).
- [Matching canonical copy](../../deliverables/pilot-presentation-2026-12-07/Pilot-Study-Presentation.pptx).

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

## Sources and building

`motivation-background.json` records the revised opening's claims and citations.
`revise20.mjs` defines the current titles, ordering, exhibits and speaker notes.
`chart_sources20.py` preserves editable chart data and source notes.
`build20.mjs` exports and validates the local PowerPoint using the bundled Codex
Artifact Tool runtime. Runtime/skill locations can be configured with
`PILOT_RUNTIME_DEPENDENCIES` and `PILOT_PRESENTATIONS_SKILL`.

The revision reuses the earlier 32-slide deck as a build input. The local build
keeps that input at `.local-data/presentation-20-build/original-32.pptx`; it is
separate from the current 20-slide deliverable. Building this revision on a fresh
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
