# Pilot study presentation

Open `Pilot-Study-Presentation.pptx` for the editable deck. Slides 1–24 form an
approximately twenty-minute research talk. Slides 25–32 provide backup evidence
and answers to likely questions. Every slide has presenter notes and sources.
The deck includes seventeen native tables, six native charts and six embedded
data workbooks with source notes. It contains no participant photographs or
recorded speech.

The presentation covers motivation, IA/MMLA and AI research foundations, study
design, available data, feature extraction, two-stage and direct ML, reported
activity, feature rankings, task-dependent language, gaze and individual
influence, annotation quality, limitations and generated hypotheses. It preserves
the distinction between assigned condition and authenticated assistance use.

Source data and builders are in `research/presentation-release-2026-12-07/`.
`slide-content.json` contains evidence, source locators and speaker cues.
`author_slides.mjs` supplies editable exhibits. `create_pptx.mjs` writes the
repository file using the bundled Codex Artifact Tool runtime; override
`PILOT_RUNTIME_DEPENDENCIES` and `PILOT_PRESENTATIONS_SKILL` when necessary.
The deck's numeric evidence remains inspectable without that authoring runtime.

The 42-page report contains the complete feature inventory and detailed methods.
All results remain exploratory for seven independent participants. No untouched
external test, calibrated actual-use detector or completed psychological gaze
interpretation is available.
