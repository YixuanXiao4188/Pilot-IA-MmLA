# Pilot study presentation

Open `Pilot-Study-Presentation-20-Slides.pptx` for the current editable deck:
**20 slides total, with no backup slides**. `Pilot-Study-Presentation.pptx` is
the matching canonical copy. The current revision is planned for **four speakers
in 15–18 minutes**. Slides 2–4 connect the practical motivation and the IA/MMLA
and AI foundations to the questions answered by the results. The deck retains
editable evidence, sources and the English speaking script in native presenter
notes. It contains no participant photographs or recorded speech.

Read [`SPEAKING-SCRIPT.md`](SPEAKING-SCRIPT.md) for the separate script and timing
guidance. Speakers cover **1–6 / 7–10 / 11–14 / 15–20**, with handovers at the end
of slides 6, 10 and 14. The 15–18-minute budget includes brief figure pauses and
is a presentation plan, not a measured rehearsal result.

The presentation covers motivation, IA/MMLA and AI research foundations, study
design, available data, feature extraction, two-stage and direct ML, reported
activity, feature rankings, task-dependent language, gaze and individual
influence, annotation quality, limitations and generated hypotheses. It preserves
the distinction between assigned condition and authenticated assistance use.
The argument follows **F: measurement feasibility**, **B: behavior and
reported-activity associations**, and **M: recognition and condition prediction**.
This is an **IA-informed MMLA pilot**: detailed contextual sequence analysis is
a next step. Understanding supported answering and eventual detection of
undisclosed assistance motivate the work, while the completed comparisons target
assigned condition.

Current revision sources and build notes are in
[`research/presentation-revision-20-2026-12-07/`](../../research/presentation-revision-20-2026-12-07/README.md).
`argument-map.json` connects each slide to its question and claim limits.
`revise-four-speakers.mjs` and `build-four-speakers.mjs` implement the current
revision; `preserve-native-charts.py` retains its editable chart data. The earlier
20-slide builders and historical 32-slide source plan remain as provenance.
Their older metadata does not describe the current speaking arrangement.
Generation uses the bundled Codex Artifact Tool runtime; override
`PILOT_RUNTIME_DEPENDENCIES` and `PILOT_PRESENTATIONS_SKILL` when necessary.
The numeric evidence remains inspectable without that authoring runtime.

The 42-page report contains the complete feature inventory and detailed methods.
All results remain exploratory for seven independent participants. No untouched
external test, calibrated actual-use detector or completed psychological gaze
interpretation is available.
