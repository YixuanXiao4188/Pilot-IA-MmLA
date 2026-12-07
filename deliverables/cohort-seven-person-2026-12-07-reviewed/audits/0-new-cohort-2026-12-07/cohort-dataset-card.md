# Seven-participant cohort dataset card

Prepared UTC: `2026-12-07T11:50:46.774441+00:00`. This document uses export metadata and inspected implementation policies. No model metrics were read to prepare it. The local timestamp is an audit record, not an externally registered preregistration.

## Cohort and independent sample

Seven distinct export participant UUIDs have recorded researcher assignments: **4 unassisted (0), 3 assisted (1)**. The independent evaluation unit is the participant, **n = 7**. There are **105 camera media sources**: 84 interview answers, 7 practice responses, 7 reading tasks and 7 unreferenced device checks. Each participant completed the same 12 interview questions.

Interview response duration totals **7637.91878 seconds = 127.299 minutes** (approximately 127.3 minutes). The 84 recordings and future five-second windows are repeated observations within people, not 84 independent participants. Unique UUIDs do not alone establish distinct biological people.

| UUID prefix | Recorded condition | Analysis role | Interview recordings | Interview seconds | Interview report events | Substantive-known union seconds (%) | Uncertain-only seconds | Unreported seconds |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `P02` | assisted | new participant | 12 | 1202.380 | 128 | 1202.062 (99.97%) | 0.000 | 0.318 |
| `P04` | assisted | new participant | 12 | 874.758 | 97 | 864.804 (98.86%) | 0.000 | 9.954 |
| `P05` | assisted | new participant | 12 | 1121.988 | 126 | 1116.557 (99.52%) | 0.000 | 5.431 |
| `P01` | unassisted | new participant | 12 | 1296.008 | 137 | 1296.008 (100.00%) | 0.000 | 0.000 |
| `P03` | unassisted | new participant | 12 | 1290.871 | 152 | 1280.171 (99.17%) | 0.000 | 10.700 |
| `P06` | unassisted | new participant | 12 | 1006.899 | 113 | 870.160 (86.42%) | 23.303 | 113.436 |
| `P07` | unassisted | development participant | 12 | 845.015 | 74 | 703.399 (83.24%) | 0.000 | 141.616 |

There are 827 interview report events, including the three explicitly uncertain events in `P06`. Event durations overlap: total substantive-known exposure is the interval union, **7333.161s**; uncertain-only exposure is **23.303s**; unreported exposure is **281.455s**. Overlapping labels remain simultaneous. Unknown and uncertain-only time is not a negative label.

## Report references and class support

The source annotation protocol is `quotes-10s-union80-v1`; manifests use `interview-pilot-export-v1`, session schema 1. All observed condition assignments are recorded as `researcherAssigned`. These are retrospective participant reports of activity, not independent measurements of private mental states or verified actual assistance use.

| Protocol report label | Interview report events | Participants reporting label | Unassisted participants | Assisted participants |
|---|---:|---:|---:|---:|
| taking-in | 139 | 7 | 4 | 3 |
| remembering | 40 | 3 | 3 | 0 |
| working-out | 170 | 7 | 4 | 3 |
| wording | 143 | 7 | 4 | 3 |
| following | 221 | 5 | 2 | 3 |
| mixed | 80 | 5 | 2 | 3 |

`remembering` is reported by three unassisted participants and no assisted participant. This association is vulnerable to reporting, task and condition confounding; it is not evidence that assistance removes remembering. `following` occurs in both assignment groups.

Seven distinct custom labels account for 31 interview report events across two assisted participants. Each custom label occurs in only one person. They remain source references and optional Stage 1 diagnostic targets; they never determine condition, select predictors or enter Stage 2's six protocol probability channels. A custom target can appear in multiple recordings from its one owner and still fail person generalization; retain its unsupported owner-held-out fold explicitly.

## Capture and scope limits

The source exports contain camera recordings and session/events/manifest metadata. No calibrated eye tracker, text-to-screen gaze registration, verified material-activity reference or pupillometry is established by these files. Head pose, model gaze, speech timing and draft lexical cues are measured descriptors or engineering proxies. They do not establish actual reading, planning, hidden cognition, physical contact or tool use.

Whole-source five-second windows include prompts and other audible voices; speaker identity is not independently established. Practice, reading and device-check sources are retained for provenance/inference, excluded from interview model fitting. Residual clip tails shorter than five seconds remain explicitly outside the modeled grid.

`P07` was used for measurement fixes and initial feature availability selection. It is a development participant. The **six newly supplied participants are the primary held-out evaluation subset**; all-seven LOPO results are descriptive and must be accompanied by the new-six summary. No person-level accuracy has yet been established by this card.

## Data integrity and reproducibility

Inventory: [inventory.json](inventory.json), SHA256 `3fa137b89147ca47c0dd6d4db52cbffeb94fa15079ae4c0a9b72bbc92ae5739a`. Metadata reads found no repeated participant UUID, reused private participant code, cross-participant declared media SHA, missing main question or invalid annotation. Codes/names are not reproduced in this card.

Metadata inventory media hashes/durations are source declarations. The raw runner performs streaming file hashes and decoded-media checks separately; model execution and per-field qualification are audited by [verify_combined.py](verify_combined.py). Completed source/frame/seal/coverage counts belong to the final QA receipt, not this pre-metrics card. No extraction or model outcome is inferred from metadata completeness.
