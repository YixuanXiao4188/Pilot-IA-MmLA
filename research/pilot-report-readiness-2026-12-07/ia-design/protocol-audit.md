# Actual study and protocol audit

Read-only audit of all seven original InterviewPilot ZIPs, source code and supplied plan documents. Canonical participant aliases follow sorted participant UUIDs, matching existing analyses. The machine-readable receipt is [protocol-evidence.json](protocol-evidence.json), with exact ZIP/member paths, SHA-256 of each session/events member, counters and response timelines. [annotation-timing.csv](annotation-timing.csv) is the per-answer chronology; [protocol_audit_compute.py](protocol_audit_compute.py) reproduces this audit without changing originals.

## What IA means here

The repository README does not formally expand IA. The supplied Plan-Pack explicitly titles `Evidence/foundational-interaction-analysis.md` “Foundational interaction-analysis evidence”; its Heller/Nielsen route and other memos discuss IA-informed configurations. For this audit, IA is operationally interpreted as **Interaction Analysis**, consistent with that literature route. An independent formal protocol definition of the acronym was not found. It should not be relabeled introspection without author evidence.

## Actual design, not an assumed randomized experiment

```mermaid
flowchart LR
 A[Seven local study sessions] --> B[Researcher assigned: 3 assisted / 4 unassisted]
 B --> C[Device check and practice]
 C --> D[12 fixed-order interview answers]
 D --> E[Replay / interval self-annotation UI after each answer]
 E --> D
 D --> F[Final supplied-text reading/paraphrase task]
 F --> G[Coverage review and export]
```

All seven original `session.json` records say `assignment.source = researcherAssigned`, contain one condition per participant, use the identical `pilot-interview-1` bank snapshot, and finish at `stage = complete`. Thus this corpus is a **researcher-assigned, between-participant, self-guided mock-interview pilot**, not an evidenced randomized or crossover trial. The app supports saved independent 50/50 draws, but none of these seven exports uses that mechanism. Whether researchers randomized assignments externally is not documented in these exports.

All participants received case-01/02/03 → fermi-01/02/03 → logic-01/02/03 → behavioral-01/02/03. All 21 behavioral answers have `followUpShown=true`. Each participant has one practice, twelve interview and one reading response; seven additional device-test videos yield 105 MOVs overall. There is no condition switching or shuffled order in these sessions. Intended Easy/Medium/Hard values are provisional item metadata; difficulty is inseparable from item and within-section order here.

Sources: [README.md:61](../../../README.md#assignment-before-equipment-checks), `protocol/participant-bank-notes.md:3–15`, `Sources/StudyCore/Assignment.swift:106–140`, `Sources/InterviewPilot/StudyModel.swift:150–179,452–480`, original ZIP members cited in receipt. Researcher-provided reference answers are explicitly unverified and are not a validated scoring rubric (`protocol/researcher-supplied-interview.md:3,33`).

## Recorded tasks and conditions

The prompt stays hidden until recording starts and remains visible during answering; participants may request synthesized prompt/follow-up speech. Both conditions permit writing notes. Assisted instructions specify Cluely's free plan as the only external assistance, a fresh Cluely session before practice/interview answers, and stopping it before replay and final reading. Unassisted instructions exclude outside assistance. These are instructions and participant confirmations, not automatically verified actual use.

The final reading task asks participants to consult a short community-library booking passage and explain its rules in their own words. It offers a useful within-person reference episode but is not a pure reading ground truth, eye calibration or guaranteed example of AI-reading behavior. Practice and reading remain outside main interview training.

Source: `Sources/InterviewPilot/Resources/questions.json`; `InterviewPilotApp.swift:245–280`; `StudyModel.swift:313–323`. There are 39 logged “started for answer” confirmations across the three assisted participants, matching 13 practice/interview answers each. No Cluely suggestion history, screen recording, exact gaze target or objective suggestion-consultation event is captured.

## Annotation design and observed deviations

The editor supplies six substantive categories: Taking in information, Remembering information, Working out an answer, Choosing wording, Following existing wording, and Mixed/concurrent activity; plus Cannot remember and custom wording. Different labels may overlap. Selections have a ten-second maximum; the overall target is ≥80% union coverage of main interview footage, including pauses. An explicit uncertainty interval counts as reviewed coverage but not substantive labeling. Completion does not require ≥80% per clip. The current app includes the entire question clip in its coverage denominator, including prompt-playback time.

Source: `Sources/InterviewPilot/AnnotationEditor.swift:9–17,37–53`; `Sources/StudyCore/Annotation.swift:48–85,116–134,185–250`; `README.md:93–104`. These are retrospective accounts, not independently coded observable-state ground truth or inter-rater agreement evidence.

Original-session statistics: 84 main answers contain **827 retained intervals**, covering 7,356.46 of 7,637.92 session-recorded seconds (96.31% overall union; substantive union 7,333.16 s; uncertainty-only union 23.30 s). Participant coverage ranges **83.24%–100%**. These durations use saved session recording durations; they are not a substitute for audited media-PTS durations used in feature analysis. **678/827 intervals (81.98%) last ≥9.9 seconds**, close to the UI maximum. Apparent dwell lengths/transition timing may therefore partly reflect editor operation, not natural behavioral boundaries.

| Alias | Condition | First-ever annotation delay, median (range) | Initial zero-coverage review completions / 12 |
|---|---|---:|---:|
| P01 | unassisted | 6 s (4–28 s) | 0 |
| P02 | assisted | 12 s (9–56 s) | 0 |
| P03 | unassisted | 6 s (3–9 s) | 0 |
| P04 | assisted | 19 s (10–59 s) | 0 |
| P05 | assisted | 253,895.5 s (1,463–285,194 s) | 12 |
| P06 | unassisted | 6.5 s (3–51 s) | 0 |
| P07 | unassisted; development participant | 976 s (828–1,023 s; 11 answers with an add event) | 12 |

The intended immediate annotation procedure was therefore not followed uniformly. P05 initially advanced through all twelve answers with zero coverage and later annotated, sometimes days afterward. P07 initially skipped all twelve reviews and later annotated eleven answers. P05 case-01 ended `2026-12-01T00:26:36Z`, first empty review completed `00:27:53Z`, and first-ever annotation was added `00:50:59Z`; the earliest *currently retained* annotation there is later still. P05 case-02 ended `2026-12-01T00:29:46Z` and first annotation was added `2026-12-03T22:57:22Z`. P07 case-01 ended `2026-12-02T21:07:56Z`, empty review completed `21:07:58Z`, and first annotation was added `21:24:12Z`.

These are app/device wall-clock timestamps with second precision, not independently calibrated clocks. A delay is elapsed time, **not continuous active annotation time**. `createdAt` in the retained annotation set differs from first-ever `annotation_added` when annotations are deleted/replaced. `review_completed` can be an empty UI transition. The supplied compute script preserves both timing definitions and exact event evidence. User identity at the keyboard is not independently verified by these logs.

## Concrete qualitative material already present

Two assisted participants supplied custom labels distinguishing kinds of assistance appropriation. P02 has 21 main-answer intervals describing variants of using Cluely's structure while working out or wording the answer personally (204.22 s of summed per-label exposure), plus one “irrelevant” and one “done” interval. P05 has six “paraphrasing ai answer” intervals (51.86 s) and two “Prompting” intervals (10 s). These are participant-reported accounts rather than independently verified AI events. They can motivate episode sampling and a qualitative account of adaptation, prompting and rewording, followed by video/transcript inspection and disconfirming cases. Do not silently merge the distinct custom wordings or use them as automatic predictors.

Codebook use is heterogeneous: Remembering appears in only three participants' main-answer annotations, all unassisted; Following appears strongly in one unassisted participant and in all three assisted participants, but is absent in two other unassisted participants. Mixed is abundant for P03/P06 and absent or uncommon elsewhere. These patterns support a finding about **reporting/label-use variability**; they do not establish cognitive differences between conditions.

## Additional source of prompt contamination

Exact main-bank prompt/follow-up texts were requested as synthesized speech 32 times: P01=1, P02=16, P03=0, P04=0, P05=15, P06=0, P07=0. Thus 31/32 such requests occur in two assisted participants' logs. Requests do not prove successful playback or exact audio span; nevertheless full-clip acoustic/transcript aggregates may include condition-imbalanced app speech. The full1487/selected1410 distinction should remain explicit, and prompt-aware sensitivity is scientifically relevant. This is a possible confound, not a demonstrated sole explanation of model results.

## Available analyses versus missing facts

Already feasible: annotation-lag and coverage audit; per-participant/condition/task label-duration profiles with overlap and uncertainty; editor-boundary effects; custom assistance-account episode sampling; source-backed comparison of task episodes and within-person reading reference; qualitative analysis of observable multimodal configurations and disconfirming instances; prompt-exclusion sensitivity.

Available data are video/audio, bank/assignment snapshot, final interval labels and their creation times, event/edit history, and derived ASR/measurement tracks. Supplied exports contain no prior-knowledge questionnaire, demographics, graded answer-quality scores or validated rubric, independent researcher coding, Cluely output text/history, screen recording, screen layout/calibration or objective actual-use timestamps. Recruitment, externally randomized allocation (if any), ethical/consent documentation and hardware/layout standardization require separate study records; do not invent them from app functionality. Source `session.json` schemas and the ZIP member inventory substantiate this inventory.

## Defensible contribution

This corpus supports a reproducible **collection/measurement and annotation-feasibility pilot**, an audit showing why reported modes are not interchangeable with observed interactional displays, and cautious hypotheses about assistance appropriation. It also supports exploratory assigned-condition prediction benchmarks. It does not yet support a validated thought-state detector, causal assistance effects, exact consultation detection, a randomized-trial claim, a reliable question-difficulty effect, or an independent IA coding-agreement claim.

## Reading capture chronology: distinct from annotation delay

[reading-capture-timing.json](reading-capture-timing.json), reproduced by [reading_capture_audit.py](reading_capture_audit.py), uses original response `startedAt` plus recording-finished events—not annotation dates. The gap from final interview ending to reading starting is P01–P07: **30, 96, 60, 40, 22, 32, 11 seconds**. The maximum first-interview-to-reading-end capture span is 2,747 seconds (45m47s, P02, crossing midnight).

In particular P05's final interview ended `2026-12-01T00:48:53Z`, reading began `00:49:15Z` and ended `00:49:50Z`; all capture occurred within a 24m19s span beginning `00:25:31Z`. Reading was **not recorded days later**; that delay applies to much of the annotation. Temporal proximity does not establish unchanged physical camera geometry or neutral/identical gaze. Subtracting reading from interview is a within-person **task contrast**, not validated gaze calibration or removal of participant confounding.
