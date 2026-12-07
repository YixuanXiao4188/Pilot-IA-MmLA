# IA foundations and actual pilot design readiness

This is a report-readiness examination, not a slide deck, a new confirmatory analysis, or a completed qualitative interaction analysis. Original exports and original planning documents are unchanged. The companion `ia-foundation-evidence.json` records source identity, primary DOI, reading scope and claim boundaries; `protocol-audit.md/json` supply direct archive-derived study facts.

## What IA means here and what the present study actually does

The operational interpretation supported by the project's `Evidence/foundational-interaction-analysis.md` and Heller/Nielsen lineage is **Interaction Analysis**. The top-level README does not separately expand the abbreviation; this audit does not invent a different expansion. IA concerns situated, sequentially organized publicly available conduct. The participant's retrospective replay account is a complementary first-person report, not an independent IA coder's observation and not direct access to private thought.

A defensible paper framing is: **a small, researcher-assigned feasibility pilot connecting IA-informed construct constraints, multimodal measurement and participant retrospective accounts in self-guided mock interviews, with exploratory prediction of assigned assistance condition; random allocation is not documented**. There is no current basis for calling it a validated detector of actual AI use, a study of clinical diagnosis, or an evidenced randomized test of assistance effects. External randomization by researchers is unknown; all seven exports used the researcher-assigned app path.

```mermaid
flowchart TD
 A[7 participant exports] --> B[Researcher-assigned condition]
 B --> U[4 unassisted]
 B --> C[3 assisted using instructed Cluely free plan]
 U --> E[Equipment checks and practice]
 C --> E
 E --> Q[Same 12 fixed-order prompts: case / Fermi / logic / behavioral]
 Q --> V[Camera and microphone capture]
 V --> R[Replay annotation interface]
 R --> X[Some immediate review; two participants delayed or revisited]
 X --> F[Final assigned reading task; instruction to stop assistance]
 F --> Z[Local session/events/media/annotation export]
 Z --> M[Automatic multimodal measurements with validity masks]
 Z --> S[Participant-reported intervals and optional custom wording]
 Z --> I[Possible close sequential case analysis on original video]
 M --> O[Descriptive measurement / exploratory person-held-out ML]
 S --> O
 I --> T[Contextual interpretation and counterexamples]
```

The original app supports a persisted 50/50 draw when no condition is supplied, but all seven actual archives record `researcherAssigned`. Each person has one condition; there is no crossover or counterbalancing. All share bank `pilot-interview-1`, the same task sequence and a final reading task. A displayed follow-up is evidence that the interface exposed a question, not proof that the participant answered it substantively. The source protocol allows notes in both conditions and says to stop Cluely during replay and final reading; app confirmations are participant reports, not external-tool telemetry.

## Foundations that can be cited accurately

| Source | Evidence and role in this report | Transfer boundary |
|---|---|---|
| Heller (2021), DOI [10.3389/fpsyg.2021.636671](https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2021.636671/full) | Qualitative configurations and temporal alignment of visible conduct with talk/silence. Tables 1–2 were visually checked. | Five practices are not our six replay-report labels; group interaction and recipient responses do not directly transfer to this self-guided task. |
| Nielsen (2021), DOI [10.2478/plc-2021-0007](https://sciendo.com/2/v2/download/article/10.2478/plc-2021-0007.pdf) | Directly evidenced material actions, concurrent activities, suspension and resumption. Internal PDF identity and Table 1 were checked. | Looking down does not establish reading, writing or AI consultation; no screen/tool-content reference exists here. |
| Goodwin (2000), DOI [10.1016/S0378-2166(99)00096-X](https://doi.org/10.1016/S0378-2166(99)00096-X) | Language, body, material surroundings and sequential placement jointly provide interpretive resources. | Read scope is introduction and concluding argument in the primary article, not an independent full reading of all 34 pages. A vector of feature means alone is not IA. |
| Jordan and Henderson (1995), DOI [10.1207/s15327809jls0401_2](https://doi.org/10.1207/s15327809jls0401_2) | Correct classic bibliographic anchor: *Interaction Analysis: Foundations and Practice*, 4(1),39–103. | Publisher metadata verified; fulltext was unavailable to this audit. Do not attribute detailed method claims as if newly read. |

None of these studies establishes an AI-assistance detector or supplies validated adult-interview sensitivity/specificity. The strongest IA contribution available now is an explicit constraint on interpretation and a reproducible route to close case analysis, not a claim that every extracted motion reveals a cognitive mode.

## Substantial outcomes beyond accuracy

1. **Real collection and traceable measurement.** Seven complete session exports, the same task bank, time-stamped reports and multimodal sources support a credible data/measurement feasibility contribution. Technical decoding, hashes and extractor execution establish provenance and availability; independently annotated measurement accuracy remains separate.
2. **A finding about the annotation process.** The event audit detects differences between immediate replay and delayed/revisited reports. There are 827 saved main-answer intervals, of which 678 (81.98%) last at least 9.9 seconds, near the 10-second UI cap. Five participants' median first-ever-add delays are 6–19 seconds; P05 and P07 initially advanced through all twelve reviews with zero coverage and returned later. These are instrument-design findings: the interface shapes granularity, while report timing may affect the target. Use exact first-ever-add versus retained-createdAt definitions from the protocol audit, rather than calling wall-clock gaps active annotation work.
3. **A construct-alignment result.** The six report modes, camera-relative geometric measurements and assigned condition are distinct evidence layers. Keeping those layers separate prevents an apparently successful feature extraction from becoming an unsupported thinking/reading/AI-use claim.
4. **A measurement-domain and context profile.** Differences in feature coverage, task role, speech-conditioned gaze and within-person task contrasts can describe the corpus. All reading captures began 11–96 seconds after the last interview; P05's gap was 22 seconds, so delayed annotations must not be confused with delayed video capture. Reading is still a task contrast, not pretreatment calibration. A task tag does not establish cognitive activity on every frame.
5. **An honest predictive boundary.** Poor out-of-person mode or assistance prediction is a result about these labels, participants, measurements and learner choices. It does not establish no cognitive signal exists, and it does not show that a richer model will solve the problem.

## Prioritized report-readiness gaps

| Priority | Specific gap or action | What can be done with present data |
|---|---|---|
| P0 before any research presentation | Correctly state researcher-assigned between-person design, undocumented randomization, shared fixed task order and the actual self-guided setting. | Recoverable from original session/event records; external randomization requires separate records. Do not use app capability as study history. |
| P0 | Separate assignment, participant account, observed measurement, inferred display and true tool use. | Rewrite construct/target definitions and evidence legends; preserve null/unknown exposure. |
| P0 | Disclose review timing and UI-induced segmentation, including delayed/revisited participants. | Include timestamp definitions, source hashes and per-person summaries; no claim that all replay reports were immediate. |
| P0 | Recruitment, demographics, inclusion/exclusion, researcher assignment rationale, compensation and ethics review status are not established by these exports. | Retrieve actual research records if available; mark unknown. Do not infer age, gender, language proficiency or consent-review status from faces/voices/app completion. |
| P0 | No substantive answer-quality rubric or independently verified actual assistance-use timeline. | Explicitly limit existing targets; task prompts/reference answers are not a validated score. |
| P0 | Prompt/TTS exposure is not balanced in the event history. | Of 32 exact main-question/follow-up TTS requests, 31 belong to assisted P02/P05. Requests do not prove actual playback or its source span, but motivate reporting prompt-aware versus full-clip scope honestly. |
| P1 doable now | Annotation feasibility and ontology profile. | Per-person unique reported coverage, uncertain/custom labels, report timing, overlap, 10-second-cap distribution and review burden proxies. Counts describe reports, not cognitive prevalence. |
| P1 doable now | A small IA-informed case collection with counterexamples. | Predefine common task/episode selection, inspect original AV, verify words and timing, create synchronized transcript+gaze/posture/silence track, include absent-pattern and contradictory-report episodes. This work is not yet completed by a feature table. |
| P1 doable now | Keep speech-conditioned gaze separate and inspect temporal configurations. | Link available event timestamps with speech intervals and original AV; do not equate camera-relative gaze with an on-screen target. |
| P1 doable now | Task and scope sensitivity without more outcome hunting. | Report assigned-reading versus interview profiles, common-question scope and case influence descriptively. Reading follows the interview, so order/fatigue/context remain mixed. |
| P1 doable now | Answer organization/repair examples. | Human-verifiable excerpts can examine hypotheses such as fewer self-repairs or more conditional scenario wording; raw candidate counts need transcript context and counterexamples. |
| Next study | Reliable targets and actual assistance exposure. | Collect time-synchronized screen/tool-display events with permission; distinguish suggestion availability, viewing and uptake. Obtain independently reviewed observable action coding and report coder disagreement. |
| Next study | Transfer and causal tests. | More independent participants, documented recruitment/assignment, randomized or counterbalanced design where suitable, device/camera calibration, task variation and untouched validation participants. |

## A bounded IA contribution that remains scientifically useful

A useful next analysis would ask **how gaze, posture and speech are coordinated around an observable episode**, not whether a single gaze angle proves thinking. Candidate episode types are: a silent pause followed by reformulation; a hypothetical scenario articulated through conditional wording; a gaze excursion during silence versus during fluent speech; and a participant report that conflicts with the visible sequence. Select episodes using a declared rule across conditions and tasks, retain the surrounding sequence, and include negative cases. The paper should explicitly say that a prerecorded task has no responsive co-interviewer and that invisible screen material limits what can be claimed about reading and consultation.

There is already qualitative material for such an episode collection: P02 supplied 21 custom intervals distinguishing using Cluely's structure from personally working out or wording the answer, while P05 supplied six reported paraphrasing intervals and two prompting intervals. They are accounts of appropriation, not verified tool events; several labels are idiosyncratic and cannot support a transferable label classifier. Similarly, Remembering appears in only three participants' main reports, all unassisted, while Following appears in both conditions. This is observable variation in category use; its cognitive or condition interpretation remains open.

Useful hypotheses for a next, separately specified analysis are: assistance may change verbal organization or scenario wording rather than a unique bodily sign; gaze–speech coordination may be more informative than absolute angle; report timing and editor granularity may affect mode recognizability; and observed report categories may refer to personal notes, prompt text or AI wording differently. The present corpus can generate examples and counterexamples for these hypotheses, but cannot establish their causal explanation.

A credible current conclusion is that this pilot has produced an auditable multimodal corpus and revealed annotation, construct and generalization constraints. It supports feasibility findings and specific testable hypotheses. It has not established private-state recognition, reliable actual-assistance detection, or an effect caused by AI assistance.
