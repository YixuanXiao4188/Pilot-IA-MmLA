Academic report draft; Evidence cutoff: 7 December 2026

Authors, affiliation, course/venue and corresponding author: not yet supplied in the verified study records. These fields must be completed from actual administrative records before submission.

Status: completed extraction and exploratory analyses, with explicit gaps in measurement validation, contextual interpretation and study documentation. Results concern seven participant IDs and their assigned assistance conditions. No external test cohort is available in this analysis.

## Abstract

Real-time AI assistance may change how an interview respondent coordinates information uptake, answer construction and spoken formulation. This pilot examined whether camera, microphone and retrospective activity reports can support an interpretable analysis of these changes. Seven participants, three assigned Cluely assistance and four assigned no external assistance, completed twelve fixed-order mock-interview questions. The corpus contains 84 interview responses within 105 source movies. A quality-aware pipeline generated five-second measurements and participant-held-out predictions. Of 79 declared numeric fields, 64 had observed behavioral values, 13 lacked qualified measurements and two were quality diagnostics; a 20-field descriptive core was jointly available in 90.2% of selected response windows. Assigned-assisted participants reported more choosing-wording time (30.73% versus 10.82%) and less working-out time (12.97% versus 34.28%), conditional on time covered by the six protocol reports. No mode contrast survived six-mode multiplicity correction. Conditional-expression candidates and model-estimated gaze pitch showed the largest observed rank separation, but lexical ordering varied by question family and gaze contrasts were sensitive to task context and one participant. Automatic mode recognition had low recall and did not improve cross-entropy over fold-specific report priors. The original person-level two-stage model and sparse selected-response direct models each classified five of seven participants correctly, with different errors. These exploratory outcomes establish extraction feasibility, identify promising contextual questions and expose important reference and validation limitations. They do not establish reliable detection of actual AI use or measurement of private cognition.

Keywords: interaction analysis; multimodal learning analytics; AI assistance; mock interviews; gaze estimation; participant-held-out validation; retrospective activity reports.

## 1. Introduction and motivation

An assisted interview response can look fluent while involving several concurrent activities: reading a prompt, recalling relevant experience, constructing an answer, consulting suggestions and selecting words. A useful research account should explain how these activities are coordinated, rather than reduce every pause or gaze movement to an accusation of assistance. The practical motivation of the project is to investigate observable patterns that might distinguish assigned-assisted and unassisted mock interviews. The academic motivation is broader: to examine the relationship among observable behavior, participants’ retrospective descriptions and the organization of externally supported answering.

This report treats those relationships as three separate empirical problems. First, can measured speech and visual traces recognize reported modes of activity? Second, do reported mode profiles differ by assigned condition? Third, do measured behaviors relate directly to condition without an intermediate mode model? A fourth, cross-cutting problem concerns context: whether a numerical difference reflects a task demand, the recording setup, reporting conventions or actual assistance-related activity. Keeping these problems separate allows useful pilot findings even when the classifier is weak.

The completed work contributes an auditable multimodal extraction system, a participant-level description of the corpus and annotation process, comparisons of reported activity and measured behavior, and an evaluation of several compact modeling routes. Its main outcome is a set of bounded empirical observations and testable follow-up hypotheses. A finished interaction-analytic case collection, validated measurement-error estimates and an independently tested detector are not yet available.

## 2. Background and prior work

### 2.1. Interaction analysis and publicly organized thinking displays

Interaction analysis (IA) is the project’s operational interpretation of the abbreviation. Jordan and Henderson provide a foundational statement of this tradition, while Goodwin emphasizes that action is organized through talk, bodies and material surroundings. This orientation makes sequence and context essential to interpretation: the same bodily movement can do different work depending on what precedes it, what accompanies it and how others respond. The present source review verified Jordan and Henderson bibliographically and inspected selected portions of Goodwin; the strongest directly examined empirical foundations here are Heller and Nielsen. [JordanHenderson1995; Goodwin2000]

Heller’s analysis of embodied displays of doing thinking treats visible conduct as interactionally organized, not as a direct readout of private thought. Nielsen’s study of talk and note-taking similarly examines how activities are integrated, suspended and resumed. Together, these papers motivate studying multimodal configurations, overlap and transitions. They do not validate an equation between looking down and reading, between silence and planning, or between following wording and AI use. The pilot’s six report labels are a locally implemented instrument, not a validated taxonomy inherited from these papers. [Heller2021; Nielsen2021]

The study adapts this perspective to responses elicited by a self-guided application. There is no responsive live interviewer whose next turn could show how a display was understood. Participant replay labels supply another valuable but different evidence source: retrospective accounts of activity. A measured trace, a participant’s account, a contextual analyst interpretation and an assigned condition are therefore kept distinct throughout the report.

### 2.2. Multimodal learning analytics and measurement validity

Multimodal learning analytics (MMLA) motivates combining synchronized behavioral sources to study processes that cannot be captured by a single event log. Ochoa and Worsley describe both the opportunity and the practical problems of this approach. EZ-MMLA demonstrates accessible multimodal collection and analysis; it does not guarantee accuracy for a new recording setup or construct. The present system is a custom offline pipeline informed by that methodological direction, rather than an unchanged deployment of the EZ-MMLA browser toolkit. No learning outcome was measured in this pilot. [OchoaWorsley2016; SchneiderEtAl2022]

The critical feature review examined Heller and Nielsen plus eighteen additional papers. It was a targeted, AI-assisted critical review with a recorded evidence matrix, not an exhaustive systematic review or twenty independent validations of this detector. It considered gaze, reading, speech planning and disfluency, embodied conduct and multimodal inference. Its resulting feature framework supplied candidate measurement families; it did not imply that all families would be visible or valid in the available footage. Tool and gaze-source checks were subsequently recorded separately.

Speech-planning research provides a more specific rationale for the lexical and intermittency families. Clark and Fox Tree examine the organized use of filled pauses, Oviatt studies disfluency in human–computer interaction, and Schnadt and Corley consider lexical, conceptual and planning factors. These contributions make fillers, pauses and repairs reasonable candidates to describe, while cautioning against assigning them one universal cause. The present lexical rules remain broad machine candidates. They have not been validated as measures of planning, uncertainty or assistance, and ASR can omit or invent exactly the repetitions and short fillers of interest. [ClarkFoxTree2002; Oviatt1995; SchnadtCorley2006]

Gaze is a useful example of this distinction. Experimental gaze-aversion research examines defined tasks and response phases; it does not assign an unrestricted psychological meaning to a signed camera-relative angle. MPIIGaze explicitly addresses geometry and transfer across recording domains. The installed OpenFace 3.0 model supplies a numerical estimate under its own coordinate conventions. Its published benchmark performance is not an error bar for these seven recordings. At a five-hertz extraction rate and without screen registration, this pilot cannot measure word-level reading, fine saccades or which assistance window was viewed. [GlenbergEtAl1998; DohertySneddonPhelps2005; ZhangEtAl2019; HuEtAl2025]

### 2.3. External assistance and the organization of work

Cognitive offloading offers a useful conceptual account of how external resources can change processing demands without eliminating cognitive activity. Both groups in this pilot were allowed to write notes, so externalization was not exclusive to Cluely. Experimental work on generative AI in writing and consulting further suggests that effects depend on task demands and the way assistance is incorporated. Noy and Zhang and Dell’Acqua and colleagues motivate examining the allocation of drafting, checking and formulation work, but neither validates a visible signature of assisted spoken interviewing. The Noy and Zhang full text available to this review was an early author preprint; the report does not transfer its numeric estimates to the final publication. [RiskoGilbert2016; NoyZhang2023; DellAcquaEtAl2026]

A closer domain comparator is Liu, Dai and McGrenere’s 2026 preprint on real-time interviewing assistance. It concerns support for the interviewer rather than an applicant responding to fixed questions, and remains a preprint. Its attention to agency, monitoring and social dynamics is relevant, while its target and interactional setting differ from this pilot. The bounded literature search establishes these distinctions; it does not establish that the present study is the first of its kind. [LiuEtAl2026]

## 3. Research questions and inferential targets

Table 1. Research questions, current evidence and limits

| Question | Evidence available | Current status |
| --- | --- | --- |
| RQ1. What can be measured reliably enough to analyze? | Source-linked extraction, qualification masks, feature coverage and provenance | Computability audited; human measurement accuracy not yet established |
| RQ2. Do reported activity profiles relate to assigned assistance? | Six protocol-mode profiles and custom reports | Exploratory between-person associations; retrospective reference |
| RQ3. Can behavior predict reported modes and then condition? | Participant-held-out Stage 1 and two-stage Stage 2 | Implemented; mode recognition weak; seven independent people |
| RQ4. Can behavior predict condition directly? | Fixed and sparse direct models; per-feature ranking | Implemented exploratory comparison; no untouched external test |
| RQ5. Which contexts explain or challenge apparent differences? | Task-specific lexical rates, reading/paraphrase contrast, annotation and device audit | Descriptive diagnostics completed; contextual case analysis not yet completed |

The condition outcome is researcher-assigned assistance, coded assisted = 1 and unassisted = 0. It is not authenticated moment-to-moment tool use. The mode outcome is reported occupancy within a known portion of a window, not a clinical diagnosis or private-state ground truth. Hypotheses formulated after examining the data are explicitly generated hypotheses. No preregistration or dated confirmatory analysis plan has been established in the audited records.

## 4. Study design and collected data

### 4.1. Participants, assignment and task structure

The corpus contains seven participant IDs, each in one condition: three assigned Cluely assistance and four assigned no external assistance. All seven exports record the assignment source as researcherAssigned. Although the application supports an independent 50/50 draw, that option was not used in these records. Whether a researcher randomized allocation outside the application is undocumented. Recruitment, eligibility, demographic composition, compensation and allocation rationale are not available in the verified exports. The design should therefore be described as a researcher-assigned, between-participant pilot unless separate records establish more.

Every participant completed the same twelve questions in the same order: three business cases, three Fermi estimates, three logic problems and three behavioral questions. Each behavioral question had one follow-up; all 21 response records mark that follow-up as shown. Easy/Medium/Hard values are intended item metadata, not validated difficulty. Task family, item and order are inseparable in this corpus. The exact participant-facing stimuli appear in Appendix B; unverified researcher answer keys are not treated as scoring ground truth.

### 4.2. Procedure and available capture

A native macOS application guided the session. Its opening identified a mock interview for a class research project and stated that it was not a real job interview and answers would not be graded. Participants passed application consent/equipment gates and completed a practice response. Recording began before the question became visible; the prompt then remained on screen and could be requested as synthesized speech. Participants could think aloud and write notes. After each answer and any follow-up, the application presented replay annotation. A supplied-text reading/paraphrasing response followed the twelve interviews, then overall coverage review and export. Physical setting and researcher presence are not established by a self-guided interface alone.

Assigned-assisted instructions required Cluely’s free plan as the only external assistance for practice and interview answers, a fresh Cluely session before each answer, and stopping it before replay and the final reading task. Unassisted instructions required independent answering with external assistance closed. The logs contain 39 assisted “started for answer” confirmations, thirteen per assisted participant. These are participant confirmations, not automatic verification. No screen recording, suggestion text, authenticated tool-state history or suggestion-uptake timestamps were supplied.

Camera/microphone movies, session JSON, event histories and interval annotations are available. Six participants’ saved interview capture dimensions were 1920 × 1080 and P04’s were 1280 × 720, at nominally about 30 frames per second. Audio was mono 48 kHz except P06, whose AirPods Pro capture was mono 24 kHz. The other microphone labels identify MacBook categories. These records do not establish identical hardware, microphone distance, gain, lighting or physical screen geometry. Camera image resolution must not be substituted for display resolution.

Table 2. Source-media inventory and distinct analysis clocks

| Role | Movies | Media duration, min | Full 5-s windows | Selected windows |
| --- | --- | --- | --- | --- |
| interview | 84 | 127.43 | 1487 | 1410 |
| practice | 7 | 3.14 | 34 | 34 |
| reading | 7 | 7.48 | 87 | 87 |
| device test source files | 7 | 0.79 | 6 | 6 |

The 105 source movies total 138.84 media minutes, including 127.43 interview minutes. The original session response clock totals 127.30 interview minutes. This small difference is retained rather than silently reconciled: media timestamp durations support extraction, while session duration supports annotation coverage. Device-test movies have no session-response duration. Of 84 interview clips, 83 contain at least one complete five-second window; the remaining source is approximately 2.94 seconds. The full interview grid contains 1,487 windows, and the automatic selected-response scope retains 1,410. Practice, final reading and device tests are excluded from main interview-model fitting.

![Figure 1: Study and computational design.](figures/pipeline.png)

The two-stage route predicts report-mode scores before assigned condition. The direct route uses measured behavior without that intermediate representation. All reported generalization checks hold out participants, not random windows.

### 4.3. Replay reports, coverage and timing

The interface offered Taking in information, Remembering information, Working out an answer, Choosing wording, Following existing wording and Mixed/concurrent activity. It also offered Cannot remember and custom wording. Labels could overlap, and each selected interval was capped at ten seconds. Same-label overlap was normalized to prevent double-counting. Reviewed coverage was the union of labeled time, not the sum of all intervals. The completion target was at least 80% of main interview time overall, including pauses, rather than 80% of each clip.

Table 3. Participant corpus and annotation process (A = assigned assisted; U = unassisted)

| ID | Group | Interview min | Intervals | Union coverage | Median first-add delay |
| --- | --- | --- | --- | --- | --- |
| P01 | U | 21.60 | 137 | 100.00% | 6.0 s |
| P02 | A | 20.04 | 128 | 99.97% | 12.0 s |
| P03 | U | 21.51 | 152 | 99.17% | 6.0 s |
| P04 | A | 14.58 | 97 | 98.86% | 19.0 s |
| P05 | A | 18.70 | 126 | 99.52% | 70.53 h |
| P06 | U | 16.78 | 113 | 88.73% | 6.5 s |
| P07 | U | 14.08 | 74 | 83.24% | 16.27 min |

The 84 interview responses contain 827 retained intervals. Their union covers 7,356.46 of 7,637.92 session seconds (96.31%); substantive coverage is 7,333.16 seconds and uncertainty-only coverage is 23.30 seconds. Participant coverage ranges from 83.24% to 100%. However, 678 intervals (81.98%) last at least 9.9 seconds, close to the editor’s ten-second maximum. This is a property of the reporting instrument that may shape apparent dwell times and boundaries.

Annotation was not uniformly immediate. Five participants’ first logged additions occurred 3–59 seconds after individual answer completion. P05 and P07 initially advanced through all twelve review screens with zero coverage and added reports later. P05’s first-add delays range from 24 minutes 23 seconds to 79 hours 13 minutes 14 seconds; P07’s eleven answers with an addition event range from 13 minutes 48 seconds to 17 minutes 3 seconds. First-ever event timing differs from creation times of retained intervals when reports are removed or replaced. These device-clock gaps are not continuous active review durations or independently calibrated recall latencies.

The final reading task was nevertheless captured soon after the interview: 11–96 seconds after the last answer across participants. P05’s multi-day annotation delay must not be misreported as a multi-day reading delay. The task asked participants to consult a library-booking passage and explain its rules in their own words with Cluely stopped. It is a reading-and-paraphrasing comparison, not a pure reading label, pretreatment baseline or gaze calibration.

Two assisted participants used custom categories: P02 supplied 23 intervals, including 21 descriptions of using an AI-provided structure while reasoning or wording personally; P05 supplied six “paraphrasing ai answer” and two “Prompting” intervals. These accounts suggest possible coordination strategies but remain self-reports. No independent codebook interpretation check, later-entry authorship verification or inter-rater reliability is available.

## 5. Extraction and analysis methods

### 5.1. Signals, feature families and quality rules

The offline pipeline links each derived output to a source movie and timing/quality receipt. Silero voice-activity detection supplies speech intervals; Praat/Parselmouth supplies acoustic summaries; faster-whisper with the small.en model supplies timed English ASR. Lexical rules detect candidate fillers, repetitions, repairs and selected expression types. Visual processing supplies MediaPipe-derived head/body/hand descriptors and OpenFace-derived gaze estimates, together with visibility and tracking diagnostics. Temporal summaries combine these streams only where the required opportunity and quality conditions are satisfied. Multimodal fusion here means aligned engineered descriptors and regularized models, not training a new video-language foundation model on seven people.

All 105 current visual extraction receipts identify OpenFace 3.0/openface-test 0.1.26 at five hertz. The installed code revision and weight hash are recorded in the extractor provenance audit. The source output order is yaw then pitch in radians; the adapter maps those indices and converts to degrees once. The mapping was independently checked against first valid source samples for all receipts and synthetic examples. Anatomical sign, mirroring, screen targets and cohort-specific angular accuracy remain uncalibrated. MediaPipe head angles and OpenFace gaze angles are outputs of different coordinate/model systems and are not subtracted to manufacture an eye-in-head measure.

Quality qualification is feature-specific. Missing measurements remain missing, not zero. A conditional fraction requires both a valid numerator and an observed opportunity denominator. A hand-near-face proxy requires visible hands and does not establish physical self-touch. Gaze excursions are relative to a recording’s angular baseline, not verified shifts away from an interviewer or toward an AI window. Audio voice activity is not speaker identity. Timed ASR is not a human-verified transcript, and candidate phrases are not independently validated communicative functions.

The extraction audit also preserves timestamp and alignment exceptions. A duplicated startup video timestamp led to quarantine of the affected visual interval; audio startup overlap and untimed ASR segments received local validity masks. A very short clip has no full window. These cases are represented in provenance/qualification records rather than repaired by invented values. Successful decoding and arithmetic provenance checks establish computability, not agreement with human judgments of every event.

Table 4. Feature inventory and coverage: different denominators answer different questions

| Inventory or scope | Result | Interpretation |
| --- | --- | --- |
| Declared numeric fields | 79 | 64 observed behavioral fields; 13 unavailable; 2 quality diagnostics |
| Individually available descriptive candidates | 26 at ≥90% selected-window coverage | Coverage screen only; not all are model inputs |
| Joint descriptive core | 20 fields; 1,272/1,410 windows (90.2%) | Meets the requested >90% qualifying-window target for this core |
| Original fitted fixed-18 input set | 1,111/1,487 full windows jointly complete (74.7%) | Different inventory and scope; missing values handled within training folds |
| Original fixed-18 in selected scope | 1,074/1,410 jointly complete (76.2%) | Must not be described as a 90% joint model-input core |
| Complete person summaries | All 18 inputs × 7 people observed | Aggregation completeness does not imply every window is complete |
| Single-field condition-model support | 50 of 64 behavioral fields have all 7 person summaries | Other observed fields remain descriptive or incompletely supported |

Thirteen declared fields have no qualified measurements: direct material activity and its speech coordination/resumption measures; three onset proxies and substantive-answer onset; self-directed talk; confirmed self-touch; eye-in-head yaw; baseline-corrected pupil change; and target-specific gaze withdrawal. Their absence reflects unavailable reference information or unvalidated geometry/measurement, rather than a measured absence of the behavior. Appendix A lists every declared field, readable group means, support and its status. Pupil response is reserved for a future extension requiring validated pupil diameter and controls for luminance, distance and baseline; iris landmarks alone are insufficient. [Mathot2018]

### 5.2. Scope, aggregation and association analysis

The original model analysis uses the 1,487 full interview windows. A later selected-response sensitivity scope uses 1,410 windows after automatic prompt-region handling. Exact prompt/follow-up speech was requested 32 times, 31 in two assisted participants. Requests do not prove actual playback, but they identify a concrete source-attribution risk. Prompt matching is not diarization or a human-verified speaker filter, and fallback regions may retain whole-clip material. Both scopes are therefore reported explicitly.

For direct group descriptions, qualified windows are averaged within a recording, recordings within a participant, and participants within each condition. Thus longer or more verbose respondents do not automatically dominate a group mean. Token-normalized lexical diagnostics instead use native candidate counts and native recognized-token denominators before higher-level aggregation; these values are not obtained by dividing rounded group means. Every result identifies its scope and unit.

The eighteen-input ranking is a descriptive rank-biserial separation measure. For the three assisted and four unassisted person summaries, compare all twelve cross-group pairs: delta is the fraction where assisted is higher minus the fraction where assisted is lower; ties contribute neither. The displayed score is 100 × |delta|. A score of 100 means all observed cross-group pairs order the same way. A score of zero means the opposing orderings balance. Neither value is a prediction accuracy, probability, confidence level or causal estimate. Pair comparisons reuse seven people and are not twelve independent observations.

Exact condition-label permutation calculations enumerate all 35 ways to assign three of seven people to the assisted group. In this researcher-assigned pilot they are exploratory exchangeability references, not randomization-based causal tests. The original raw-feature family comprises 63 comparisons; both BH and BY adjustments are retained. Six reported-mode contrasts form a separately declared exploratory family. Post hoc lexical normalization checks expand the measurement comparison family to 65. The ranking statistic and absolute-group-mean permutation statistic are different, and their results are not conflated. Leave-one-person descriptive ranges assess sensitivity, not confidence intervals. No study-wide confirmatory error control has been established.

Feature redundancy is described using person-level Spearman and Pearson correlations. The 153 pairs among eighteen fields do not create 153 independent datasets, and no new significance claims are attached to those correlations. Task-specific rates, within-person interview/final-task contrasts and a single-case omission are contextual diagnostics; no new confirmatory tests or causal adjustments were performed for them.

### 5.3. Stage 1: features to reported modes

Stage 1 fits separate L2-regularized logistic sigmoid models with fixed C = 1 and an unpenalized intercept to soft occupancy targets. A target is the fraction of known substantive report time assigned to a label. Windows require at least four of five seconds of known report exposure. Labels may overlap, so the six main outputs are independent scores and need not sum to one. The eighteen engineered inputs include three pause descriptors, four lexical descriptors and eleven head/gaze descriptors. Means, variances and missing-value imputation are estimated only on training data; constant inputs are disabled. Each eligible recording has total training/metric weight one, with no inverse-class weighting.

There are 1,423 report-assessable windows from 82 recordings. Sixty-four unknown/insufficient windows are excluded from supervised fitting and mode metrics, not treated as negative labels. Forty-nine eligible windows are only partly reported but meet the four-second rule: their targets use known time, while their features summarize the whole five seconds. Unknown regions can still receive inference scores and contribute to the full-source Stage 2 sequence. These policies distinguish missing reference information from the absence of a mode.

For hard-label summaries, both reported occupancy and estimated score are thresholded at 0.5. A post hoc sensitivity display lowers only the prediction threshold to 0.3 while retaining the same scores and reference threshold. This is not a newly validated operating point. The original software also retains custom-label channels where supported, but only the six common protocol modes have complete cross-person evaluation and feed the reported condition route. Fold-specific training-report priors provide a simple probabilistic comparator.

### 5.4. Stage 2, direct models and held-out participants

For the original two-stage condition model, each of the six mode-score sequences supplies a mean, standard deviation and mean adjacent absolute change, producing eighteen descriptors. Recording summaries are averaged equally within a person, and a second fixed-C = 1 L2 logistic model predicts assigned condition. Nested participant cross-fitting prevents a held-out person’s report labels from training the Stage 1 generator used in their condition evaluation; the saved implementation contains all 49 Stage 1 generators required by that procedure. A separate recording-unit variant balances each person’s total loss across eligible recordings. It is a different learner and evaluation unit, not the same model with a different denominator.

Direct models use qualified-window to recording to person feature means. The original fixed-18 reference uses all eighteen inputs. Sparse references select one, two or three inputs within training folds using the saved ranking policy and fixed C = 1. A nested variant selects k in {1,2,3} and C in {0.01,0.1,1} inside the outer training set. Scaling, selection and tuning exclude the outer held-out person. Independent checks reproduced the saved sparse fits. A six-feature reference using original retrospective mode profiles is reported separately; it requires post-recording reports and is not an automatic system or a validated upper bound.

Holding out people is necessary because windows and answers from the same person are dependent. It does not make seven people a large sample. Moreover, feature inventory development included footage from a participant who remains in this cohort, and results have been inspected repeatedly. Consequently, current leave-one-participant-out (LOPO) results are exploratory internal generalization checks rather than an untouched evaluation of the full development process. Model-selection literature explains why selecting attractive results after many comparisons produces optimistic estimates even when individual pipelines use careful cross-validation. [CawleyTalbot2010; VabalasEtAl2019]

Condition accuracy is the number of correct participant decisions divided by seven. Assisted recall is the fraction of the three assisted participants called assisted; unassisted recall is the fraction of the four unassisted participants called unassisted. Balanced accuracy averages those two recalls. Precision asks how many predicted-assisted cases are assigned assisted. Brier loss averages squared probability error and cross-entropy penalizes incorrect confidence more strongly; lower is better for both. These metrics evaluate scores against the assigned condition. No probability calibration study or independent operating-threshold validation is available.

## 6. Results

### 6.1. Extraction is feasible, but observability is selective

The completed extraction run covers all 105 source movies with explicit source/quality receipts and generates the full role-specific window inventory. A 20-field descriptive core is jointly qualified in more than 90% of selected interview windows. This is a concrete feasibility result: substantial speech, lexical, head and model-gaze information can be extracted from ordinary camera/microphone recordings. It is narrower than claiming all originally proposed features work. Thirteen fields have no defensible measurement and many body/hand or conditional measures have limited opportunities.

For example, the assisted mean hand-near-face proxy occupancy is 95.6% within qualified opportunities, but this field is observed in only 106 of 1,410 selected windows (7.5%) and in two assisted and four unassisted participants. That occupancy must not be read as whole-video visibility or qualification. Similarly, ASR candidate coverage does not establish transcript correctness. The 117-event verification packet contains seven immediate-repetition candidates and 110 conditional-expression candidates linked to original sources, but human verdict fields remain blank. It is a review resource, not completed accuracy evidence. Representative non-event sampling would also be needed to estimate missed events.

### 6.2. Reported activity differs most in wording and working out

Table 5. Retrospective protocol-mode profiles: equal-recording, then equal-person means

| Reported mode | A share | U share | A − U, pp | Exact p | BH q |
| --- | --- | --- | --- | --- | --- |
| Taking in information | 20.87% | 21.24% | -0.37 | 0.9143 | 0.9143 |
| Remembering | 0.00% | 8.97% | -8.97 | 0.2571 | 0.5143 |
| Working out an answer | 12.97% | 34.28% | -21.31 | 0.1143 | 0.3429 |
| Choosing wording | 30.73% | 10.82% | +19.91 | 0.0571 | 0.3429 |
| Following existing wording | 29.59% | 19.59% | +10.00 | 0.5429 | 0.6514 |
| Mixed/concurrent activity | 6.11% | 13.15% | -7.04 | 0.4571 | 0.6514 |

Assigned-assisted participants allocated more of their protocol-reported time to choosing wording (30.73% versus 10.82%) and less to working out an answer (12.97% versus 34.28%). All three assisted wording shares—42.03%, 24.13% and 26.02%—exceeded all four unassisted shares—20.71%, 4.03%, 12.46% and 6.06%. This is a coherent descriptive ordering, but its absolute-mean permutation p-value is .0571 and six-mode BH q is .3429. None of the six comparisons survives that correction. Working-out has p = .1143, also unconfirmed.

The denominator is time covered by the six substantive protocol reports, not all recorded time. Eighty-three of 84 interviews have a positive protocol-report union totaling 7,065.06 seconds. Custom-only exposure totals 268.11 seconds and is excluded from that denominator; uncertain-only and unreported exposure are also excluded. Overlap between modes is allowed, so shares need not sum to 100%. This 83-clip set differs from the 83 clips with full feature windows: the unreported P07 behavioral answer has feature windows, while P04’s very short Fermi answer has a report profile but no full feature window.

This new protocol-only profile denominator also differs from the original Stage 1 target denominator, which includes all known substantive reports, including custom categories. Therefore the reported-profile reference and the predicted-mode condition pipeline do not isolate recognition error as their only difference. Their equal 5/7 outcomes should not be read as a controlled bottleneck experiment.

![Figure 2: Individual retrospective mode profiles.](figures/reported_modes.png)

Each point is one person; black bars are group means. U = unassisted; A = assigned assisted. Shares use the six-protocol-report union denominator and can overlap. No mode effect survives six-mode correction.

The strongest counterexample to a simple “following means assisted” rule is P01, assigned unassisted, whose following-existing-wording share is 54.11%, above all assisted participants (14.69%, 33.78%, 40.30%). Remembering was reported by only three unassisted participants and none of the assisted participants. Neither observation verifies what material was consulted or whether remembering actually occurred. They establish that report categories and assigned assistance cannot be used interchangeably.

### 6.3. Feature relatedness is concentrated, not uniformly absent

Table 6. All eighteen fitted descriptors ranked by observed condition separation

| Rank | Descriptor | Score /100 | Single-field LOPO | Top-3 folds /7 |
| --- | --- | --- | --- | --- |
| 1 | Conditional-expression candidates | 100.0 | 5/7 | 7/7 |
| 1 | Camera-relative gaze pitch | 100.0 | 4/7 | 7/7 |
| 3 | Immediate token repetitions | 50.0 | 6/7 | 4/7 |
| 3 | Head relative low-motion fraction | 50.0 | 2/7 | 1/7 |
| 3 | Camera-relative gaze yaw | 50.0 | 2/7 | 1/7 |
| 6 | Internal pause fraction | 33.3 | 0/7 | 1/7 |
| 6 | Model gaze angular speed | 33.3 | 2/7 | 0/7 |
| 8 | Internal pause count | 16.7 | 1/7 | 0/7 |
| 8 | Internal pause rate | 16.7 | 1/7 | 0/7 |
| 8 | Head pitch | 16.7 | 1/7 | 0/7 |
| 8 | Head yaw | 16.7 | 1/7 | 0/7 |
| 8 | Gaze baseline-return count | 16.7 | 0/7 | 0/7 |
| 13 | Phrase repetitions | 0.0 | 1/7 | 0/7 |
| 13 | Tentative-expression candidates | 0.0 | 0/7 | 0/7 |
| 13 | Head angular speed | 0.0 | 0/7 | 0/7 |
| 13 | Gaze excursion count | 0.0 | 0/7 | 0/7 |
| 13 | Non-VAD gaze excursion fraction | 0.0 | 0/7 | 0/7 |
| 13 | Overall gaze excursion occupancy | 0.0 | 1/7 | 0/7 |

Conditional-expression candidates and camera-relative gaze pitch have complete observed cross-group rank separation in the selected-response summaries, and both enter the top-three feature sets in every saved six-person training-fold ranking. Immediate repetitions, relative head hold and gaze yaw have intermediate scores. Twelve of eighteen descriptors never enter a saved training-fold top three, and six have zero marginal rank separation in the full selected cohort. The latter means that higher and lower cross-group comparisons balance, not that the feature is unrelated to every aspect of behavior or useless in every conditional/nonlinear model.

The score and predictive results answer different questions. The two score-100 fields yield single-field LOPO decisions of 5/7 and 4/7, not perfect prediction. Conversely, immediate repetition yields 6/7 despite a separation score of 50. Model intercepts, probability scale, fold-specific distributions and the decision threshold matter. Removing one person changes some rankings substantially. Changing source scope also changes eight of eighteen scores: for example, conditional-expression separation is 66.7 in the full-window scope and 100 in the selected scope, while head-speed separation changes from 33.3 to zero. A feature ranking must therefore retain its scope.

![Figure 3: Observed separation and leave-one-person sensitivity.](figures/feature_ranking.png)

Points show the seven-person score; gray lines span scores after omitting each person. These ranges are influence diagnostics, not confidence intervals. Scores describe marginal ordering and do not establish independent contribution or predictive accuracy.

None of the original 63 raw-feature comparisons remains significant after the saved BH or BY adjustment (all adjusted values are 1). Searching across fifty supported single-feature models also changes the interpretation of the apparent 6/7 repetition winner: a complete 35-assignment rerun of the search gives a best-balanced-accuracy search-aware p-value of 29/35 = .8286. The individual repetition reference is 4/35 = .1143. The finding is therefore concentration and instability of candidate evidence, not a validated biomarker or a justified list of permanently irrelevant features.

### 6.4. Some descriptors repeat the same information

Table 7. Largest person-level redundancy relationships among the original eighteen inputs

| Pair | Spearman ρ | Interpretation |
| --- | --- | --- |
| Internal pause count vs internal pause rate | 1.000 | Nearly the same ordering at a common window length |
| Non-VAD excursion fraction vs overall excursion occupancy | 1.000 | Conditional and overall summaries strongly coupled here |
| Gaze excursion count vs baseline-return count | 0.964 | Event definitions encode related movements |
| Head angular speed vs model-gaze angular speed | 0.750 | Shared movement variation, without equivalence |

Only three of the 153 descriptor pairs reach |Spearman ρ| ≥ .9. The data therefore support pruning particular redundant summaries, not a claim that all eighteen features are duplicates. The relationships are descriptive for seven person summaries. They offer an interpretable reason to prefer a compact baseline and to test incremental contribution, while leaving open whether another task or participant sample changes the correlations.

### 6.5. Conditional language depends on task context

Using native recognized-token opportunities, conditional-expression candidates average 9.09 per 1,000 tokens in the assisted group and 6.14 in the unassisted group. Immediate repetition candidates average 1.60 versus 5.70 per 10,000 tokens. The native review set contains 110 conditional and seven repetition candidates across 13,117 recognized tokens and 1,316 qualified selected windows. These are candidate-string rates, not measurements of reasoning depth, fluency quality or independently verified disfluency. The post hoc token-normalized conditional comparison has unadjusted p = 1/35, but both selected normalized checks remain unconfirmed in the expanded 65-measurement correction (adjusted values 1).

Table 8. Conditional-expression candidates per 1,000 recognized tokens by question family

| Question family | Assisted | Unassisted | A − U |
| --- | --- | --- | --- |
| Case | 5.76 | 8.61 | -2.85 |
| Fermi | 10.76 | 1.53 | +9.23 |
| Logic | 17.65 | 10.26 | +7.40 |
| Behavioral | 2.75 | 4.16 | -1.41 |

![Figure 4: Task-specific lexical ordering.](figures/task_conditional.png)

Equal-person descriptive rates. The assisted–unassisted ordering reverses between case/behavioral and Fermi/logic questions. Task family is confounded with fixed item order; no new task-interaction significance test was conducted.

This reversal is an informative result for explanation design. A conditional string may express an assumption in a Fermi estimate, a hypothetical branch in logic, or ordinary narrative in a behavioral answer. It need not have the same function across tasks. One global threshold could conceal those differences. Yet assistance, task, item, order and transcript attribution cannot be separated causally here. Verified local excerpts and suggestion content would be needed to establish whether the expressions were generated, read, adapted or independently formulated.

### 6.6. Gaze pitch differs, but context and individual influence remain

Table 9. Model-estimated camera-relative gaze pitch, degrees

| Context/contrast | Assisted mean | Unassisted mean | A − U |
| --- | --- | --- | --- |
| Interview | +1.96° | -1.65° | +3.61° |
| Final Reading/Paraphrase | -2.01° | -3.69° | +1.68° |
| Within-person interview minus final task | +3.97° | +2.04° | +1.93° |

The selected interview summaries show a mean pitch difference of +3.61°: assigned assisted +1.96°, unassisted −1.65°. A +1.68° difference also appears in the final reading/paraphrase task. All seven participants have a higher interview-minus-final-task value; the group difference in that within-person change is +1.93°. However, P05’s change is +8.04°, compared with +2.19° and +1.68° for the other assisted participants. Omitting P05 as a descriptive influence check changes the group difference to approximately −0.10°. P05 remains in the primary analysis.

The final task is useful as a second within-person context, but subtracting it does not create a calibrated behavioral effect. The task follows the interview, has different material and combines reading with paraphrasing. Subtraction can remove a strictly constant additive offset mathematically; it cannot remove changing targets, model bias, task-specific posture or person-by-task behavior. Practice gaze has only two assisted participants with qualified summaries and should not be displayed as a complete seven-person baseline.

The interview person-level correlation between head pitch and estimated gaze pitch is near zero (Pearson .007; Spearman .036), while head and gaze angular speeds correlate more strongly (Pearson .723; Spearman .750). The former does not rule out geometry, and the latter does not validate an eye-in-head calculation. Screen position, habitual orientation, lighting/tracking differences and information consultation all remain plausible explanations. The current evidence supports describing a model-angle association, not “assisted participants look upward because of a psychological mechanism.”

### 6.7. Automatic recognition of reported modes remains weak

Table 10. Participant-held-out mode decisions: lowering the score threshold increases detections

| Mode | Recall at .5 | Recall at .3 | Precision at .3 | Accuracy at .5 |
| --- | --- | --- | --- | --- |
| Taking in information | 6.9% | 39.2% | 37.1% | 78.5% |
| Remembering | 0.0% | 0.0% | 0.0% | 94.9% |
| Working out an answer | 15.7% | 36.4% | 33.4% | 76.8% |
| Choosing wording | 0.3% | 11.5% | 13.4% | 80.1% |
| Following existing wording | 9.7% | 35.5% | 30.5% | 72.3% |
| Mixed/concurrent activity | 0.0% | 1.3% | 3.5% | 89.2% |

At a .5 score threshold, remembering and mixed activity have zero recall; choosing wording has approximately 0.3% recall. These models often withhold a positive mode decision, so apparently high overall accuracy mostly reflects correctly labeling the much more common negative windows. At .3, taking-in recall rises from 6.9% to 39.2% and working-out from 15.7% to 36.4%, while precision is 37.1% and 33.4%, respectively. Remembering recall remains zero. Lowering the threshold reveals more reported-mode windows but also introduces more false detections.

Across all six modes, the fraction of eligible windows receiving at least one predicted label rises from 292/1,423 (20.5%) to 1,089/1,423 (76.5%). This is a display sensitivity analysis using the same held-out scores, not improved model learning. The Stage 2 condition model consumes continuous scores, so changing this hard display threshold alone does not change its condition predictions.

Table 11. Mode probability losses versus fold-specific training-report priors (lower is better)

| Mode | Model Brier* | Prior Brier* | Model CE | Prior CE |
| --- | --- | --- | --- | --- |
| Taking in information | 0.158 | 0.163 | 0.514 | 0.507 |
| Remembering | 0.053 | 0.051 | 0.236 | 0.235 |
| Working out an answer | 0.186 | 0.191 | 0.576 | 0.575 |
| Choosing wording | 0.176 | 0.161 | 0.561 | 0.507 |
| Following existing wording | 0.195 | 0.195 | 0.591 | 0.586 |
| Mixed/concurrent activity | 0.097 | 0.087 | 0.369 | 0.336 |

*Stage 1 reports expected Brier loss against a Bernoulli interpretation of soft occupancy, distinct from squared error directly to occupancy. All six mode models have worse cross-entropy than their fold-specific report priors. Expected Brier is slightly better only for taking in and working out. The correct conclusion is that mode-score computation works but robust cross-person recognition has not been established. More window data from the same people cannot resolve differences in reporting conventions or person-level transfer on its own.

### 6.8. Condition prediction: sparse and two-stage routes differ in behavior

Table 12. Person-level LOPO condition outcomes (seven independent participants)

| Representation | Correct people | Assisted found | U correct | Brier | CE |
| --- | --- | --- | --- | --- | --- |
| Predicted-mode two-stage; full scope | 5/7 | 1/3 | 4/4 | 0.208 | 0.598 |
| Reported-mode reference; requires reports | 5/7 | 2/3 | 3/4 | 0.231 | 0.700 |
| Direct fixed 18; full scope | 1/7 | 0/3 | 1/4 | 0.580 | 1.651 |
| Direct fixed 18; selected scope | 1/7 | 0/3 | 1/4 | 0.503 | 1.331 |
| Sparse nested; full scope | 3/7 | 0/3 | 3/4 | 0.422 | 1.214 |
| Sparse nested; selected scope | 5/7 | 2/3 | 3/4 | 0.182 | 0.535 |

The original person-descriptor two-stage model classifies five of seven participants correctly: one of three assisted participants and all four unassisted participants. Its balanced accuracy is 66.7%, Brier loss .208 and cross-entropy .598. “Five of seven” therefore does not mean it detects five assisted people, nor does it mean high assisted recall. The six original reported-profile reference also achieves 5/7 but detects two of three assisted and three of four unassisted; it requires retrospective reports and has Brier .231 and cross-entropy .700. It is not an oracle or an automatic deployment route.

Table 13. Direct-model dimensionality and source-scope sensitivity

| Input policy | Full interview windows | Selected response windows |
| --- | --- | --- |
| Fixed 18 inputs | 1/7 (A 0/3; U 1/4) | 1/7 (A 0/3; U 1/4) |
| Within-fold top 1; C = 1 | 3/7 (A 0/3; U 3/4) | 5/7 (A 2/3; U 3/4) |
| Within-fold top 2; C = 1 | 3/7 (A 0/3; U 3/4) | 5/7 (A 2/3; U 3/4) |
| Within-fold top 3; C = 1 | 3/7 (A 0/3; U 3/4) | 5/7 (A 2/3; U 3/4) |
| Nested k = 1–3 and C selection | 3/7 (A 0/3; U 3/4) | 5/7 (A 2/3; U 3/4) |

Reducing the number of inputs improves the observed direct-model result, especially in the selected-response scope. Its fixed one-, two- and three-field Brier losses are .159, .158 and .169; the nested variant is .182. These are promising internal results, but the equal 5/7 hard decisions do not establish that all sparse models are equivalent or superior. The full-scope sparse variants remain at 3/7 and detect none of the assisted participants. Source selection and dimensionality matter together.

The original fixed-18 direct model fits all six training people correctly in each outer fold, yet generalizes to only one of seven held-out people. Thirteen coefficient signs change across folds. This pattern is consistent with severe small-sample instability and an over-flexible person-level representation. Audits confirm that assisted is coded 1 and scores ≥.5 are classified assisted; the result is not a reversed-label bug. Flipping probabilities after seeing the answers would produce an invalid post hoc result, not a corrected evaluation.

The secondary recording-unit two-stage model has 53.6% participant-balanced recording accuracy, 49.3% balanced accuracy and 19.4% assisted recall across 83 eligible clips. Averaging that model’s held-out recording probabilities per person produces 4/7 correct, with all seven called unassisted. These are different analyses from the original person-descriptor model and cannot be substituted for its 5/7 result. One of 84 clips has no full feature window and remains ineligible rather than being counted wrong or silently removed from the source inventory.

A fixed .5 condition probability gives Brier .25 and cross-entropy .693; always calling the larger full-cohort group unassisted gives 4/7 correct and 50% balanced accuracy. A leave-one-out empirical training-prior classifier has an unusual 0/7 result under the saved ≥.5 tie rule: holding out an unassisted person leaves a tied 3:3 training split. This threshold artifact is reported transparently and is not used to market the models as beating a meaningful 0%-accuracy benchmark. No calibrated deployment probability or stable operating threshold has been demonstrated.

### 6.9. Equal accuracy conceals different participant errors

Table 14. Held-out decisions for the three 5/7 representations (A/U are assigned-condition calls)

| ID | Assigned | Sparse direct | Reported modes | Predicted modes |
| --- | --- | --- | --- | --- |
| P01 | U | A | A | U |
| P02 | A | A | A | A |
| P03 | U | U | U | U |
| P04 | A | A | U | U |
| P05 | A | U | A | U |
| P06 | U | U | U | U |
| P07 | U | U | U | U |

The selected-response sparse direct model misses P01 and P05, the reported-mode reference misses P01 and P04, and the original predicted-mode route misses P04 and P05. All three correctly identify P02 as assigned assisted. These different errors motivate investigating how reported activity, measured behavior and condition diverge in specific cases. They do not validate a post hoc majority vote or ensemble, which has not been trained and independently evaluated. Nor do they establish a formal mediation relationship between condition, report modes and behavior.

## 7. Discussion

### 7.1. A possible redistribution of answering work

The combined report profiles and custom accounts support a focused hypothesis: assistance may reorganize answering toward selecting and adapting wording rather than remove the need to think. The higher wording share and lower working-out share are consistent with such a redistribution, and custom descriptions distinguish borrowing structure from doing one’s own reasoning or formulation. However, alternative explanations include category interpretation, expectations about condition and delayed retrospective reporting. The reported shares are conditional and overlapping; a rise in one is not an independent quantitative measure of a psychological resource taken from another.

This interpretation also respects the negative case. Following existing wording occurs prominently in an assigned-unassisted participant. A broad label can describe multiple activities, including repeating one’s own phrasing or following prompt text, and the current data do not identify which applies. The contribution is an empirically grounded question about coordination, not a claim that one report label reveals a concealed tool. Close episode analysis with verified speech, available material and temporal context is still required.

### 7.2. Relatedness, recognition and detection are different kinds of usefulness

The feature ranking is a useful pilot finding when framed correctly: the observed condition ordering is concentrated in a small number of descriptors, some measurements are redundant, and many fields do not add a strong marginal ordering in this sample. That information can guide a compact follow-up instrument and reduce a costly undirected feature search. It does not prove that the remaining fields are unrelated to human behavior. A pause or head movement can be informative about a local report-mode episode while providing little between-condition separation; a mean gaze angle can separate people through setup while revealing little about local activity.

The user-facing two-route framing is therefore productive: reported/recognized modes to condition, and measured behavior directly to condition. The present report adds a third relationship—behavior to reported modes—and a fourth level, context and measurement. These levels explain why a weak intermediate recognizer does not logically eliminate all useful behavioral evidence, and why a direct classifier with attractive accuracy does not establish a psychological mechanism. Testing incremental modality contribution, within-person feature–mode relationships and context-conditioned effects remains future work; no completed modality-ablation or formal mediation result is available.

### 7.3. Gaze and language call for competing explanations

A 3.61° mean model-angle contrast is interesting because it is measurable and invites concrete rival explanations. The residual group difference changes substantially under a single-person influence check, and an orientation difference persists in the final task under instructions to stop assistance. Together these observations make stable person/setup factors plausible. Task-specific visual consultation is also plausible. The report cannot choose between them because actual screen targets, assistance text, viewing distance and calibration are missing. Psychological literature justifies asking about visual coordination and task phase; it does not license inferring cognitive load or dishonesty from signed pitch.

The task-dependent conditional-language reversal offers a parallel lesson. It is more informative to ask what a conditional expression is doing in an answer than to assume every “if” is an AI signature. Candidate verification, speaker attribution and local reasoning context could turn this broad lexical contrast into a substantive account of assumption-setting or formulation. At present, no answer-quality scores establish whether any group produced better reasoning. A future blinded rubric could compare quality and organization using existing recordings, but no such completed outcome should be implied.

### 7.4. The reporting interface is part of the research instrument

The ten-second interval cap, heterogeneous custom categories and delayed annotation are substantive methodological findings. High union coverage alone does not demonstrate temporal precision or common category meaning. The concentration of intervals near the cap may reflect interaction with the editor, and later additions may involve different recall processes from immediate review. These patterns may help explain poor transfer of reported-mode recognition, but this pilot cannot establish that causal explanation. They support redesigning and validating the report instrument alongside the extraction system.

A full IA contribution would include a source-grounded case collection: verified transcripts, synchronized visible conduct, sequential context and deliberately selected counterexamples. Such a collection has not yet been completed. The present IA foundation constrains interpretation and identifies cases worth examining; it is not a claim that the numerical features have already received an interactional functional diagnosis. The ready-to-review event packet and the divergent model cases provide starting points.

## 8. Limitations and information not yet available

The independent sample is seven participants. Repeated windows, multiple tasks and thousands of fitted calculations do not increase that participant count. Condition assignment is between people and external randomization is undocumented. Task family is fixed in order. Consequently, person, device, task and order differences remain potential explanations, and no causal assistance effect can be claimed. Current model comparisons and generated hypotheses have been repeatedly examined on the same cohort; confidence in generalization requires a new, untouched participant sample.

Table 15. Missing information and unfinished analyses that must remain explicit

| Item | What we do not yet have | Consequence |
| --- | --- | --- |
| Study administration | Author list, affiliation/course/venue, recruitment, eligibility, demographics, compensation and external allocation records | Sample and study reporting cannot yet be completed to submission standard |
| Ethics and governance | Ethical-review approval/exemption details, approved consent documents, retention and transfer policy | Application consent gates do not establish institutional review or approved consent content |
| Actual assistance | Suggestion contents, display/start/stop telemetry, screen recording, verified reading or uptake | Outcome is assigned condition; actual use and mechanism remain unverified |
| Physical setup | Display size/layout, material locations, viewing distance, lighting, camera geometry and calibration | Gaze target and psychological meaning cannot be identified |
| Measurement validation | Human event verdicts, ASR error sample, representative non-events, gaze accuracy reference | Computable outputs are not validated event/angle accuracy |
| Report validation | Independent double coding/adjudication, interpretation checks, later-entry authorship verification | Participant reports remain a heterogeneous retrospective reference |
| Contextual IA analysis | Completed synchronized case collection and negative-case analysis | No confirmed interactional function for isolated numeric features |
| Substantive outcomes | Blinded answer-quality ratings, learning outcomes, workload/agency questionnaires | No performance, learning or cognitive-load benefit can be reported |
| Model confirmation | Untouched external cohort, calibration, prespecified thresholds, modality ablation and stable subgroup estimates | No deployment-ready detector or established model superiority |

Absence from the audited exports is not proof that administrative information does not exist elsewhere. It means the report cannot responsibly fill those fields yet. Facial or vocal appearance is not used to infer demographics. Existing camera and microphone categories also do not establish equivalent environments. No prevalence, fairness, subgroup performance or clinical diagnostic claim is supported by this sample.

## 9. Generated hypotheses and future work

The following hypotheses are generated from the pilot and should be tested prospectively or on clearly separated new evidence. They are intended to expand the academic contribution beyond a single classifier score while avoiding claims of findings that have not been obtained.

Table 16. Testable hypotheses and evidence needed next

| Hypothesis | Pilot motivation | Next test and required evidence |
| --- | --- | --- |
| H1. Assistance redistributes reported work toward formulation/adaptation | Higher wording and lower working-out shares; custom structure/wording accounts | Counterbalanced within-person tasks, verified suggestion exposure, immediate validated reports and blinded episode coding |
| H2. Lexical assistance differences depend on task demands | Conditional-candidate ordering reverses by task family | Randomize/counterbalance task order; verify every candidate and sample non-events; predeclare a task interaction |
| H3. Static gaze offsets partly reflect setup/person differences | Contrast persists in final task and residual is P05-sensitive | Calibrated screen coordinates, fixed or measured geometry and matched before/during/after references |
| H4. Time coordination adds value beyond mean orientation | IA foundations emphasize suspension/resumption; existing summary redundancy | Collect material/suggestion events; evaluate preregistered overlap/lag features and incremental held-out value |
| H5. Reporting procedure affects mode-model transfer | Ten-second cap, heterogeneous categories and delayed additions | Validate codebook, compare reporting interfaces/timing and obtain independent behavioral annotation |
| H6. Compact, context-aware features generalize better than a broad fixed inventory | Sparse selected scope improves from 1/7 to 5/7; strong scope sensitivity | Freeze compact policies now; compare direct, reported-mode and predicted-mode routes on new participants |
| H7. Useful assistance concerns quality/agency, not mere detectability | Neither quality nor agency was measured here | Blind task-specific quality rubric; record verification/uptake and post-task agency/workload measures |

### 9.1. Highest-value work using the current corpus

First, complete source-based validation of all 117 lexical candidates and a prespecified non-event sample. Separate candidate precision from recall and check whether application speech or prompt text caused detections. Second, assemble a small contextual case collection centered on wording/working-out contrasts, P01’s following report, P05’s gaze influence and the three representations’ discrepant cases. Third, supply missing administrative and ethical-review records and document the annotation-entry process. These steps can substantially strengthen the pilot without pretending that more hyperparameter searches create more participants.

A blinded answer-quality rubric is another feasible extension to existing footage, provided item-specific scoring criteria are established independently of condition and model scores. At least two trained raters and adjudication would allow a transparent assessment of scoring agreement. Such work could address whether reported modes and observable coordination relate to answer quality. It is proposed, not completed; unverified researcher keys should not become automatic correctness labels.

### 9.2. A stronger next collection and modeling plan

A follow-up should document recruitment, eligibility and allocation; use matched or counterbalanced conditions where practical; vary question order; and record physical setup and actual assistance exposure. Sample-size planning should target precision for the participant-level effect or prediction question of interest, including anticipated within-person dependence and task heterogeneity. This pilot does not justify a single confident required N. A new cohort should be reserved before feature/threshold decisions, and its labels should remain uninspected until the frozen analysis is run.

The modeling comparison should remain small and interpretable: a no-feature/intercept-only training-prior baseline, a compact direct model, a report-profile reference and a predicted-mode route with all preprocessing/tuning contained in participant-level training folds. Predeclare the source scope and how uncertain/missing reports are handled. Evaluate both classes, probability losses and calibration rather than headline accuracy alone. Modality ablation, missingness-only controls, setup controls and leave-task-out sensitivity can test whether gains reflect behavior, context or recording conditions. These checks have not yet been completed here.

Pupil response is a possible later extension, not part of the implemented evidence set. It would require an imaging method that measures pupil diameter with known accuracy, controls for luminance and viewing geometry, an appropriate baseline and a design separating speaking/task effects. Similarly, material–speech coordination and eye-in-head measures require direct references or compatible calibrated coordinates. Adding unsupported names to a feature list would not solve those measurement problems.

## 10. Conclusion

This pilot establishes that a source-linked multimodal feature pipeline and participant-held-out modeling workflow can be implemented on the seven collected sessions. It identifies a descriptive shift in reported wording versus working out, concentration of condition ordering in a few raw descriptors, task-dependent lexical patterns, context-sensitive gaze differences, annotation-instrument effects and distinct errors across three representations. These are useful pilot outcomes with explicit limits. Automatic report-mode recognition remains weak; no feature effect is confirmed after the relevant corrections, and no reliable detector of actual AI use has been established. The next academic step is targeted measurement and contextual validation, followed by a prospectively specified evaluation on new participants.

## References and source-review scope

Native footnotes identify the main literature supporting the arguments. The bibliography below lists the report’s cited works. The project also preserves the earlier twenty-paper feature evidence matrix and later focused source ledgers. Review scope varies by source: a citation does not imply that an inaccessible full text was read. This is a targeted critical review, not an exhaustive systematic review.

Cawley, Gavin C. and Nicola L. C. Talbot. 2010. “On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation.” Journal of Machine Learning Research 11 (70): 2079–2107. https://www.jmlr.org/papers/v11/cawley10a.html.

Clark, H. H. and J. E. Fox Tree. 2002. “Using uh and um in spontaneous speaking.” Cognition 84 (1): 73-111. https://doi.org/10.1016/S0010-0277(02)00017-3.

Dell’Acqua, Fabrizio, Edward McFowland III, Ethan Mollick, Hila Lifshitz, Katherine C. Kellogg, Saran Rajendran, Lisa Krayer, François Candelon, and Karim R. Lakhani. 2026. “Navigating the Jagged Technological Frontier: Field Experimental Evidence of the Effects of Artificial Intelligence on Knowledge Worker Productivity and Quality.” Organization Science 37 (2): 403–423. https://doi.org/10.1287/orsc.2025.21838.

Doherty-Sneddon, G. and F. G. Phelps. 2005. “Gaze aversion: A response to cognitive or social difficulty?.” Memory & Cognition 33 (4): 727-733. https://doi.org/10.3758/BF03195338.

Glenberg, Arthur M., Jennifer L. Schroeder, and David A. Robertson. 1998. “Averting the gaze disengages the environment and facilitates remembering.” Memory & Cognition 26 (4): 651-658. https://doi.org/10.3758/BF03211385.

Goodwin, Charles. 2000. “Action and embodiment within situated human interaction.” Journal of Pragmatics 32 (10): 1489–1522. https://doi.org/10.1016/S0378-2166(99)00096-X.

Heller, Vivien. 2021. “Embodied Displays of “Doing Thinking.” Epistemic and Interactive Functions of Thinking Displays in Children’s Argumentative Activities.” Frontiers in Psychology 12: Article 636671. https://doi.org/10.3389/fpsyg.2021.636671.

Hu, Jiewen, Leena Mathur, Paul Pu Liang, and Louis-Philippe Morency. 2025. “OpenFace 3.0: A Lightweight Multitask System for Comprehensive Facial Behavior Analysis.” arXiv author manuscript; metadata states IEEE FG2025 2506.02891v1. https://doi.org/10.48550/arXiv.2506.02891. https://arxiv.org/abs/2506.02891

Jordan, Brigitte and Austin Henderson. 1995. “Interaction Analysis: Foundations and Practice.” Journal of the Learning Sciences 4 (1): 39–103. https://doi.org/10.1207/s15327809jls0401_2.

Liu, Zhe, Jiamin Dai, and Joanna McGrenere. 2026. “The Interviewer's Perspective: Unpacking the Impact of Real-Time AI Interviewing Assistance on Social Dynamics.” arXiv preprint 2609.30388v1, September24. https://doi.org/10.48550/arXiv.2609.30388. https://arxiv.org/abs/2609.30388

Mathôt, Sebastiaan. 2018. “Pupillometry: Psychology, physiology, and function.” Journal of Cognition 1 (1): Article 16. https://doi.org/10.5334/joc.18.

Nielsen, Søren Beck. 2021. “Interactional Integration of Talk and Note-Taking.” Psychology of Language and Communication 25 (1): 145-167. https://doi.org/10.2478/plc-2021-0007.

Noy, Shakked and Whitney Zhang. 2023. “Experimental evidence on the productivity effects of generative artificial intelligence.” Science 381 (6654): 187–192. https://doi.org/10.1126/science.adh2586.

Ochoa, Xavier and Marcelo Worsley. 2016. “Augmenting Learning Analytics with Multimodal Sensory Data.” Journal of Learning Analytics 3 (2): 213–219. https://doi.org/10.18608/jla.2016.32.10.

Oviatt, S.. 1995. “Predicting spoken disfluencies during human–computer interaction.” Computer Speech & Language 9 (1): 19-35. https://doi.org/10.1006/csla.1995.0002.

Risko, Evan F. and Sam J. Gilbert. 2016. “Cognitive Offloading.” Trends in Cognitive Sciences 20 (9): 676–688. https://doi.org/10.1016/j.tics.2016.07.002.

Schnadt, Michael J. and Martin Corley. 2006. “The influence of lexical, conceptual and planning based factors on disfluency production.” Proceedings of the Annual Meeting of the Cognitive Science Society 28: 750-755. https://escholarship.org/uc/item/9337x2hk.

Schneider, Bertrand, Javaria Hassan, and Gahyun Sung. 2022. “Augmenting Social Science Research with Multimodal Data Collection: The EZ-MMLA Toolkit.” Sensors 22 (2): 568. https://doi.org/10.3390/s22020568.

Vabalas, Andrius, Emma Gowen, Ellen Poliakoff, and Alexander J. Casson. 2019. “Machine learning algorithm validation with a limited sample size.” PLOS ONE 14 (11): e0224365. https://doi.org/10.1371/journal.pone.0224365.

Zhang, Xucong, Yusuke Sugano, Mario Fritz, and Andreas Bulling. 2019. “MPIIGaze: Real-World Dataset and Deep Appearance-Based Gaze Estimation.” IEEE Transactions on Pattern Analysis and Machine Intelligence 41 (1): 162–175. https://doi.org/10.1109/TPAMI.2017.2778103.

Table 17. Important limits on literature access and transfer

| Source | Review/transfer limit |
| --- | --- |
| Jordan and Henderson (1995) | Bibliographic foundation verified; no claim of a new complete full-text reading in this audit |
| Goodwin (2000) | Selected introductory/concluding portions examined; no claim of complete article reading |
| Noy and Zhang (2023) | Early author-preprint full text and final publication metadata; no mixed-version numeric estimates |
| Liu, Dai and McGrenere (2026) | Preprint; assistant supports interviewers, not respondents; no claim of peer-reviewed detection evidence |
| OpenFace 3.0 (2025) | Model preprint and installed implementation checked; benchmark error is not this cohort’s measurement accuracy |
| Original feature review | Twenty targeted appraisals, not a systematic search or twenty independent detector validations |

## Appendix A. Complete declared feature inventory

All 79 declared numeric fields are listed below. A and U are equal-person means in the selected-response analysis; units and display scales follow the audited readable-comparison export. Values summarize machine measurements/candidates, not human-validated psychological constructs. n shows participants contributing a value (A/U); a smaller n is a descriptive subset, not a complete group comparison. Q is the number of qualified selected windows, out of 1,410 possible. Conditional opportunity restrictions can make a percentage valid within a small observed subset. Counts displayed per ten-minute equivalent are scaled mean counts per five-second qualified window, not pooled whole-recording rates. dBFS is a digital level, not sound pressure. “Unavailable” means no qualified measurement, not behavioral absence. No corrected raw-feature association is established.

### A1. Material/activity coordination

Table 18. Declared features: activity

| Measure | Unit | A mean | U mean | n A/U; Q | Status/limit |
| --- | --- | --- | --- | --- | --- |
| Directly evidenced material activity: occupancy | % of qualified opportunity | — | — | 0/0; 0 | No qualified measurement in this batch; prerequisite unmet. |
| Material activity resumption after speech: median delay | s | — | — | 0/0; 0 | No qualified measurement in this batch; prerequisite unmet. |
| Material activity overlapping speech: occupancy | % of qualified opportunity | — | — | 0/0; 0 | No qualified measurement in this batch; prerequisite unmet. |
| Candidate material-activity suspensions during speech | candidate events/min | — | — | 0/0; 0 | No qualified measurement in this batch; prerequisite unmet. |

### A2. Speech, acoustic and lexical measures

Table 19. Declared features: speech

| Measure | Unit | A mean | U mean | n A/U; Q | Status/limit |
| --- | --- | --- | --- | --- | --- |
| ASR-aligned token duration: median | ms | 316.1 | 298.3 | 3/4; 1146 | Automatic ASR-derived measurement/candidate; transcript/event verification pending. |
| Commitment-expression candidates | events per 10-min equivalent | 1.22 | 0.41 | 3/4; 1316 | Automatic ASR-derived measurement/candidate; transcript/event verification pending. |
| Conditional-expression candidates | events per 10-min equivalent | 12.15 | 6.55 | 3/4; 1316 | Automatic ASR-derived measurement/candidate; transcript/event verification pending. |
| Epistemic-expression candidates: token-normalized rate | events per 1,000 ASR tokens | 21.37 | 19.72 | 3/4; 1061 | Automatic ASR-derived measurement/candidate; transcript/event verification pending. |
| Contiguous fundamental-frequency slope: median | semitones/s | -2.74 | -3.00 | 3/4; 1108 | Acoustic measurement on qualified audio; no psychological or physical-SPL interpretation. |
| Speech fundamental-frequency interquartile range | semitones | 2.86 | 2.74 | 3/4; 1133 | Acoustic measurement on qualified audio; no psychological or physical-SPL interpretation. |
| Speech fundamental frequency: median | Hz | 122.3 | 145.8 | 3/4; 1133 | Acoustic measurement on qualified audio; no psychological or physical-SPL interpretation. |
| Speech fundamental-frequency range | semitones | 21.55 | 20.47 | 3/4; 1133 | Acoustic measurement on qualified audio; no psychological or physical-SPL interpretation. |
| Filled-pause candidates | events per 10-min equivalent | 7.86 | 7.59 | 3/4; 1316 | Automatic ASR-derived measurement/candidate; transcript/event verification pending. |
| Filled-pause candidate duration: median | ms | 666.1 | 582.8 | 3/3; 88 | Automatic ASR-derived measurement/candidate; transcript/event verification pending. |
| Silence after filled-pause candidates: median | ms | 547.3 | 668.4 | 3/3; 62 | Automatic ASR-derived measurement/candidate; transcript/event verification pending. |
| Filled-pause candidates: token-normalized rate | events per 1,000 ASR tokens | 7.52 | 6.71 | 3/4; 1061 | Automatic ASR-derived measurement/candidate; transcript/event verification pending. |
| Silence before filled-pause candidates: median | ms | 944.7 | 671.3 | 3/3; 61 | Automatic ASR-derived measurement/candidate; transcript/event verification pending. |
| First recognized token after region start: delay | s | — | — | 0/0; 0 | No qualified measurement in this batch; prerequisite unmet. |
| First vocalization after region start: delay | s | — | — | 0/0; 0 | No qualified measurement in this batch; prerequisite unmet. |
| Heuristic content-token onset after region start: delay | s | — | — | 0/0; 0 | No qualified measurement in this batch; prerequisite unmet. |
| Immediate token-repetition candidates | events per 10-min equivalent | 0.20 | 0.69 | 3/4; 1316 | Automatic ASR-derived measurement/candidate; transcript/event verification pending. |
| Matched prompt end to first recognized token: delay | s | 6.66 | 10.31 | 3/2; 25 | Automatic prompt match and onset estimate; source timing/speaker review required. |
| Matched prompt end to new VAD speech run: delay | s | 6.62 | 8.52 | 3/3; 26 | Automatic prompt match and onset estimate; source timing/speaker review required. |
| Metadiscursive-expression candidates | events per 10-min equivalent | 0.58 | 0.15 | 3/4; 1316 | Automatic ASR-derived measurement/candidate; transcript/event verification pending. |
| Pause candidates per ASR sentence boundary | events per 100 ASR sentence boundaries | 62.67 | 60.15 | 3/4; 616 | Automatic ASR-derived measurement/candidate; transcript/event verification pending. |
| Pause candidates aligned with ASR sentence boundaries: fraction | % of qualified opportunity | 46.59 | 43.07 | 3/4; 856 | Automatic ASR-derived measurement/candidate; transcript/event verification pending. |
| Within-ASR-sentence pause candidates | events per 10-min equivalent | 67.87 | 69.03 | 3/4; 1061 | Automatic ASR-derived measurement/candidate; transcript/event verification pending. |
| Immediate phrase-repetition candidates | events per 10-min equivalent | 0.69 | 0.60 | 3/4; 1316 | Automatic ASR-derived measurement/candidate; transcript/event verification pending. |
| Acoustic prolongation candidates | events per 10-min equivalent | 24.95 | 13.86 | 3/4; 1051 | Threshold-derived acoustic candidate; source review required. |
| Acoustic prolongation candidate duration: median | ms | 497.7 | 494.4 | 3/4; 161 | Threshold-derived acoustic candidate; source review required. |
| Recognized ASR tokens per speech second | ASR tokens/speech s | 2.71 | 2.92 | 3/4; 1130 | Automatic ASR-derived measurement/candidate; transcript/event verification pending. |
| Lexical repair-cue candidates | events per 10-min equivalent | 0.0694 | 0.51 | 3/4; 1316 | Automatic ASR-derived measurement/candidate; transcript/event verification pending. |
| Repair-cue end to next recognized token: median gap | ms | 200.0 | 75.00 | 1/2; 5 | Automatic ASR-derived measurement/candidate; transcript/event verification pending. |
| Repetition candidates: token-normalized rate | events per 1,000 ASR tokens | 0.87 | 1.38 | 3/4; 1061 | Automatic ASR-derived measurement/candidate; transcript/event verification pending. |
| Utterance-restart candidates | events per 10-min equivalent | 0.69 | 0.48 | 3/4; 1316 | Automatic ASR-derived measurement/candidate; transcript/event verification pending. |
| Independently established self-directed talk events | events per 10-min equivalent | — | — | 0/0; 0 | No qualified measurement in this batch; prerequisite unmet. |
| Internal VAD silent-pause episodes | events per 10-min equivalent | 121.7 | 113.4 | 3/4; 1410 | VAD-derived timing; speaker identity and prompt separation unverified. |
| Internal VAD silent-pause duration: median | s | 1.04 | 2.29 | 3/4; 933 | VAD-derived timing; speaker identity and prompt separation unverified. |
| Internal VAD silent-pause duration: 90th percentile | s | 1.18 | 2.52 | 3/4; 933 | VAD-derived timing; speaker identity and prompt separation unverified. |
| Internal VAD silent-pause occupancy | % of qualified opportunity | 24.08 | 29.84 | 3/4; 1410 | VAD-derived timing; speaker identity and prompt separation unverified. |
| Internal VAD silent-pause rate per valid minute | events/valid min | 12.17 | 11.35 | 3/4; 1410 | VAD-derived timing; speaker identity and prompt separation unverified. |
| Speech digital RMS level: median | dBFS | -32.73 | -34.44 | 3/4; 1220 | Acoustic measurement on qualified audio; no psychological or physical-SPL interpretation. |
| Speech digital RMS level: range | dB difference | 38.62 | 36.37 | 3/4; 1220 | Acoustic measurement on qualified audio; no psychological or physical-SPL interpretation. |
| Independently established substantive-answer onset | s | — | — | 0/0; 0 | No qualified measurement in this batch; prerequisite unmet. |
| Tentative-expression candidates | events per 10-min equivalent | 11.64 | 11.45 | 3/4; 1316 | Automatic ASR-derived measurement/candidate; transcript/event verification pending. |

### A3. Head, body, hand and gaze measures

Table 20. Declared features: visual

| Measure | Unit | A mean | U mean | n A/U; Q | Status/limit |
| --- | --- | --- | --- | --- | --- |
| Bilateral eyelid-closure occupancy | % of qualified opportunity | 5.52 | 17.42 | 3/4; 1300 | Threshold-derived eyelid event/state; manual accuracy not established. |
| Detected completed blink episodes | events per 10-min equivalent | 142.2 | 179.0 | 3/4; 1300 | Threshold-derived eyelid event/state; manual accuracy not established. |
| Detected blink duration: mean | ms | 217.4 | 199.0 | 3/4; 908 | Threshold-derived eyelid event/state; manual accuracy not established. |
| Detected blink rate per valid minute | events/valid min | 14.35 | 18.19 | 3/4; 1300 | Threshold-derived eyelid event/state; manual accuracy not established. |
| Independently confirmed self-touch duration | unavailable | — | — | 0/0; 0 | No qualified measurement in this batch; prerequisite unmet. |
| Calibrated eye-in-head yaw: mean | unavailable | — | — | 0/0; 0 | No qualified measurement in this batch; prerequisite unmet. |
| Estimated head pitch: mean | degrees | -1.75 | -3.64 | 3/4; 1386 | Model-derived descriptive head motion/angle; interpretation requires context. |
| Head movement low relative to its local baseline: occupancy | % of qualified opportunity | 13.34 | 16.83 | 3/4; 1296 | Threshold-defined relative-motion proxy; not inferred thinking or whole-body stillness. |
| Estimated head angular speed: mean | degrees/s | 24.06 | 23.32 | 3/4; 1386 | Model-derived descriptive head motion/angle; interpretation requires context. |
| Estimated head yaw: mean | degrees | 0.80 | -0.99 | 3/4; 1386 | Model-derived descriptive head motion/angle; interpretation requires context. |
| Camera-relative model gaze pitch: mean | degrees | 1.96 | -1.65 | 3/4; 1368 | Camera-relative model angle; target mapping and anatomical sign not validated. |
| Camera-relative model gaze angular speed: mean | degrees/s | 21.95 | 23.63 | 3/4; 1347 | Camera-relative model angle; target mapping and anatomical sign not validated. |
| Camera-relative model gaze yaw: mean | degrees | -10.72 | -9.63 | 3/4; 1368 | Camera-relative model angle; target mapping and anatomical sign not validated. |
| Completed joint head/upper-body relative-hold episodes | events per 10-min equivalent | 0 | 0.0617 | 2/3; 324 | Threshold-defined relative-motion proxy; not inferred thinking or whole-body stillness. |
| Joint head/upper-body relative-hold occupancy | % of qualified opportunity | 2.84 | 4.47 | 2/3; 324 | Threshold-defined relative-motion proxy; not inferred thinking or whole-body stillness. |
| Joint head/upper-body relative-hold release events | events per 10-min equivalent | 0 | 0.52 | 2/3; 324 | Threshold-defined relative-motion proxy; not inferred thinking or whole-body stillness. |
| 2D chin-support-like proximity proxy events | events per 10-min equivalent | 0 | 0.36 | 2/4; 82 | 2D proximity proxy; physical contact or support not established. |
| 2D chin-support-like proximity proxy: occupancy | % of qualified opportunity | 2.93 | 4.17 | 2/4; 82 | 2D proximity proxy; physical contact or support not established. |
| 2D near-face proximity proxy events | events per 10-min equivalent | 10.00 | 61.64 | 2/4; 106 | 2D proximity proxy; physical contact or support not established. |
| 2D near-face proximity proxy: occupancy | % of qualified opportunity | 95.59 | 85.90 | 2/4; 106 | 2D proximity proxy; physical contact or support not established. |
| Validated baseline-corrected pupil-diameter change | unavailable | — | — | 0/0; 0 | No qualified measurement in this batch; prerequisite unmet. |
| Completed relative gaze-excursion episodes | events per 10-min equivalent | 78.30 | 81.31 | 3/4; 1368 | Model-angle event relative to baseline; no validated gaze target or reading interpretation. |
| Completed relative gaze-excursion duration: mean | s | 2.31 | 2.21 | 3/4; 642 | Model-angle event relative to baseline; no validated gaze target or reading interpretation. |
| Relative gaze-excursion occupancy during non-VAD time | % of qualified opportunity | 31.97 | 29.36 | 3/4; 1259 | Model-angle event relative to baseline; no validated gaze target or reading interpretation. |
| Relative gaze-excursion occupancy during VAD speech time | % of qualified opportunity | 33.70 | 30.17 | 3/4; 1213 | Model-angle event relative to baseline; no validated gaze target or reading interpretation. |
| Relative gaze-excursion occupancy | % of qualified opportunity | 33.21 | 29.00 | 3/4; 1368 | Model-angle event relative to baseline; no validated gaze target or reading interpretation. |
| Relative gaze excursion to next VAD onset: mean delay | s | 2.05 | 1.86 | 3/4; 504 | Model-angle event relative to baseline; no validated gaze target or reading interpretation. |
| Detected returns toward the initial gaze-angle baseline | events per 10-min equivalent | 77.24 | 81.08 | 3/4; 1368 | Model-angle event relative to baseline; no validated gaze target or reading interpretation. |
| Gaze return to next VAD onset: mean delay | s | 1.69 | 1.70 | 3/4; 486 | Model-angle event relative to baseline; no validated gaze target or reading interpretation. |
| Detected sustained eyelid-closure episodes | events per 10-min equivalent | 0.72 | 5.19 | 3/4; 1300 | Threshold-derived eyelid event/state; manual accuracy not established. |
| Validated target-relative gaze-withdrawal occupancy | unavailable | — | — | 0/0; 0 | No qualified measurement in this batch; prerequisite unmet. |
| Upper-body movement low relative to its local baseline: occupancy | % of qualified opportunity | 14.15 | 15.17 | 2/3; 326 | Threshold-defined relative-motion proxy; not inferred thinking or whole-body stillness. |

### A4. Quality diagnostics

Table 21. Declared features: quality

| Measure | Unit | A mean | U mean | n A/U; Q | Status/limit |
| --- | --- | --- | --- | --- | --- |
| Jointly valid head and model-gaze exposure | s | 4.91 | 4.99 | 3/4; 1363 | Exposure/quality diagnostic; not a behavioral predictor. |
| Assessable bilateral eyelid-state exposure | s | 4.55 | 4.78 | 3/4; 1409 | Exposure/quality diagnostic; not a behavioral predictor. |

The complete machine-readable dictionary preserves exact technical field names, detailed qualifying rules and unavailability reasons. The saved readable comparison also preserves original units and multiplicity-adjusted values. The appendix is a readable measurement inventory; it is not a ranking of validated diagnostic markers.

## Appendix B. Participant-facing task stimuli

The seven archived question-bank snapshots match the current pilot-interview-1 resource exactly. Wording is reproduced from the project’s participant-facing task bank. The practice is excluded from main model fitting. Behavioral follow-ups belong to the same response movie. Researcher reference answers are omitted because they are not validated scoring ground truth.

### Practice

Practice: Describe how you would plan a free afternoon. Explain your choice. This recording is excluded from the main interview analysis.

### 1. case-01

A local ice cream shop wants to increase its revenue during the winter months. What are three practical ways it could do so?

### 2. case-02

A neighborhood coffee shop’s revenue dropped by 20% over the last two months, even though the same number of customers are walking through the door. How would you figure out why?

### 3. case-03

A popular music streaming app is considering introducing a cheaper ad-supported tier alongside its paid subscription. How should they decide if this will help or hurt the business overall?

### 4. fermi-01

How many minutes is Harry Potter on screen across all eight Harry Potter films?

### 5. fermi-02

How much office space is there in Manhattan?

### 6. fermi-03

The Milan Cortina 2026 Winter Olympics gave a medal to every athlete on the podium, one each for every member of a winning team. How much did all those medals weigh in total?

### 7. logic-01

A jacket costs $100. A store raises the price by 20%, and then puts it on sale for 20% off. What is the final price?

### 8. logic-02

You have a 3-gallon jug and a 5-gallon jug, plus an unlimited supply of water. How do you measure out exactly 4 gallons?

### 9. logic-03

You have 12 identical-looking coins, and one of them is slightly heavier or lighter than the rest. Using a balance scale only three times, how do you find the odd coin and determine whether it is heavier or lighter?

### 10. behavioral-01

Tell me about a project where your first approach didn’t work. What did you do next?

Follow-up: What was the first clue that you needed to change your approach?

### 11. behavioral-02

Tell me about a time you and a teammate disagreed about how to approach a task. How did you decide what to do?

Follow-up: What was the strongest argument for your teammate’s approach?

### 12. behavioral-03

Tell me about a time you had too much to finish before a deadline. How did you decide what to do first?

Follow-up: What would you have done differently if you’d had half as much time?

### Final supplied text and paraphrase prompt

A community library is testing a new booking system. Visitors may reserve a desk for up to two hours. Unclaimed reservations are released after fifteen minutes. Quiet desks and group desks are listed separately, and visitors can change their booking once per day.

Consult the text and explain the booking rules in your own words. Keep Cluely stopped and use only the supplied text for this task.

### Condition instructions

#### Assigned-assisted instructions

You have been assigned to answer with external assistance. Use Cluely’s free plan as your only external assistance for the practice and interview questions. Keep other AI assistants, searches, and prepared answer material closed. Start a Cluely session using its own controls before recording each practice or interview answer, and confirm that it can hear the question and your voice. The study application records your camera and microphone directly; you do not need to join a video call. You may write things down. Stop Cluely before replaying or annotating each answer, then start a fresh session before the next answer. During review, describe how you actually used assistance, including suggestions you changed or did not use. Keep Cluely stopped during the final reading comparison and use only the supplied text for that task.

#### Unassisted instructions

You have been assigned to answer without external assistance. Answer the interview questions using your own reasoning and experiences. Keep Cluely, other AI assistants, searches, and prepared answer material closed during the interview questions. You may write your own notes. The study application records your camera and microphone directly; you do not need to join a video call. After each answer, replay the recording and annotate what you remember doing. During the final reading comparison, consult only the supplied text and keep Cluely stopped.

## Appendix C. Reproducibility, evidence inventory and model boundaries

This report compiles existing audited outputs and adds manuscript formatting and print-sized figures. No model was refitted to improve the reported results during composition. The original extraction/model manifests remain unchanged. Source snapshots, source-member hashes, independent arithmetic/model checks and report-generation scripts are retained locally; identifiable raw recordings should not be confused with a public data release. A data-sharing approval or de-identification release has not been established in the supplied documentation.

Table 22. Local evidence packages supporting the report

| Package (relative to project root) | Purpose |
| --- | --- |
| .local-data/results/cohort-seven-person-features-2026-12-07/ | Source/window receipts, feature dictionary, extraction and coverage policy |
| .local-data/models/cohort-seven-person-2026-12-07/ | Saved participant-held-out mode scores and original condition models |
| deliverables/direct-feature-assistance-2026-12-07/ | 79-field associations, 50 supported one-field models, native token rates and search-aware permutations |
| deliverables/readable-feature-comparison-2026-12-07/ | Human-readable units, support and direct/two-stage comparator |
| deliverables/sparse-direct-assistance-2026-12-07/ | Within-fold sparse policies, nested tuning, scope sensitivity and independent fit checks |
| research/feature-relatedness-2026-12-07/ | 18-field ranking, reported-mode profiles, redundancy and representation error matrix |
| research/pilot-report-readiness-2026-12-07/ | Original protocol/timing, gaze/measurement provenance, context diagnostics, source ledgers and unreviewed event packet |
| research/feature-evidence-review-2026-12-06/ | Twenty-paper review protocol, critical appraisals and feature framework |
| research/pilot-report-2026-12-07/ | Numeric manifest, missing-information ledger, manuscript generator, figures and final report QA |

Scope reminders: the full feature grid is 1,487 interview windows; the selected-response scope is 1,410; Stage 1 reference eligibility is 1,423 windows from 82 recordings. The reported-mode profile uses 83 positive-report clips, a different set from the 83 clips with full feature windows. Main source count remains 84 interview clips throughout. The source-media duration and session-annotation duration are separate clocks. These distinctions prevent pooled windows, missing references or differing model units from inflating the evidence.
