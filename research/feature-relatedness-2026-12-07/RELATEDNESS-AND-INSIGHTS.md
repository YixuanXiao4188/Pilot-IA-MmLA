# Feature relatedness and three linked research questions

7 December 2026 · exploratory seven-participant follow-up

## Executive Summary

Ranking individual features is a useful pilot result. The earlier 18-versus-fewer-feature comparison shows that those fixed models behaved differently, but it cannot identify which descriptors are unrelated. Some may be weak marginal markers, some duplicate other measurements, some depend on task/scope, and some may matter through relationships not captured by one-feature linear models.

This follow-up adds (1) an explicit 18-feature marginal ranking, prediction and training-selection stability table; (2)a six-mode participant-report profile analysis; (3)a descriptive redundancy map; and (4)a research-insight map linking behavior, reports and assigned condition. Original extraction and ML outputs are preserved.

The strongest observed raw-feature separation is concentrated in conditional-expression candidates and camera-relative gaze pitch. Twelve of 18 never enter any saved training fold's top3, but that is not proof of irrelevance. Three feature pairs are highly correlated in these seven people. Reported choosing-wording time is higher in the assisted group, while reported working-out time is lower. None of these findings establishes a population effect, psychological mechanism or actual AI-use detector.

## 1. What ranking measures

Primary scope: 1,410 automatically selected interview response windows, summarized to recordings and then equal-recording participant means;3 assisted and4 unassisted people. The primary descriptor is100×absolute rank-biserial separation, a standard sample effect expressed on a 0–100 scale.100 means all observed cross-group values are ordered in one direction;0 means no net directional ordering. It is NOT accuracy, confidence or the probability a feature is genuine. The 12 cross-group orderings reuse 7 people, not 12 independent observations.

Relatedness is not a single universal notion. Here we keep separate:

- Marginal observed condition association: raw feature ordering in the seven people.
- Predictive evidence: saved single-feature person-held-out predictions from training only on the other people.
- Selection stability: how often a feature enters the saved training-only top3; lexical tie-breaking and small samples affect that frequency.
- Redundancy: relationships among predictors, computed without condition labels.
- Conditional incremental usefulness: improvement beyond other predictors; not established by this ranking.

Low marginal separation does not rule out nonlinear, conditional or temporal utility. High separation may reflect setup/person/task confounding. All original 63-feature family corrected mean-difference tests remain unconfirmed. Those p-values test absolute group-mean differences, not the rank statistic, and were not silently reassigned to a smaller eighteen-test family.

Utility is target-specific: a feature weak for assigned-condition separation may still help describe an observable episode or recognize a reported mode. Do not discard a measurement from the dataset or mode-analysis branch solely because it ranks low for condition. A zero rank-separation score can also accompany a nonzero group mean difference when individual values balance in their ordering but one extreme value shifts the average.

## 2. All eighteen ranked features

| Tied rank | Feature | Observed rank separation /100 | Single-feature LOPO correct | Training top3 selection /7 |
|---:|---|---:|---:|---:|
| 1 | 条件表达候选次数 | 100.0 | 5/7 | 7/7 |
| 1 | 相机相对视线俯仰角 | 100.0 | 4/7 | 7/7 |
| 3 | 紧邻词重复次数 | 50.0 | 6/7 | 4/7 |
| 3 | 头部相对低运动占比 | 50.0 | 2/7 | 1/7 |
| 3 | 相机相对视线偏航角 | 50.0 | 2/7 | 1/7 |
| 6 | 内部静音停顿占比 | 33.3 | 0/7 | 1/7 |
| 6 | 模型视线角度变化速度 | 33.3 | 2/7 | 0/7 |
| 8 | 内部静音停顿次数 | 16.7 | 1/7 | 0/7 |
| 8 | 内部静音停顿率 | 16.7 | 1/7 | 0/7 |
| 8 | 头部俯仰角 | 16.7 | 1/7 | 0/7 |
| 8 | 头部偏航角 | 16.7 | 1/7 | 0/7 |
| 8 | 视线返回初始角度基线次数 | 16.7 | 0/7 | 0/7 |
| 13 | 紧邻短语重复次数 | 0.0 | 1/7 | 0/7 |
| 13 | 试探表达候选次数 | 0.0 | 0/7 | 0/7 |
| 13 | 头部角速度 | 0.0 | 0/7 | 0/7 |
| 13 | 完整相对视线偏离次数 | 0.0 | 0/7 | 0/7 |
| 13 | 非VAD语音时的视线偏离占比 | 0.0 | 0/7 | 0/7 |
| 13 | 相对视线偏离占比 | 0.0 | 1/7 | 0/7 |

![Observed separation and leave-one-person descriptive ranges](feature_rank_separation.png)

The score explains an observed ordering, while a model must learn its scale/direction/decision rule from only six other people. Complete sample ordering therefore does not imply seven correct held-out predictions. The chart's ranges omit each person in turn; they are not confidence intervals.

Candidatepriority is concentrated, rather than uniquely validated: conditional candidates and gaze pitch enter all seven top-3 training sets; immediate repetitions enter four. Only six distinct descriptors enter any top-3 set, and twelve do not. This is internal prioritization, not seven independent replications or proof that the other twelve carry no information. Repetition is based on only seven unverified machine events.

Scope matters: conditional candidates score100 in the selected response summaries but66.7 in full1487-window summaries; head speed scores 0 versus 33.3. A zero in one population is not a universal behavioral null. Automatic prompt matching is not validated speaker separation, and the strongest-looking scope is not selected as confirmation.

## 3. Some descriptors overlap rather than add independent evidence

| Pair | Spearman correlation across 7 people | Interpretation |
|---|---:|---|
| Internal pause count / pause rate | 1.000 | Nearly the same ordering under fixed 5 s windows and almost constant valid exposure. |
| Non-VAD excursion fraction / overall gaze occupancy | 1.000 | Closely overlapping summaries here, with distinct opportunity denominators. |
| Gaze excursion count / baseline-return count | .964 | Closely coupled event summaries. |
| Head speed / gaze speed | .750 | Co-varying coarse motion summaries; not eye-in-head or psychological causation. |

Only 3 of 153 pairs haveabsolute Spearman≥.9, so we cannot call all eighteen redundant. Adding highly correlated descriptors can alter weighting/regularization without adding independent evidence. This helps explain why more columns need not improve prediction, but it does not identify the sole cause of the old 1/7 result. See[reproducible pair matrix](redundancy/README.md) and[correlated-importance cautions](https://scikit-learn.org/stable/auto_examples/inspection/plot_permutation_importance_multicollinear.html).

A defensible pilot finding is: **exploratory condition separation and training-fold selections were concentrated in a compact subset, while several additional descriptors carried overlapping information and a larger fixed model generalized poorly.** Do not rewrite it as“the other features are unrelated to behavior/assistance.”

## 4. Strand A: reported modes and assigned condition

This new analysis uses the six protocol reports themselves, not predicted modes and not private-cognition truth. Each recording's denominator is the union of time covered by those six modes only. Custom-only and uncertainty-only time is excluded and separately retained; overlap between protocol modes is allowed. Recording profiles are averaged equally within person and then across people.

| Participant-reported mode | Assisted | Unassisted |
|---|---:|---:|
| Taking in information | 20.87% | 21.24% |
| Remembering information | 0.00% | 8.97% |
| Working out an answer | 12.97% | 34.28% |
| Choosing wording | 30.73% | 10.82% |
| Following existing wording | 29.59% | 19.59% |
| Mixed activity | 6.11% | 13.15% |

![Individual retrospective mode profiles](reported_mode_profiles.png)

The largest contrasts are reported wording(+19.91percentagepoints) and working-out(−21.31points). All three assisted participants report more choosing-wording than all four unassisted participants in this cohort. However the minimum six-mode adjustedp is.343, and these retrospective categories, report delays and individual use styles limit interpretation. These are six-mode-conditioned report shares, not percentages of verified cognitive time or necessarily all recorded time. Do not say assisted people“think less” or“do not remember.”

The pattern motivates a generated hypothesis about a shift in the work participants report—from constructing an answer toward selecting/formulating wording. Alternative explanations include expectations, interpretation of the codebook, retrospective delay, item mix and omitted custom-only episodes. Some custom accounts describe using AI-provided structure while personally working out/wording an answer; those accounts are qualitative leads, not verified uptake events.

Following existing wording is not unique to the assigned-assisted group. P01, assigned-unassisted, reports54.11%, higher than every assisted participant. Actual compliance is unverified, so this is a counterexample to a simple label–assignment association, not proof of what P01 was reading. A close episode analysis should establish the observable context.

A fixed six-profile L2 reference classifier gives5/7(assisted2/3,unassisted3/4). It requires participant reports after recording; it is not an automatic video model or an oracle. Its83nonempty report profiles are not the same83recordings as the feature-grid analysis: the report set includes a short Fermi clip but excludes the entirely unreported P07behavioral-03. Custom labels were not predictors or denominator cues. Full methods, sensitivities and independent replay are in[reported-modes/README-ZH.md](reported-modes/README-ZH.md).

## 5. Strand B: measured behavior and assigned condition

The eighteen-feature ranking and existing direct pipelines address this strand. We measure gaze/posture/speech descriptors and ask whether their distributions or prediction rules differ by assigned condition. No report category is needed as an intermediate predictor.

The current observations support prioritizing a few descriptors and checking their sources. They do not establish that high-ranking cues are assistance-specific: camera-relative pitch can reflect layout/person/model offsets, and conditional-word counts depend on speaker attribution, ASR and task genre. The all-raw direct18model scored1/7; training-only sparse models improved to3/7on full windows and5/7in the response-window sensitivity. Scope differences and repeated exploration prevent a global winner claim.

## 6. A necessary bridge: measured behavior and reported modes

These two strands become scientifically more informative when we test where the measurements and reports agree or diverge. The existing feature-to-mode classifier is one approach, but weak cross-person classification need not exhaust the question.

A bounded next analysis should preselect a few relationships, such as silent-pause fraction versus working-out reports, conditional wording versus wording/working-out reports, and gaze excursions during versus outside speech. Calculate contrasts within each person on genuinely report-assessable, measurement-qualified time; summarize people rather than treating windows as independent samples. Preserve overlaps, unknown time, missing modalities and individual report style. Report supported people for each mode. Across-person correlations alone can simply reproduce assignment or personal styles.

This bridge is an empirical alignment/convergent-evidence question, not a way to label silent periods as planning or to convert observable features into a mental-state gold standard. Source-audio validation and observable phase boundaries should precede mechanistic claims.

## 7. More findings and insights to develop

| Research question | Already found | Next bounded attempt | Rival explanation / boundary |
|---|---|---|---|
| Which raw descriptors merit priority? | Ranking/stability table completed; a few dominate observed rank separation. | Validate source events/geometry and test a small prespecified representation on new people. | Weak sample associations and setup cues are not confirmed markers. |
| Does assistance relate to reported work allocation? | More wording and less working-out reported; six-mode table completed. | Inspect matched task episodes and custom structure/paraphrase accounts, including discordant cases. | Report style/delay and expectations; not direct thinking quantity. |
| Are effects task-specific? | Conditional-rate ordering reverses:case/behavioral versusFermi/logic. | Inspect verified assumptions/scenario wording in the same questions; keep words/opportunity normalization. | Fixed order,item,ASR,prompt speech,personal language. |
| Is gaze orientation a task/setup measure? | Interviewgap3.61°,final-taskgap1.68°; reading-referencedcontrast sensitive toP05. | Source-frame geometry/quality checks now; calibrated/randomized layout in a future collection. | Finalreading is not pretreatment calibration; no screen-target map. |
| Is gaze direction different from looking-away dynamics? | Meanpitch rankshigh; excursioncount/occupancy havezeronetconditionorderinghere. | Separate absolute orientation from time-varying excursions in calibrated task/phase comparisons. | A high camera-angle association can be a setup cue; zero marginal dynamic ordering is not proof of no within-person effect. |
| Do behavior and report modes align within people? | Current global mode recognition is weak; the representations remain distinct. | Preselect2–3feature/report contrasts with person-level summaries and explicit known-time gates. | Global association can be driven by group/individual style; report is not private-cognition truth. |
| Is timing more informative than averages? | Event tracks and speech-conditioned gaze descriptors exist. | Inspect gaze/pause/speech-onset sequences in a declared case sample, with matched valid opportunities and counterexamples. | Prompt audio,autocorrelation,window boundaries and10s annotation UI. |
| Do modalities contribute independent information? | Three strong redundant pairs; sparse training selections and modality-specific descriptors documented. | A limited speech-only/visual-only/fused comparison on common support, all fitting/selection inside training people. | High correlation does not mean useless; eighteen versus fewer changes regularization geometry. |
| What do model errors reveal? | Same5/7headline results miss different people; case matrix below. | Analyze P01/P04/P05 episodes with source context, preserving failed and contradictory cases. | Do not choose anOR/fusion rule after seeing their answers and call it validated. |
| How does instrument design shape apparent modes? | Uneven delay and≈82%near10s cap established in protocol audit. | Compare report boundaries with observed events; merge adjacent same-label intervals only as an explicit derived representation. | UI durations are not natural cognitive episodes; completion is not reliability. |

## 8. Same accuracy can hide different failures

[representation_case_matrix.csv](representation_case_matrix.csv) preserves all seven people for the raw-response sparse model, the retrospective-report reference and the original predicted-mode pipeline. Each gives5/7, but their mistakes differ:

- Raw-response sparse model misclassifies P01 and P05.
- Retrospective-report reference misclassifies P01 and P04.
- Original predicted-mode pipeline misclassifies P04 and P05.

P01's high following report is a useful context/interpretation case; P04 and P05 can help inspect why different representations retain or lose different information. The pipelines use different source/time populations and features, so these are descriptive error cases, not a superiority test or evidence that a test-selected ensemble will work. No new fusion model was trained.

## 9. What the report can credibly say

A stronger report is organized around **work allocation in participant accounts; prioritized and overlapping behavioral measurements; and context-dependent alignment/generalization**. Classification accuracy is one outcome among these.

Suggested finding statement: **In this exploratory seven-person pilot, observed condition separation was concentrated in a small subset of measured descriptors. Participant accounts also differed in the relative emphasis on wording and answer construction. These patterns were sensitive to context and reporting assumptions and did not establish reliable assistance-specific markers or causal cognitive changes.**

All model targets here are recorded assigned condition, not independently verified actual AI use. All new analyses are exploratory after prior inspection of the same people. More findings should come from theory-linked comparisons, source verification and disconfirming cases—not from searching correlations/models until some look strong.

## Sources and reproduction

- [Ranking code](ranking/rank_features.py),[complete18table](ranking/18项特征相关性排序.csv),[LOOranks](ranking/leave_one_person_ranks.csv),[independent audit](ranking/independent_ranking_audit.json).
- [Reported-mode source analysis](reported-modes/analyze_reported_modes.py),[mode table](reported-modes/mode_associations.csv),[person profiles](reported-modes/participant_mode_profiles.csv),[independent original-interval audit](reported-modes/independent_mode_audit.json).
- [Redundancy analysis](redundancy/README.md) with pair matrix and independent arithmetic checks.
- [Figure/error-case code](make_figures_and_cases.py).
- [Earlier full report-readiness audit](../pilot-report-readiness-2026-12-07/PILOT-REPORT-READINESS.md),including context diagnostics, foundations and source-event verification packet.
