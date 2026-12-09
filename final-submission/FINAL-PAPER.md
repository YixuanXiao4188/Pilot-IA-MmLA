# AI Assistance in Mock Interviews: A Multimodal Pilot

Joey Shao, Joseph Zhao, Luke de Souza, and Yixuan Xiao

## Abstract

Can camera and microphone recordings help explain how people construct an interview answer when AI assistance is available? Seven participants answered twelve mock-interview questions and described their activities while replaying the recordings. Three were assigned AI assistance and four answered without it. All 20 core measurements met our quality rules in 90.2% of selected five-second windows. Assisted participants reported spending more time choosing wording and less time working out answers. Neither difference survived correction for multiple comparisons. Language patterns varied by question type, and one unassisted participant reported the most time following existing wording. Two models each classified five of seven participants correctly, compared with four for an always-unassisted prediction. They identified different assisted participants. The pilot provides a reusable measurement pipeline and shows why future studies need to record when people actually see and use suggestions before drawing conclusions about AI use from their behavior.

**Author Keywords:** Multimodal learning analytics; interaction analysis; AI assistance; participant-held-out validation

**CCS Concepts:** Human-centered computing -> Empirical studies in HCI.

## Introduction and research questions

An interview answer can combine a respondent's own work with external support. If the answer is used to judge that person's ability, understanding how it was produced matters. Our long-term motivation is to investigate observable evidence of undisclosed assistance. We first need to establish which signals are measurable and whether their interpretation survives basic contextual checks.

We asked three questions about assigned assistance in a self-guided mock interview.

**RQ1. Measurement.** Which speech, language and visual measurements meet our quality rules?

**RQ2. Behavior.** How do reported activities and observed behaviors differ across the two assigned conditions?

**RQ3. Prediction.** Can compact models recognize reported activities and predict the condition of a new participant, either directly from behavior or through predicted activities?

The prediction target was the condition assigned to each participant. The recordings did not establish when participants saw or used individual AI suggestions.

## Background and analytical rationale

Heller analyzes public displays of thinking through embodied conduct; Nielsen examines how talk and note-taking overlap, stop and resume [4,7]. These studies motivate gaze, posture, speech and intermittency measurements, while requiring interpretation in sequence and context. They do not validate our six report categories or make a pause a direct measure of thought. Interaction analysis (IA) informs our measurement design; detailed interaction-analytic episode studies remain unfinished.

Multimodal learning analytics (MMLA) motivates combining synchronized sensory streams, while EZ-MMLA demonstrates accessible tools and their measurement limits [8,12]. We therefore use feature-level fusion: align interpretable speech, lexical and visual descriptors, retain validity masks, and standardize within training folds. This custom offline pipeline is not an unchanged EZ-MMLA deployment. Speech-disfluency research makes pauses and lexical candidates worth inspecting, without giving them a single cause [2]. Cognitive offloading and task-dependent AI-work results motivate a redistribution hypothesis, rather than equating assistance with less thinking [3,9].

The classifier choice follows the sample size. Each outer fold has six training participants. We use L2-regularized logistic models, drawing on ridge logistic regression's coefficient-shrinkage rationale [6], rather than fitting a new deep condition classifier. The extractors themselves include pretrained neural models. Independent sigmoid outputs allow overlapping activities; a mutually exclusive softmax would impose a different target. Summarizing score sequences preserves limited temporal variation without fitting a high-capacity sequence model.

Validation must match predictions for a new person. Saeb et al. show how record-wise splits can exploit person identity [10]. We hold out entire participants and repeat preprocessing, selection and tuning inside the training data, following nested-validation work [13,14]. These precautions do not undo earlier feature development or repeated inspection of this cohort, a remaining model-selection concern [1]. We report class-specific errors and precision/recall because overall accuracy can conceal rare-class failures [11].

## Methods

### Working hypothesis

We expected access to external suggestions to shift some effort from working out an answer to choosing how to express it. If participants could distinguish these activities during replay, their reports might also help explain differences between conditions. We had no dated, preregistered hypothesis. We therefore treat these expectations as exploratory.

### Participants, interview and replay

Seven participant IDs appear in the corpus: three researcher-assigned to Cluely assistance and four assigned no external assistance. Each completed the same twelve questions in fixed order: three case, three estimation, three logic and three behavioral questions. Both groups could write notes. The app presented prompts, recorded camera/microphone data and offered replay annotation. A final reading-and-paraphrasing task followed the interview. There are 84 interview responses totaling 127.43 media minutes, within 105 movies including practice and device checks. External randomization is undocumented.

Participants could mark taking in information, remembering, working out an answer, choosing wording, following existing wording and mixed activity. Reports could overlap; custom and uncertainty categories were also available. The editor capped each interval at ten seconds. Reviewed-time coverage reached 96.31%, but 678 of 827 intervals lasted at least 9.9 seconds. Annotation delays varied from seconds to days. Coverage therefore does not establish accurate boundaries or shared category meanings.

### Feature extraction and analysis

The offline pipeline uses Silero voice-activity detection, Praat/Parselmouth acoustics, time-aligned automatic speech recognition (ASR) with faster-whisper, lexical rules, MediaPipe descriptors and OpenFace 3.0 gaze estimates [5]. Five-second features require feature-specific visibility or opportunity. Missing measurements remain missing. Of 79 numeric fields, 64 have behavioral observations, 13 lack qualified measurements and two are quality diagnostics. The original models use eighteen pause, lexical and head/gaze inputs. A separate 20-field core describes availability. Camera-relative gaze has no calibrated screen target or cohort-specific angular-accuracy reference.

Stage 1 fits six independent L2 sigmoid models to soft reported-occupancy targets, with C = 1. A window needs four of five seconds of known report exposure. Of 1,487 full interview windows, 1,423 from 82 recordings enter mode fitting; the other 64 are excluded, not treated as negative. Each recording contributes total weight one. Stage 2 uses each mode sequence's mean, standard deviation and mean adjacent absolute change, yielding eighteen descriptors. A second L2 logistic model (C = 1) predicts condition. Nested participant cross-fitting keeps held-out reports out of their mode generator.

Direct models aggregate qualified windows within responses and responses within people. We compare all eighteen inputs with training-fold selection of one to three. A nested variant chooses k in {1,2,3} and C in {0.01,0.1,1}; imputation and scaling also exclude the held-out person. A later automatic prompt-region mask retains 1,410 selected-response windows. It is a source-scope sensitivity analysis, not verified diarization. Descriptive group means weight participants equally. Exact label permutations enumerate all 35 assignments of three of seven people; these are exploratory exchangeability references, not causal randomization tests. We apply separate multiple-testing corrections to reported-mode and raw-feature comparisons.

## Preliminary results

### RQ1. Measurement coverage

Twenty fields jointly qualify in 1,272 of 1,410 selected windows (90.2%). This establishes availability under our rules, not 90.2% measurement accuracy. The original eighteen model inputs are jointly complete in only 76.2% of selected windows. Conditional body/hand measures have fewer opportunities. Pupil response, target-specific gaze and several semantic onsets remain unavailable.

### RQ2. Reported activities and behavior

The largest reported shifts are +19.91 percentage points for wording and -21.31 for working-out (Table 1). No mode contrast survives six-mode correction; wording BH q = .3429. P01, assigned unassisted, nevertheless reports the most following-existing-wording time (54.11%); this label does not uniquely identify the assigned-assisted group. The original conditional-count descriptor in selected windows and gaze pitch completely separate the observed group ranks, yet single-feature held-out classifiers reach only 5/7 and 4/7. This count descriptor differs from Table 1's task-specific token rates. Rank separation is not prediction accuracy, and no raw-feature comparison survives its correction.

Measure and unit | A | U
--- | ---: | ---:
Choosing wording, reported % | 30.73 | 10.82
Working out, reported % | 12.97 | 34.28
Interview gaze pitch, degrees | +1.96 | -1.65
Conditional candidates / 1,000 tokens, Fermi | 10.76 | 1.53
Conditional candidates / 1,000 tokens, case | 5.76 | 8.61

**Table 1.** Participant-weighted means for assisted (A, n = 3) and unassisted (U, n = 4) groups. Percentages use time labeled with the six protocol activities.

Context challenges a general behavioral signature. Conditional-language ordering reverses between estimation/logic and case/behavioral questions. The 3.61-degree interview gaze gap also has a 1.68-degree counterpart in the final task. The between-group contrast in interview-minus-final change is +1.93 degrees; omitting P05 changes that contrast to -0.10 degrees. We retain P05. This sensitivity concerns the change contrast, not the raw interview gap, and does not identify a psychological mechanism.

### RQ3. Predicting activity and condition

The six models struggled to recognize reported activities. Lowering only the prediction cutoff from .5 to .3 raises taking-in recall from 6.9% to 39.2%, with 37.1% precision at .3; remembering recall stays zero. All six modes have worse cross-entropy than training-frequency priors. Stage 2 still uses continuous scores.

Both the two-stage model and the sparse selected-response model classified five of seven people correctly, compared with four for always predicting unassisted. The former identified one of three assisted participants and the latter identified two (Table 2). The all-eighteen direct model fits all six training people in every fold but generalizes poorly. Sparsity improves full-window results from 1/7 to 3/7; its best 5/7 result uses selected-response windows. Neither 5/7 result establishes a validated detector.

Model and scope | Correct | A found | U correct
--- | ---: | ---: | ---:
Always predict U | 4/7 | 0/3 | 4/4
Predicted modes, full | 5/7 | 1/3 | 4/4
Direct 18, selected | 1/7 | 0/3 | 1/4
Sparse nested, full | 3/7 | 0/3 | 3/4
Sparse nested, selected | 5/7 | 2/3 | 3/4

**Table 2.** Condition predictions for seven held-out participants at a cutoff of 0.5. A and U denote the assigned groups. Selected windows use the automatic prompt-region mask.

## Discussion and future work

The results change what the detection goal requires. More reported wording is compatible with adapting external material, but the unassisted following case prevents a simple label-to-AI interpretation. Task reversals and the final-task gaze contrast show why a visually plausible cue needs contextual checks. Weak mode recognition also means that a successful condition decision cannot validate the intermediate scores as cognitive modes. We have not demonstrated a benefit from inserting that representation.

The next iteration should connect transcripts, visible conduct and reports in synchronized IA cases, especially where they disagree. Record actual suggestion exposure and uptake, register screen geometry, counterbalance task order and collect a within-person comparison where feasible. Independently review the 117 lexical candidates and sample non-events to estimate missed events. Then freeze a compact model and test new participants. Pupil response needs validated diameter measurements and lighting/baseline controls. Other researchers can reuse the extraction/qualification code, inspect the real seven-person example and adapt the reference checks to their own tasks; the current thresholds should not be transferred as validated settings.

## Limitations

Seven people in one condition each cannot establish broad generalization or causal effects. More windows do not increase that independent sample. Fixed item order mixes task with practice and fatigue; repeated cohort inspection limits the evaluation. ASR, gaze, lexical-event accuracy and independent report coding remain unvalidated, and answer quality was not scored. The final task is neither a pretreatment nor calibrated gaze baseline. The app included a consent gate, but recruitment, demographic and formal ethical-review details were not established in the available records. Assigned condition remains different from verified use.

## Conclusion

This pilot delivers an implemented multimodal pipeline and a more specific account of its limits. Substantial features are computable, reported activity and measured behavior yield contextual hypotheses, and the two modeling routes expose a weak recognition step. These findings support a better-controlled follow-up study, while reliable detection of actual AI use remains unestablished.

## References

[1] Gavin C. Cawley, Nicola L. C. Talbot. 2010. On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation. Journal of Machine Learning Research 11 (70): 2079–2107. https://www.jmlr.org/papers/v11/cawley10a.html

[2] H. H. Clark, J. E. Fox Tree. 2002. Using uh and um in spontaneous speaking. Cognition 84 (1): 73-111. https://doi.org/10.1016/S0010-0277(02)00017-3

[3] Fabrizio Dell'Acqua et al. 2026. Navigating the Jagged Technological Frontier: Field Experimental Evidence of the Effects of Artificial Intelligence on Knowledge Worker Productivity and Quality. Organization Science 37 (2): 403–423. https://doi.org/10.1287/orsc.2025.21838

[4] Vivien Heller. 2021. Embodied Displays of “Doing Thinking.” Epistemic and Interactive Functions of Thinking Displays in Children's Argumentative Activities. Frontiers in Psychology 12: Article 636671. https://doi.org/10.3389/fpsyg.2021.636671

[5] Jiewen Hu et al. 2025. OpenFace 3.0: A Lightweight Multitask System for Comprehensive Facial Behavior Analysis. arXiv:2506.02891v1. https://doi.org/10.48550/arXiv.2506.02891

[6] S. le Cessie, J. C. van Houwelingen. 1992. Ridge Estimators in Logistic Regression. Journal of the Royal Statistical Society Series C: Applied Statistics 41(1):191-201. https://doi.org/10.2307/2347628

[7] Søren Beck Nielsen. 2021. Interactional Integration of Talk and Note-Taking. Psychology of Language and Communication 25 (1): 145-167. https://doi.org/10.2478/plc-2021-0007

[8] Xavier Ochoa, Marcelo Worsley. 2016. Augmenting Learning Analytics with Multimodal Sensory Data. Journal of Learning Analytics 3 (2): 213–219. https://doi.org/10.18608/jla.2016.32.10

[9] Evan F. Risko, Sam J. Gilbert. 2016. Cognitive Offloading. Trends in Cognitive Sciences 20 (9): 676–688. https://doi.org/10.1016/j.tics.2016.07.004

[10] Sohrab Saeb et al. 2017. The need to approximate the use-case in clinical machine learning. GigaScience 6(5):gix019,1-9. https://doi.org/10.1093/gigascience/gix019

[11] Takaya Saito, Marc Rehmsmeier. 2015. The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets. PLOS ONE 10(3):e0118432. https://doi.org/10.1371/journal.pone.0118432

[12] Bertrand Schneider, Javaria Hassan, Gahyun Sung. 2022. Augmenting Social Science Research with Multimodal Data Collection: The EZ-MMLA Toolkit. Sensors 22 (2): 568. https://doi.org/10.3390/s22020568

[13] Andrius Vabalas et al. 2019. Machine learning algorithm validation with a limited sample size. PLOS ONE 14 (11): e0224365. https://doi.org/10.1371/journal.pone.0224365

[14] Sudhir Varma, Richard Simon. 2006. Bias in error estimation when using cross-validation for model selection. BMC Bioinformatics 7: 91. https://doi.org/10.1186/1471-2105-7-91
