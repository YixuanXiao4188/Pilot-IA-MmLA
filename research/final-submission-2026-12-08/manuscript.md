# AI Assistance in Mock Interviews: A Multimodal Pilot

## Abstract
We examined whether ordinary camera and microphone recordings can support analysis of externally assisted answering. Seven participants, three assigned AI assistance and four unassisted, answered twelve mock-interview questions and reported their activities during replay. A 20-field descriptive core qualified in 90.2% of selected five-second windows. Assisted participants reported more wording and less working-out, but no mode contrast survived multiple-testing correction. Language differences reversed by question family, and gaze differences had plausible contextual alternatives. Automatic mode recognition was weak. Two-stage and sparse direct models each classified five of seven participants correctly, with different errors. The pilot establishes extraction feasibility and identifies measurement and modeling problems that a larger study must resolve.

## 1 Introduction and research questions

An interview answer can combine a respondent's own work with external support. If the answer is used to judge that person's ability, understanding how it was produced matters. Our long-term motivation is to investigate observable evidence of undisclosed assistance. We first need to establish which signals are measurable and whether their interpretation survives basic contextual checks.

We studied a self-guided mock interview using video, audio and participant replay reports. RQ1 asks which measurements are available under explicit quality rules. RQ2 asks whether reported activity and measured behavior differ across assigned conditions. RQ3 asks whether compact models can recognize reported modes and predict a new participant's condition, either through mode scores or directly from behavior. Our target is assigned condition: we did not authenticate when participants saw or used particular AI suggestions.

Our working hypothesis is that external support may change the balance between constructing an answer and formulating it. Reported modes might provide an interpretable intermediate representation. We have no preregistered or dated pre-data hypothesis record, so these expectations organize exploratory analysis rather than confirmatory tests.

## 2 Background and analytical rationale

Heller analyzes public displays of thinking through embodied conduct; Nielsen examines how talk and note-taking overlap, stop and resume [1,2]. These studies motivate gaze, posture, speech and intermittency measurements, while requiring interpretation in sequence and context. They do not validate our six report categories or make a pause a direct measure of thought. Our current work is IA-informed measurement design; detailed interaction-analytic episode studies remain unfinished.

MMLA motivates combining synchronized sensory streams, while EZ-MMLA demonstrates accessible tools and their measurement limits [3,4]. We therefore use feature-level fusion: align interpretable speech, lexical and visual descriptors, retain validity masks, and standardize within training folds. This custom offline pipeline is not an unchanged EZ-MMLA deployment. Speech-disfluency research makes pauses and lexical candidates worth inspecting, without giving them a single cause [13]. Cognitive offloading and task-dependent AI-work results motivate a redistribution hypothesis, rather than equating assistance with less thinking [5,14].

The classifier choice follows the sample size. Each outer fold has six training participants. We use L2-regularized logistic models, drawing on ridge logistic regression's coefficient-shrinkage rationale [6], rather than fitting a new deep condition classifier. The extractors themselves include pretrained neural models. Independent sigmoid outputs allow overlapping activities; a mutually exclusive softmax would impose a different target. Summarizing score sequences preserves limited temporal variation without fitting a high-capacity sequence model.

Validation must match prediction for a new person. Saeb et al. show how record-wise splits can exploit person identity [7]. We hold out entire participants and repeat preprocessing, selection and tuning inside the training data, following nested-validation work [8,12]. These precautions do not undo earlier feature development or repeated inspection of this cohort, a remaining model-selection concern [9]. We report class-specific errors and precision/recall because overall accuracy can conceal rare-class failures [10].

## 3 Methods

Seven participant IDs appear in the corpus: three researcher-assigned to Cluely assistance and four assigned no external assistance. Each completed the same twelve questions in fixed order: three case, three estimation, three logic and three behavioral questions. Both groups could write notes. The app presented prompts, recorded camera/microphone data and offered replay annotation. A final reading-and-paraphrasing task followed the interview. There are 84 interview responses totaling 127.43 media minutes, within 105 movies including practice and device checks. External randomization is undocumented.

Participants could mark taking in information, remembering, working out an answer, choosing wording, following existing wording and mixed activity. Reports could overlap; custom and uncertainty categories were also available. The editor capped each interval at ten seconds. Reviewed-time coverage reached 96.31%, but 678 of 827 intervals lasted at least 9.9 seconds. Annotation delays varied from seconds to days. Coverage therefore does not establish accurate boundaries or shared category meanings.

The offline pipeline uses Silero voice-activity detection, Praat/Parselmouth acoustics, timed faster-whisper ASR, lexical rules, MediaPipe descriptors and OpenFace 3.0 gaze estimates [11]. Five-second features require feature-specific visibility or opportunity. Missing measurements remain missing. Of 79 numeric fields, 64 have behavioral observations, 13 lack qualified measurements and two are quality diagnostics. The original models use eighteen pause, lexical and head/gaze inputs. A separate 20-field core describes availability. Camera-relative gaze has no calibrated screen target or cohort-specific angular-accuracy reference.

Stage 1 fits six independent L2 sigmoid models to soft reported-occupancy targets, with C = 1. A window needs four of five seconds of known report exposure. Of 1,487 full interview windows, 1,423 from 82 recordings enter mode fitting; the other 64 are excluded, not treated as negative. Each recording contributes total weight one. Stage 2 uses each mode sequence's mean, standard deviation and mean adjacent absolute change, yielding eighteen descriptors. A second L2 logistic model (C = 1) predicts condition. Nested participant cross-fitting keeps held-out reports out of their mode generator.

Direct models aggregate qualified windows within responses and responses within people. We compare all eighteen inputs with training-fold selection of one to three. A nested variant chooses k in {1,2,3} and C in {0.01,0.1,1}; imputation and scaling also exclude the held-out person. A later automatic prompt-region mask retains 1,410 selected-response windows. It is a source-scope sensitivity analysis, not verified diarization. Descriptive group means weight participants equally. Exact label permutations enumerate all 35 assignments of three of seven people; these are exploratory exchangeability references, not causal randomization tests. We apply separate multiple-testing corrections to reported-mode and raw-feature comparisons.

## 4 Preliminary results

RQ1: extraction is feasible, selectively. Twenty fields jointly qualify in 1,272 of 1,410 selected windows (90.2%). This establishes availability under our rules, not 90.2% measurement accuracy. The original eighteen model inputs are jointly complete in only 76.2% of selected windows. Conditional body/hand measures have fewer opportunities. Pupil response, target-specific gaze and several semantic onsets remain unavailable.

Table 1. Descriptive equal-participant means. A = assigned assisted (n = 3); U = unassisted (n = 4). Reported shares use six-protocol-reported time, not all video time. No corrected effect is established.

| Measure and unit | A | U |
| --- | --- | --- |
| Choosing wording, reported % | 30.73 | 10.82 |
| Working out, reported % | 12.97 | 34.28 |
| Interview gaze pitch, degrees | +1.96 | -1.65 |
| Conditional candidates / 1,000 tokens, Fermi | 10.76 | 1.53 |
| Conditional candidates / 1,000 tokens, case | 5.76 | 8.61 |

RQ2: the largest reported shifts are +19.91 percentage points for wording and -21.31 for working-out (Table 1). No mode contrast survives six-mode correction; wording BH q = .3429. P01, assigned unassisted, nevertheless reports the most following-existing-wording time (54.11%); this label does not uniquely identify the assigned-assisted group. The original conditional-count descriptor in selected windows and gaze pitch completely separate the observed group ranks, yet single-feature held-out classifiers reach only 5/7 and 4/7. This count descriptor differs from Table 1's task-specific token rates. Rank separation is not prediction accuracy, and no raw-feature comparison survives its correction.

Context challenges a general behavioral signature. Conditional-language ordering reverses between estimation/logic and case/behavioral questions. The 3.61-degree interview gaze gap also has a 1.68-degree counterpart in the final task. The between-group contrast in interview-minus-final change is +1.93 degrees; omitting P05 changes that contrast to -0.10 degrees. We retain P05. This sensitivity concerns the change contrast, not the raw interview gap, and does not identify a psychological mechanism.

Table 2. Leave-one-participant-out condition decisions at cutoff .5. These are seven people, not independent windows. Full and selected-response scopes differ.

| Model and scope | Correct | A found | U correct |
| --- | --- | --- | --- |
| Always predict U | 4/7 | 0/3 | 4/4 |
| Predicted modes, full | 5/7 | 1/3 | 4/4 |
| Direct 18, selected | 1/7 | 0/3 | 1/4 |
| Sparse nested, full | 3/7 | 0/3 | 3/4 |
| Sparse nested, selected | 5/7 | 2/3 | 3/4 |

RQ3: mode recognition is weak. Lowering only the prediction cutoff from .5 to .3 raises taking-in recall from 6.9% to 39.2%, with 37.1% precision at .3; remembering recall stays zero. All six modes have worse cross-entropy than training-frequency priors. Stage 2 still uses continuous scores. Both two-stage and sparse selected-response routes classify 5/7 correctly, but find different assisted participants (Table 2). The all-eighteen direct model fits all six training people in every fold but generalizes poorly. Sparsity improves full-window results from 1/7 to 3/7; its best 5/7 result uses selected-response windows. Neither 5/7 result establishes a validated detector.

## 5 Discussion and future work

The results change what the detection goal requires. More reported wording is compatible with adapting external material, but the unassisted following case prevents a simple label-to-AI interpretation. Task reversals and the final-task gaze contrast show why a visually plausible cue needs contextual checks. Weak mode recognition also means that a successful condition decision cannot validate the intermediate scores as cognitive modes. We have not demonstrated a benefit from inserting that representation.

The next iteration should connect transcripts, visible conduct and reports in synchronized IA cases, especially where they disagree. Record actual suggestion exposure and uptake, register screen geometry, counterbalance task order and collect a within-person comparison where feasible. Independently review the 117 lexical candidates and sample non-events to estimate missed events. Then freeze a compact model and test new participants. Pupil response needs validated diameter measurements and lighting/baseline controls. Other researchers can reuse the extraction/qualification code, inspect the real seven-person example and adapt the reference checks to their own tasks; the current thresholds should not be transferred as validated settings.

## 6 Limitations

Seven people in one condition each cannot establish broad generalization or causal effects. More windows do not increase that independent sample. Fixed item order mixes task with practice and fatigue; repeated cohort inspection limits the evaluation. ASR, gaze, lexical-event accuracy and independent report coding remain unvalidated, and answer quality was not scored. The final task is neither a pretreatment nor calibrated gaze baseline. The app included a consent gate, but recruitment, demographic and formal ethical-review details were not established in the available records. Assigned condition remains different from verified use.

## 7 Conclusion

This pilot delivers an implemented multimodal pipeline and a more specific account of its limits. Substantial features are computable, reported activity and measured behavior yield contextual hypotheses, and the two modeling routes expose a weak recognition step. These findings support a better-controlled follow-up study, while reliable detection of actual AI use remains unestablished.

## References

[1] Vivien Heller. 2021. Embodied Displays of “Doing Thinking.” Epistemic and Interactive Functions of Thinking Displays in Children’s Argumentative Activities. Frontiers in Psychology 12: Article 636671. https://doi.org/10.3389/fpsyg.2021.636671
[2] Søren Beck Nielsen. 2021. Interactional Integration of Talk and Note-Taking. Psychology of Language and Communication 25 (1): 145-167. https://doi.org/10.2478/plc-2021-0007
[3] Xavier Ochoa, Marcelo Worsley. 2016. Augmenting Learning Analytics with Multimodal Sensory Data. Journal of Learning Analytics 3 (2): 213–219. https://doi.org/10.18608/jla.2016.32.10
[4] Bertrand Schneider, Javaria Hassan, Gahyun Sung. 2022. Augmenting Social Science Research with Multimodal Data Collection: The EZ-MMLA Toolkit. Sensors 22 (2): 568. https://doi.org/10.3390/s22020568
[5] Evan F. Risko, Sam J. Gilbert. 2016. Cognitive Offloading. Trends in Cognitive Sciences 20 (9): 676–688. https://doi.org/10.1016/j.tics.2016.07.002
[6] S. le Cessie, J. C. van Houwelingen. 1992. Ridge Estimators in Logistic Regression. Journal of the Royal Statistical Society Series C: Applied Statistics 41(1):191-201. https://doi.org/10.2307/2347628
[7] Sohrab Saeb et al. 2017. The need to approximate the use-case in clinical machine learning. GigaScience 6(5):gix019,1-9. https://doi.org/10.1093/gigascience/gix019
[8] Sudhir Varma, Richard Simon. 2006. Bias in error estimation when using cross-validation for model selection. BMC Bioinformatics 7: 91. https://doi.org/10.1186/1471-2105-7-91
[9] Gavin C. Cawley, Nicola L. C. Talbot. 2010. On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation. Journal of Machine Learning Research 11 (70): 2079–2107. https://www.jmlr.org/papers/v11/cawley10a.html
[10] Takaya Saito, Marc Rehmsmeier. 2015. The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets. PLOS ONE 10(3):e0118432. https://doi.org/10.1371/journal.pone.0118432
[11] Jiewen Hu et al. 2025. OpenFace 3.0: A Lightweight Multitask System for Comprehensive Facial Behavior Analysis. arXiv author manuscript; metadata states IEEE FG2025 2506.02891v1. https://doi.org/10.48550/arXiv.2506.02891
[12] Andrius Vabalas et al. 2019. Machine learning algorithm validation with a limited sample size. PLOS ONE 14 (11): e0224365. https://doi.org/10.1371/journal.pone.0224365
[13] H. H. Clark, J. E. Fox Tree. 2002. Using uh and um in spontaneous speaking. Cognition 84 (1): 73-111. https://doi.org/10.1016/S0010-0277(02)00017-3
[14] Fabrizio Dell’Acqua et al. 2026. Navigating the Jagged Technological Frontier: Field Experimental Evidence of the Effects of Artificial Intelligence on Knowledge Worker Productivity and Quality. Organization Science 37 (2): 403–423. https://doi.org/10.1287/orsc.2025.21838
