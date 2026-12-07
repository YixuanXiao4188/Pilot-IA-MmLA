# English speaking script for the 20-slide presentation

Aim for **15–18 minutes**, including brief pauses to point at figures. Only the paragraphs under the twenty slide headings are spoken. Handovers are included at the ends of slides 6, 10 and 14. Slide headings, this guidance and the final reminders are not spoken. Round figures naturally without changing their units or denominators.

## Four-speaker division

| Speaker | Slides | Responsibility | Approximate time with pauses |
| --- | --- | --- | --- |
| Person 1 | 1–6 | Motivation, IA/MMLA foundations, research questions and study design | 4–4.5 minutes |
| Person 2 | 7–10 | Extraction feasibility, modeling approach and reported-activity findings | 3–3.5 minutes |
| Person 3 | 11–14 | Feature associations, task/gaze context and mode recognition | 4–4.5 minutes |
| Person 4 | 15–20 | Condition prediction, sparsity, reference quality and conclusions | 4–5 minutes |

The three research-question labels are **F: measurement feasibility**, **B: behavior and reported-activity associations**, and **M: recognition and condition prediction**. The talk describes an **IA-informed MMLA pilot**. Detailed sequence-level Interaction Analysis is a next step, not a completed result.

## Slide 1. AI assistance in mock interviews

Today we present a pilot combining Interaction Analysis ideas with multimodal measurement of AI-assisted mock interviews. We study what can be extracted, which behaviors and reported activities differ between conditions, and whether models can predict those conditions. Our contribution is a working pipeline and interpretable pilot findings, with a clear account of what still requires validation.

## Slide 2. Why study AI assistance in interviews?

An interview answer may combine the respondent’s own work with external support. This matters when interviewers use that answer to judge the respondent’s ability. Our practical question is whether observable behavior helps distinguish these situations.

Academically, we ask how assistance may reorganize answering. Does a person spend more effort constructing an answer, taking in material, or deciding how to express it? A fluent answer could involve different combinations of these activities.

This motivates both behavioral analysis and classification. However, our labels record assigned condition. We did not capture actual suggestions or verify when people used them. We therefore test assigned-condition differences, rather than claim verified detection of AI consultation.

## Slide 3. IA informs how we interpret observable conduct

Interaction Analysis, or IA, gives us a contextual starting point. Heller studies public displays of thinking through talk, gaze and posture. Nielsen examines coordination between talk and note-taking, including suspending and resuming activities.

Their central lesson for us is that a pause or gaze movement gains meaning from the surrounding activity. It cannot identify private thought by itself.

Our current profiles and measurements are an initial step toward studying that coordination. Detailed sequence-level IA cases have not yet been completed. We therefore describe this as an IA-informed multimodal pilot, rather than a completed explanation of how assistance changes interaction.

## Slide 4. MMLA and AI research motivate our approach

Multimodal Learning Analytics, or MMLA, provides methods for combining video and audio signals. Ochoa and Worsley provide the broader framing; EZ-MMLA illustrates practical tools. Tool availability still requires measurement checks on our recordings.

Cognitive offloading research suggests that external resources can redistribute cognitive work. Research on AI-assisted work also shows that outcomes depend on the task and how support is used.

Together, these foundations motivate measuring multiple behaviors, connecting them to reported activities, and examining task context before treating any feature as an assistance signature.

## Slide 5. Three questions connect motivation to evidence

We organize the study around three questions. F asks about measurement feasibility: which features and report references can we use? B asks about associations: how do measured behavior and reported activities differ between conditions? M asks about models: can features recognize reported modes, and can mode summaries or direct features predict condition?

Our six report categories distinguish taking in information, remembering, working out an answer, choosing wording, following existing wording, and mixed activity.

These questions connect our motivation to the findings. Extraction success addresses F; descriptive differences address B; held-out recognition and condition predictions address M.

## Slide 6. Seven people answered twelve fixed-order questions

Seven people participated: three assigned Cluely assistance and four assigned no external assistance. Each answered twelve questions across case, estimation, logic and behavioral tasks, producing 84 interview responses and about 127 minutes of video.

They used a self-guided application and marked activity intervals during replay. Both groups could write notes. Questions followed a fixed order, so question family is mixed with particular items, practice and fatigue. Our independent sample remains seven people.

With that design established, our next speaker will explain what we could extract and what participants reported.

## Slide 7. A 20-field core qualifies in 90.2% of windows

For feasibility question F, the inventory contains 79 numeric fields: 64 produced behavioral values, thirteen lacked qualified measurements, and two describe quality.

Twenty fields are available together in 1,272 of 1,410 selected five-second windows. That is 90.2 percent, roughly nine out of ten windows. This supports a practical extraction result from ordinary recordings.

It measures availability under quality rules, not 90 percent measurement accuracy. This core also differs from the eighteen inputs in the original model. Pupil response is unavailable in the current pipeline.

## Slide 8. We compare two-stage and direct models

To answer modeling question M, the two-stage route produces six activity-mode scores per five-second window. Modes can overlap. We summarize score sequences through their averages, variation and changes across each participant’s responses, then predict condition.

The direct route predicts condition from participant-level behavioral features without recognizing modes first.

We use regularized logistic regression and hold out one participant at a time, training on the other six. Feature selection and tuning exclude the held-out person. Windows without a usable report reference are excluded from mode fitting and evaluation. The final decision concerns a person’s assigned condition.

## Slide 9. The assisted group reported more wording

For behavioral question B, the assisted group reported choosing wording during about 31 percent of protocol-reported time, versus 11 percent in the unassisted group: about twenty percentage points more.

Working out an answer reverses the pattern: about thirteen versus 34 percent, twenty-one points less in the assisted group.

These are average retrospective shares within time covered by the six protocol categories. They do not describe all video time, and categories can overlap.

This supports a hypothesis of more formulation or adaptation, rather than a conclusion of less thinking. No mode difference survives correction for testing six modes, so the pattern remains exploratory.

## Slide 10. Unassisted P01 reported the most following

A useful counterexample for B is P01, assigned unassisted, who reported following existing wording during 54 percent of protocol-reported time. That exceeds every assisted participant.

Following existing wording differs from choosing how to phrase an answer. This shows that the report label is not specific to AI assistance. It does not identify what material P01 was following.

Our next speaker will examine the measured features, their context, and whether models can recognize these reported modes.

## Slide 11. Two features show the strongest group ordering

The feature analysis addresses B by ranking observed group differences. Conditional-expression candidates and estimated gaze pitch score 100: all twelve assisted–unassisted pair comparisons order consistently. Those comparisons reuse seven people.

This is not 100 percent prediction accuracy. Single-feature models correctly classify five of seven people for conditional expressions and four for gaze pitch.

Repetition gets six of seven, but only seven repetition candidates were detected. Twelve features never enter the training-fold top three, which does not establish that they are useless. No raw-feature difference survives multiple-testing correction. The ranking identifies priorities for validation, rather than confirmed predictors.

## Slide 12. Conditional-language differences reverse by task

The task analysis refines B: the direction of association changes with question context. Conditional candidates include expressions such as “if” and “unless,” counted per thousand recognized transcript tokens.

For estimation questions, the assisted rate is about 10.8 versus 1.5. For case questions, the direction reverses: about 5.8 versus 8.6. Logic resembles estimation; behavioral questions resemble case questions.

A conditional expression may serve an assumption or a branch in an answer. It is not a validated reasoning-quality score. Fixed task order also prevents us from attributing this pattern to question type alone.

## Slide 13. The 3.61-degree gaze gap needs contextual checks

For B, estimated interview gaze pitch averages positive 1.96 degrees in the assisted group and negative 1.65 in the unassisted group: a 3.61-degree gap. These are tool coordinates, not calibrated upward or downward looking.

A 1.68-degree gap also appears in final reading and paraphrasing. Subtracting each person’s final-task value leaves a group difference in change of 1.93 degrees.

Omitting P05 changes that contrast to minus 0.10 degrees, approximately zero. This concerns the change contrast, not the original interview gap. P05 remains in the main analysis.

The association therefore motivates checking screen setup and viewing habits; it does not establish a psychological mechanism.

## Slide 14. Mode recognition misses many reported windows

For M, recall asks how much of the reported target activity the model detects. Lowering the cutoff from 0.5 to 0.3 raises taking-in recall from about seven to 39 percent under our evaluation weights. Remembering remains at zero.

Windows receiving any label increase from twenty to 77 percent. That is labeling frequency, not accuracy. At the lower cutoff, only about 37 percent of taking-in detections match the reference.

All six models have worse cross-entropy, which penalizes confident mistakes, than their training-frequency baselines. Recognition remains weak. The second stage uses continuous scores, so this cutoff change does not alter its predictions.

Our final speaker will explain condition prediction and what these findings support.

## Slide 15. Two-stage finds one of three assisted, sparse finds two

Condition prediction addresses the second part of M. Both routes classify five of seven people correctly, but their mistakes differ. Two-stage identifies one of three assisted people and all four unassisted people. It misses two assisted participants.

Sparse direct prediction identifies two assisted and three unassisted people. It misses one assisted person and incorrectly flags one unassisted person. Always guessing unassisted would get four of seven correct.

Brier measures squared probability error, with lower values better. Sparse scores 0.182 versus 0.208 for two-stage. These are losses, not accuracy percentages, and seven cases cannot establish model superiority or calibration.

## Slide 16. Sparse response features improve one of seven to five

The sparsity test asks whether M benefits from a smaller input set. All eighteen inputs give only one correct held-out person, despite fitting all six training people in every fold. That pattern suggests overfitting.

Selecting one to three features improves selected-response prediction to five of seven. With full interview windows, however, sparse models get only three of seven, identifying none of the assisted participants. Feature reduction and window selection matter together.

Selection occurs inside training folds, but repeated inspection of this cohort keeps the result exploratory. It motivates a compact model for new participants, rather than proving the discarded features irrelevant.

## Slide 17. Eighty-two percent of reports last nearly ten seconds

Reference quality returns us to F and helps interpret weak mode recognition. Reports cover about 96 percent of interview time, but 678 of 827 intervals, about 82 percent, last at least 9.9 seconds, near the editor’s ten-second limit.

How much do those boundaries reflect activity, and how much do they reflect the interface?

P05’s median elapsed delay to first logged additions is about 70.5 hours, P07’s about sixteen minutes, and the other five participants’ delays are measured in seconds. These are not active annotation durations. High coverage alone cannot verify precise boundaries or consistent label meanings.

## Slide 18. What the pilot answers

The findings answer our motivation at three levels. F establishes substantial extraction availability while exposing reference-quality problems. B suggests more reported formulation, task-dependent language patterns, and gaze differences requiring contextual explanation. M shows weak mode recognition and exploratory condition-prediction results.

Together, these findings identify cases for closer IA: where reports, visible conduct and model predictions agree or diverge. Those sequence-level cases remain future work. Our current profiles help select them; they do not yet explain the coordination process itself.

## Slide 19. What must change before actual-use detection

Seven independent people are our main limitation. Many windows add detail within a person; they do not create more independent participants.

Each person appears in only one condition, tasks follow fixed order, and authenticated assistance-exposure records are absent. Independent coding, measurement-accuracy validation and answer-quality ratings remain incomplete. Recruitment, demographic and ethics details also require documentation from outside the available files.

Consequently, F concerns computability, B concerns exploratory associations, and M concerns internal held-out predictions. None establishes general detection performance or proves that assistance caused these differences.

## Slide 20. Validate the links before testing new participants

Next, verify all 117 lexical candidates and sample non-events to check what the tools miss. Build sequence-level IA cases around the contrasting reports and model errors. Record actual assistance exposure and screen geometry.

Then freeze a compact model before testing new participants. Pupil response is a future extension requiring validated diameter measurements and lighting and baseline controls.

Our contribution is an implemented multimodal pipeline, interpretable pilot associations, and specific validation priorities. This gives us a foundation for studying externally supported answering, while keeping the claims aligned with the evidence.

## Presenter reminders, not spoken

- Person 1 speaks slides 1–6; Person 2 speaks 7–10; Person 3 speaks 11–14; Person 4 speaks 15–20. The three handovers are already included in the spoken paragraphs.
- F = measurement feasibility; B = behavior/reported-activity associations; M = recognition/condition prediction. Use the visible tags to connect motivation with outcomes.
- The framing is an IA-informed MMLA pilot. Detailed sequence-level IA cases have not been completed. Profiles are an initial step toward coordination analysis, not direct evidence of private cognitive processes.
- Use “assigned assisted” when precision matters. Actual suggestion exposure and uptake are unverified.
- A separation score of 100 differs from 100 percent prediction accuracy. Brier 0.182 differs from 18.2 percent accuracy or error rate.
- The gaze omission result concerns the interview-minus-final-task change contrast. The final task is neither a calibrated gaze baseline nor a pretreatment comparison.
- The q-value .3429 represents multiplicity-adjusted evidence, not the probability that the null hypothesis is true. It need not be read aloud.
- Distinguish recall, labeling frequency and precision on slide 14 from person-level condition accuracy on slide 15. Cross-entropy, not every probability-loss measure, is worse than the mode-frequency baselines.
- Keep protocol-reported time, selected-response windows and model-reference denominators distinct. More windows do not increase the independent participant sample.

Source: the current 20-slide PowerPoint, `research/presentation-revision-20-2026-12-07/`, and the audited report at `research/pilot-report-2026-12-07/manuscript.md`. This script introduces no new measurements, model fits or confirmed causal findings.
