# Fixed methods for the seven-participant two-stage analysis

Prepared UTC: `2026-12-07T11:50:46.774441+00:00`. This note records current implementation choices before inspecting seven-person model metrics. It is not a claim of statistical power, clinical validity, preregistration or successful model execution. Dataset facts are in [cohort-dataset-card.md](cohort-dataset-card.md).

## Outcomes and source-time windows

Stage 1 estimates **conditional retrospective report occupancy**, separately for each report label, on nonoverlapping, source-origin-aligned **5-second full interview windows**. For label L, the target is union seconds reported as L divided by union seconds covered by any substantive report in that window. A window is assessable only when substantive-known exposure covers at least **80%** of its duration. Substantive-known coverage takes precedence where uncertainty and a substantive report overlap. Uncertain-only time and unreported gaps are excluded; insufficient exposure leaves targets null/masked.

Simultaneous labels are retained and targets may sum above one. A zero target means L was not reported within otherwise substantive-known time; it does not verify psychological absence. The six configured labels are `taking-in`, `remembering`, `working-out`, `wording`, `following`, `mixed`. Observed custom labels are preserved separately, with their support limits. Noninterview windows have null training targets. Full parent reports, not summaries clipped to automatically selected response regions, define the targets.

Stage 2 predicts the **recorded researcher-assigned assisted/unassisted condition** (1/0), bound to each participant through sealed source metadata. Actual assistance use and compliance are unverified. Assignment, report text, labels, identity, question IDs, roles, source hashes, time metadata and quality/support indicators are not predictors.

## Stage 1 model and fixed inputs

The predictor list is the following **18 fields**, selected on the original development participant before the six new people were evaluated. New-cohort availability, variance or target associations do not select replacement columns.

- `research_speech.conditional_phrase_candidate_count`
- `research_speech.immediate_repetition_count`
- `research_speech.phrase_repetition_count`
- `research_speech.silent_pause_count`
- `research_speech.silent_pause_fraction`
- `research_speech.silent_pause_rate_per_valid_minute`
- `research_speech.tentative_phrase_candidate_count`
- `research_visual.head_pitch_mean_deg`
- `research_visual.head_relative_hold_fraction`
- `research_visual.head_speed_mean_deg_s`
- `research_visual.head_yaw_mean_deg`
- `research_visual.model_gaze_pitch_mean_deg`
- `research_visual.model_gaze_speed_mean_deg_s`
- `research_visual.model_gaze_yaw_mean_deg`
- `research_visual.relative_gaze_excursion_count`
- `research_visual.relative_gaze_excursion_during_nonvad_fraction`
- `research_visual.relative_gaze_excursion_occupancy`
- `research_visual.relative_gaze_return_count`

Each label uses an independent L2-regularized logistic sigmoid with fractional binomial targets, fixed **C = 1**, unpenalized intercept, and L-BFGS-B optimization. This is a multilabel model, not a mutually exclusive softmax. Each eligible recording has total training weight one for that label; a recording's windows share that weight. There is no inverse-class balancing or multiplication of total weight by window count.

Observed-feature means and variances are estimated **only from the relevant training rows**, giving each recording equal weight. Missing values are imputed with those training means, then standardized with training scales. All-missing/constant training columns are disabled. All informative test inputs missing causes abstention, not an invented prediction. Positive and negative recording-weighted target mass and at least two positive-support recordings are required for a label model; this mathematical gate is not evidence of adequate person support. Failed/unsupported folds remain null. Probabilities are uncalibrated.

The model and preprocessing settings are fixed; **no hyperparameter search** is performed. Train-only transformations are repeated independently inside every outer and inner fold.

## Stage 2 inputs and nested participant exclusion

Only the **six configured protocol modes** enter Stage 2, regardless of which custom targets can be fitted. For each mode, the fixed descriptors are exposure-weighted probability **mean**, exposure-weighted **standard deviation**, and mean **absolute change between adjacent valid probability windows**: 6 × 3 = **18 inputs**. These summarize estimates, not observed mode truth. Missing probabilities, source gaps and region changes break adjacency; no hard-label replacement or interpolated probability is used.

Recording descriptors are averaged equally over observed recordings for each person (one interview recording per question). Stage 2 receives **one row per participant**, with equal participant weight, using fixed C = 1 L2 logistic regression and an unpenalized intercept. Observed mean imputation/standardization is learned from Stage 2 training people only. All-missing/constant training fields are disabled, and all-informative-missing held-out inputs cause abstention.

The end-to-end evaluation is nested **leave-one-participant-out**. For an outer held-out person:

1. Exclude that person and all their recordings from every Stage 1 generating model and from all Stage 2 training.
2. Within the other six people, generate Stage 2 training sequences by inner participant cross-fitting: each training person's probability sequence is generated without that person or the outer test person.
3. Fit a Stage 1 model on the six outer training people to generate the outer test person's sequence.
4. Fit Stage 2 on inner-cross-fitted training-person descriptors and predict the outer held-out person.

An ordinary collection-wide Stage 1 OOF export is insufficient for nested Stage 2 evaluation because its generators may have seen an outer test person's labels. The nested implementation validates explicit person/source exclusion provenance for every non-null supplied probability. The final all-person fitted model is a separate descriptive/future-inference artifact, not its own test result.

## Missingness, original partial runs and measurement checks

All raw receipts, statuses, model tracks, draft text and unresolved ASR words are preserved. A narrow opt-in policy admits successful raw visual/audio inference whose derived language/research outputs were partial solely because ASR timing contains unresolved words. It records the original raw completion flag as false, parent receipt SHA, partial component list and reuse policy; it does not relabel raw completion or rerun neural models.

Unresolved word anchors are localized conservatively to every containing saved ASR segment; any overlap masks ASR-dependent window features. Unknown or invalid localization masks ASR globally. Word times are never fabricated. Physical acoustic/VAD and visual measurements retain independent source/channel gates. Typical window measurement eligibility requires at least 80% valid channel exposure; F0 also needs at least 0.5 seconds of speech voicing, and conditional event durations need an observed event. No-opportunity/missing evidence stays null; qualified event counts may be zero.

The independent artifact audit checks source/QA bindings, original receipt checksums, derived seals, every decoded video frame against visual frames processed, registered feature schema, numeric/qualification consistency and independent ASR uncertainty masks. These are execution/provenance checks, not detector accuracy estimates.

## Evaluation and reporting boundaries

There are **seven independent participants**, four negative and three positive assignments. Repeated windows and 84 interview recordings do not enlarge that independent n. Both outer training classes must remain present and each fold must satisfy model support gates. Failed, unsupported or abstained predictions are retained; headline metrics are suppressed if required held-out coverage is incomplete.

Stage 1 reports recording-balanced soft cross-entropy, expected Brier score and squared error to conditional occupancy, alongside fold coverage and a training-prior baseline. Threshold-0.5 classifications are secondary descriptions of report occupancy, not ground-truth cognitive detection. Stage 2 reports held-out participant predictions and participant-level metrics/coverage against recorded assignment. Report each person's result, the seven-person descriptive aggregate and a primary six-new-person summary excluding `P07`; do not present recordings/windows as independent test cases.

With only seven people, the analysis is exploratory and unstable even when fitting gates pass. `remembering` reports occur only in unassisted participants, custom labels have one-person support, and task/reporting/condition differences can explain associations. Recorded assignment is not verified use; retrospective reports are not independent hidden-state references. Successful extraction, good source coverage, optimizer convergence or a high score cannot remove these limits.

Implementation sources captured by the policy receipt: `two_stage.py`, `temporal_modes.py`, `temporal_labels.py`, `assistance_sequence.py`, `research_pipeline.py`, and `research_speech.py`. Exact hashes are in [pre-metrics-policy.json](pre-metrics-policy.json). Subsequent implementation fixes require their own provenance; these captured choices must not be described as an external preregistration.
