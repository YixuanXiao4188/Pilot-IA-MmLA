Recording-unit secondary Stage2 policy (declared before fitting)

Retain the original person-aggregate Stage2 as a separate baseline. Run this
additional recording-unit analysis regardless of whether its results improve.
The fixed predictors are six configured mode channels times three descriptors:
probability mean, probability SD, and adjacent absolute probability change.
Custom channels, identity, assignment, source groups, quality/support indicators,
and missingness flags are not predictors. Each training person has total weight1,
divided equally across usable eligible recordings. Observed feature means and
variances are fitted on training people only, with equal-person observed moments;
nulls are imputed to training means and constant/all-missing features disabled.
The fixed learner is L2 logistic C=1 with unpenalized intercept; no tuning.

Every original recording is retained. Duration<5seconds with no full source-grid
window is predeclared ineligible (no_full_window), with a null prediction. A
missing/unsupported input in an otherwise eligible recording is NOT an exclusion:
it remains null and suppresses the all-eligible-recording model headline. Full
recording-grid integrity is required; partial source sequences are not averaged
into complete inputs. Unsupported mode channels remain null and may be imputed.

Evaluation holds out each person and all their source recordings. Every nested
Stage1 generating model must also exclude that outer person and their sources.
No additional Stage1 fits are requested: reuse saved nested trajectories.
Fit a final secondary model on global person-OOF Stage1 sequences separately.
Report recording metrics with equal-person total weight1, and additionally the
mean recording probability for each held-out person only when all that person's
eligible recordings are scored. Person metrics require every eligible person.
No headline aggregate is computed from successful folds only. Training-prior
baselines use fold-training people, never held-out assignments. Scores remain
uncalibrated; the independent participant sample size is the person count.
