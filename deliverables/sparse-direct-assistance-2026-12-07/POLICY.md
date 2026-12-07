# Sparse direct-model follow-up: fixed before new fits

This is exploratory follow-up on the same seven previously inspected people.
No previous result is replaced. No post hoc probability reversal is a learner.

Use the same 18 fixed raw candidates and matched full1487 interview-window,
83-recording, equal-recording participant means as the previous direct18 model.
Only participants are independent rows. Do not use mode labels as predictors.

Within every training set, rank nonconstant observed candidates by absolute
rank-biserial group separation; break equal scores by lexical field name. Save
all ranks and ties. Ranking is refitted for EACH inner training set of five and
for outer training sets of six. Neither held values nor held labels select or
standardize features. Nulls are imputed using training-only observed means;
constant/all-missing columns are disabled. No missingness predictors are added.

Always report fixed k=1,2,3, C=1 outer participant LOPO models, as separate
prescribed comparisons with the old k=18,C=1 model. Additionally evaluate ONE
nested procedure: inner participant LOPO chooses k in {1,2,3}, C in {.01,.1,1}
by mean Brier loss; ties within1e-12 prefer fewer features, then smaller C.
Refit ranking/preprocessing/model on all six outer-training people; predict
the outer held person once. Fixed sigmoid threshold .5; no class reweighting,
test-driven orientation, calibration, threshold search or candidate expansion.
L2 logistic objective=sum binary CE + ||beta||^2/(2*C); intercept unpenalized.

Fit a final all-seven model using its own inner selection separately. That
final list is for future use; its training result is not validation of the list.
The outer predictions evaluate the adaptive selection algorithm. Save every
inner rank, configuration, probability, training membership, model and score.
Use Brier as primary selection/description criterion, accuracy supplementary.
Show fixed p=.5 and fold-training-prior references; do not market prior0/7.
All results remain exploratory because these people have been examined before.
