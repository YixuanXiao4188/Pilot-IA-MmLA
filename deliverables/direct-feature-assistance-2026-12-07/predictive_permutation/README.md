# Exploratory predictive permutation check

The best observed single-feature classifier is `research_speech.immediate_repetition_count`: 6/7 correct and balanced accuracy 0.8333. It was the best of 50 candidate classifiers examined on these seven people. It is not an independently validated winning feature.

We retained the same 50 behavioral feature summaries available for all seven participants. For each of all 35 ways to assign three assisted conditions among seven people, we reran every single-feature leave-one-participant-out classifier. The imported primary learner remained a single-predictor L2 logistic regression, C=1, training-only scaling, and prediction cutoff 0.5. No model parameter or predictor set was selected from a permutation result. Each permutation's maximum balanced accuracy across 50 classifiers was compared with the observed maximum. Participant assignment exchangeability is a null assumption; random assignment has not been established.

The maximum balanced accuracy equalled or exceeded the observed 0.8333 under **29/35 assignments: exact search-aware p=0.8286**. The observed maximum accuracy of 6/7 also had p=29/35. Maximum AUC was supplementary and had p=27/35. All tails include the observed assignment and divide by 35, without a +1 correction.

For immediate repetition considered alone, the unadjusted balanced-accuracy p was 4/35=0.1143. Balanced-accuracy BH, BY, and Holm corrections across this separate 50-predictor family were all 1.0. These predictive comparisons do not replace or modify the primary 63-feature mean-difference association family.

All 12,250 optimizer fits converged successfully with finite parameters and maximum absolute final gradient below 1e-7. Replaying the observed assignment reproduced the primary metrics and predictions exactly. A separate matrix audit recomputed all 1,750 classifier-by-assignment metrics directly from saved held-out fold probabilities, with zero discrepancy.

Files:

- `exact_predictive_permutation.py`: reproducible supplementary analysis importing the unchanged primary learner.
- `summary.json`: results, scope, source hashes, software versions, and convergence summary.
- `predictive_permutation_matrices.npz`: fixed 7×50 predictor matrix, all 35 target vectors, and 35×50 metric matrices.
- `all_feature_assignment_metrics.csv`: all 1,750 classifier results.
- `all_lopo_fold_predictions.jsonl.gz`: all 12,250 held-out predictions and training provenance.
- `assignment_max_statistics.csv`: maximum performance over 50 classifiers for every assignment.
- `feature_exact_predictive_tests.csv`: feature-specific exact tails and 50-test balanced-accuracy corrections.
- `optimizer_audit.csv`: every optimizer result, success flag, and gradient size.
- `independent_matrix_audit.json`: independent arithmetic and participant-exclusion checks.

Run `python3 exact_predictive_permutation.py` from this directory, or give `--repo` and `--analysis` paths after relocating the analysis. Probabilities remain uncalibrated; the target is researcher-assigned condition rather than independently verified assistance use.
