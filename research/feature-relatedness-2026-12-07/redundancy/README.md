# Descriptive overlap among the fixed 18 predictors

These calculations use the sealed, automatically selected 1,410 interview response windows: qualified-window means within recording, then equal observed-recording means within person. All 18 summaries are observed for all seven people. Condition labels do not enter this calculation. The independent sample remains seven people, not 153 pairs or repeated leave-one calculations.

| Pair | Spearman | Pearson | Leave-one-person Spearman range |
|---|---:|---:|---:|
| Silent-pause count / rate per valid minute | 1.000 | 0.999999 | 1.000–1.000 |
| Non-VAD gaze-excursion fraction / overall excursion occupancy | 1.000 | 0.9971 | 1.000–1.000 |
| Gaze-excursion count / return count | 0.9643 | 0.9990 | 0.9429–1.000 |
| Head speed / model gaze speed | 0.7500 | 0.7227 | 0.6000–0.8857 |

Only three of the 153 fixed-feature pairs have absolute Spearman correlation at least 0.9. These suggest overlapping descriptions in this dataset. Counts and rates share event information, and excursions and returns describe related event structure. This is not proof that every feature in a pair is interchangeable, or that all 18 are redundant. The observed person-summary relationship need not equal within-person temporal dependence.

Keep four questions separate:

- **Marginal target association:** does one feature tend to order the recorded assisted and unassisted groups differently? Absolute rank-biserial scores answer this limited monotonic question; direction should be shown separately.
- **Feature overlap:** do two observed feature summaries vary together? This table answers that descriptive question without using condition labels.
- **Conditional predictive value:** does a feature add information after accounting for others, under a declared model and independent validation? Pairwise correlations and a marginal ranking do not establish this.
- **Measurement/construct validity:** does the computed angle or lexical candidate represent the intended observable event or psychological construct? None of these correlations establishes that.

A near-zero marginal score does not exclude nonlinear or conditional relationships. A high score does not establish causation, unique predictive importance, or transfer to a new person. Performance worsening after adding many predictors can reflect correlated inputs, unstable fitting with six training people, source/context differences, or fold-prior effects; it does not identify particular features as unrelated.

For the separate feature-to-condition ranking, three assisted and four unassisted people produce 12 cross-group pair orderings, but these reuse the same seven people. Signed rank-biserial equals twice the raw-feature empirical ordering AUC minus one. That raw ordering AUC is distinct from AUC of held-out logistic scores. The existing exact association p-values use absolute group mean difference as their statistic; they are not rank-biserial tests. Their original 63-feature correction family should remain explicit.

`describe_feature_overlap.py` reproduces the full matrix and pair table. `independent_arithmetic_audit.json` checks all 153 pairs and their seven leave-one correlations against library average-rank/correlation calculations; maximum discrepancy was 3.33e-16. No models, significance tests or feature subset selection were performed.
