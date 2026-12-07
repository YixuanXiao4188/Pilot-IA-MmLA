# Direct fixed18 versus the original two-stage model

The fixed direct model performed worse in this exploratory seven-person comparison. It correctly classified 1/7 people; the saved original participant-level two-stage model classified 5/7. This does not establish that a mode bottleneck is intrinsically better: these two representations differ, person-level raw means discard temporal information, and the independent sample is only seven people.

| Existing-person LOPO result | Direct fixed18: matched full windows | Original participant two-stage |
|---|---:|---:|
| Correct participants | 1/7 | 5/7 |
| Accuracy | 14.3% | 71.4% |
| Balanced accuracy | 12.5% | 66.7% |
| Assisted recall | 0% | 33.3% |
| Unassisted recall | 25% | 100% |
| Brier loss, lower is better | 0.5803 | 0.2076 |
| Cross-entropy, lower is better | 1.6511 | 0.5975 |
| AUC | 0.0833 | 0.8333 |

The mean paired Brier difference, direct minus two-stage, was +0.3727. Direct prediction had lower Brier loss for one of seven people. Fixed probability 0.5 gives Brier 0.25 and cross-entropy 0.6931. No inferential model-comparison test was used: the seven held-out errors arise from overlapping training folds. The two-stage figures above belong to the ORIGINAL participant-level model, not the separate recording-unit model.

Both primary inputs represent the same 1,487 complete five-second interview windows from 83 nonempty recordings. All seven direct participant summaries contained all 18 predictors (126/126 cells observed). At window level, 1,111/1,487 windows had all 18 simultaneously; the fraction of individual feature cells observed ranged from 92.9% to 97.7% by person. `person_support.csv` gives exact numerators, denominators, and complete-window counts.

The always-run supplementary direct model used the 1,410 selected response windows. It also classified 1/7 people correctly, with Brier 0.5034 and cross-entropy 1.3308. This changes source scope and is retained as a sensitivity result; it is not the matched primary comparison or a selected winner.

The direct model concatenates the existing frozen 18 raw behavioral predictors, averages observed qualified windows equally within recording and recordings equally within person, and fits L2 logistic regression with C=1 and an unpenalized intercept. Every whole participant is left out once. Training-only observed means/SDs, mean imputation, constant-column disabling, and all-informative-missing abstention are implemented. There is no feature/cutoff/hyperparameter selection. The policy was written before these direct fits; this remains an exploratory analysis after previous cohort work. The target is recorded condition, not independently verified use; probabilities remain uncalibrated.

All 14 held-out direct fits and two final all-person fits converged. Independently recomputed preprocessing plus sklearn refits of all 14 held-out models agreed within 3.13e-9 in probability. Eight synthetic regressions passed. The independent source-to-model audit checked raw aggregation, every fold's training people/moments, model replay, and paired losses; the largest aggregation discrepancy was 7.11e-15.

Reproduce the models and comparison with one command from this directory:

```sh
python3 compare_direct_fixed18.py
```

Verification:

```sh
python3 -m unittest discover -s . -p 'test_comparator.py' -v
python3 audit_comparison.py
```

After relocating, supply `--repo /path/to/Pilot-IA-MmLA-main` to the model command. Inputs remain at their source paths. The eight regressions cover unequal clip lengths, selected-window filtering, unknown versus zero values, observed training moments and disabled columns, train-mean imputation and target-free prediction, complete-input abstention, participant/class guards, and probability-loss/threshold calculations. Each targets a concrete mutation noted in its test.

`POLICY.md` contains the pre-fit comparison policy; `summary.json` records source hashes and both scopes. Each scope contains seven fold models, a final all-person fit, raw participant/recording summaries, a predictor matrix, held-out predictions, paired person losses, support counts, and sklearn audit. `independent_source_model_audit.json` contains the independent check results. Earlier models and the primary 63-feature association family were preserved.
