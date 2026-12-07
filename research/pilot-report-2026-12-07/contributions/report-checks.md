# Numerical checks for the full pilot report

`numeric-manifest.json` compiles 22 sealed sources. Values remain fractions unless a field explicitly says percent, per 1,000 tokens, seconds or degrees. No models, additional feature searches or inferential tests were run to compile it. `build_numeric_manifest.py` is reproducible from the existing checkout.

## Populations and denominators

Seven independent people: three assigned-assisted, four unassisted. There are 105 source files: 84 interview, seven practice, seven final reading/paraphrasing and seven device-test files (canonical extraction role `unreferenced`). Interview feature grids contain 1,487 full five-second windows from 83 recordings; one source is shorter than five seconds. The automatic response-selected scope contains 1,410 windows. Stage-1 supervision/metrics use 1,423 assessable windows from 82 recordings; 64 insufficient/unknown windows are excluded there. Those 64 remain prediction inputs in whole-recording Stage-2 sequences.

The six-report-profile analysis also has 83 usable recordings, but **not the same 83**: it includes short P04 Fermi-03 and excludes P07 Behavioral-03, which has no six-mode protocol denominator. It considers all 84 raw interview responses. Do not equate these populations merely because the counts match.

## Keep the clocks separate

| Role | Source media seconds | Original session response seconds | Full windows | Selected windows |
|---|---:|---:|---:|---:|
| Interview | 7,645.929692 | 7,637.918780 | 1,487 | 1,410 |
| Practice | 188.572083 | 187.926120 | 34 | 34 |
| Final reading/paraphrasing | 448.803188 | 448.075740 | 87 | 87 |
| Device/unreferenced | 47.251168 | unavailable | 6 | 6 |

Source media totals 8,330.556131 seconds across 105 files. Original session response durations total 8,273.920640 seconds across 98 responses. Their total difference includes seven device files with no response-duration counterpart; it is not a clock-error estimate. Per-person/role figures are in `duration_clocks.by_person`. Multiplying windows by five gives grid exposure, not full media/session duration. The short clip is 2.7972 seconds on its session clock versus 2.935354 seconds on the audited source media clock.

## Inventory versus fitted predictors

There are 79 declared numerical fields: 64 behavioral fields with observations, 13 without qualified values, and two quality diagnostics. The original association family contains 63 tested behavioral fields; one additional behavioral field is descriptive only. In the selected 1,410-window population, 26 fields pass the available-feature coverage screen. A descriptive 20-field core is jointly present in 1,272/1,410 windows (90.21%).

The original fitted 18-field inventory is a different list. It is jointly observed in 1,111/1,487 full interview windows (74.71%), or 1,074/1,410 selected windows. Do not describe the fitted 18 as the descriptive 20-field core or claim 90% joint coverage for the fitted 18. All 13 unavailable fields are explicitly listed in the manifest.

## Stage-1 mode scores

The manifest contains every six-mode metric at display thresholds 0.5 and 0.3, and the saved training-prior baseline at 0.5. The true binary reference stays occupancy fraction ≥0.5. Each eligible recording has total metric weight one; seven people remain the independent sample. The prior's 0.3-threshold comparison was not saved and is explicitly null, rather than newly calculated.

At 0.5, remembering overall accuracy is 94.86% while recall is zero and precision is undefined: correct negatives dominate. Lowering the display threshold increases the fraction of eligible windows receiving any protocol tag from 292/1,423 (20.52%) to 1,089/1,423 (76.53%). This is sensitivity analysis on the same OOF scores, not improved independent validation. The continuous Stage-2 inputs are unchanged. Stage-1 expected Brier against fractional report occupancy is not detection accuracy or simply squared error to occupancy; the manifest preserves the distinct saved fields.

## Condition-prediction representations and units

| Procedure | People correct | Assisted found | Unassisted correct | Balanced accuracy | Brier | Cross-entropy |
|---|---:|---:|---:|---:|---:|---:|
| Original person-level two-stage | 5/7 | 1/3 | 4/4 | 0.6667 | 0.2076 | 0.5975 |
| Recording model, then average each person's probabilities | 4/7 | 0/3 | 4/4 | 0.5000 | 0.2404 | 0.6733 |
| Six retrospective reported-mode profile reference | 5/7 | 2/3 | 3/4 | 0.7083 | 0.2310 | 0.7005 |
| Direct fixed18, full windows | 1/7 | 0/3 | 1/4 | 0.1250 | 0.5803 | 1.6511 |
| Direct fixed18, selected windows | 1/7 | 0/3 | 1/4 | 0.1250 | 0.5034 | 1.3308 |
| Sparse full, fixed k=1 | 3/7 | 0/3 | 3/4 | 0.3750 | 0.2749 | 0.7360 |
| Sparse full, fixed k=2 | 3/7 | 0/3 | 3/4 | 0.3750 | 0.3954 | 1.2519 |
| Sparse full, fixed k=3 | 3/7 | 0/3 | 3/4 | 0.3750 | 0.3108 | 0.9438 |
| Sparse full, nested k/C | 3/7 | 0/3 | 3/4 | 0.3750 | 0.4218 | 1.2135 |
| Sparse selected, fixed k=1 | 5/7 | 2/3 | 3/4 | 0.7083 | 0.1586 | 0.4792 |
| Sparse selected, fixed k=2 | 5/7 | 2/3 | 3/4 | 0.7083 | 0.1576 | 0.4681 |
| Sparse selected, fixed k=3 | 5/7 | 2/3 | 3/4 | 0.7083 | 0.1689 | 0.4977 |
| Sparse selected, nested k/C | 5/7 | 2/3 | 3/4 | 0.7083 | 0.1820 | 0.5347 |

The separate recording-level model scores 83 eligible clips with each person's total evaluation weight one: accuracy 0.5357, balanced accuracy 0.4931, Brier 0.2663 and cross-entropy 0.7380. **It is not a seven-person accuracy or a frame-level result.** Its weighted accuracy cannot be converted directly into an integer count correct. A fixed probability 0.5 reference gives Brier 0.25 and cross-entropy 0.6931. The LOPO training-prior hard baseline's 0/7 reflects class counts and the ≥0.5 tie rule; it is not a persuasive improvement benchmark.

Three different representations can each yield 5/7 while finding different participants. The reported-mode profile reference is retrospective self-report input, not an automatic/oracle model. Selected-window models are post hoc scope sensitivities. Reversing the old direct18 test scores produces 6/7 only after inspecting the outcomes; it is not validated performance. The best of 50 univariate classifiers also gives 6/7, but its search-aware exact maximum-statistic p is 29/35, not independent winner validation. All current people have been repeatedly examined.

## Reported profiles and feature ranking

Six protocol-report union exposure is 7,065.055048 seconds. Custom-only exposure is 268.106040 seconds; uncertain-only is 23.303024 seconds. Original all-substantive union therefore differs from the six-protocol denominator. Per-recording shares divide each mode's own union by the six-mode union, then average usable recordings equally within person. Cross-label overlap permits summed shares above one (maximum 1.3660). Zero denominators remain six nulls; a zero share means not reported on known protocol time, not psychological absence.

Assisted versus unassisted mean shares: wording 30.73%/10.82%; working-out 12.97%/34.28%; remembering 0%/8.97%. All six exact group-mean-difference tests share their own six-mode BH/BY/Holm family. These comparisons and the retrospective model use different target denominators from original Stage-1 report occupancy.

For the original 18 features, the manifest includes all signed rank-biserial deltas, 100×absolute separation scores, tied competition ranks, 126 leave-one-person rank/effect ranges, saved univariate LOPO evidence and full-window sensitivity. A separation score of 100 is observed raw ordering, not 100% model accuracy or importance. Twelve cross-group pair orderings reuse seven people. Original p-values test absolute mean difference, and preserve the original 63-feature correction family. Leave-one-person figure ranges are descriptive sensitivity, not confidence intervals.

## New descriptive context figures

Gaze-pitch group differences: interview +3.6107°, final reading/paraphrasing +1.6795°; paired interview-minus-reading difference +1.9313°. P05 changes +8.0393°; descriptively omitting P05 changes the paired group difference to −0.1034°. Retain P05. Practice gaze has only two assisted and four unassisted participants. Correlations use at most seven people and do not identify camera geometry or psychological mechanisms.

Conditional candidates per 1,000 recognized tokens, assisted/unassisted: case 5.7614/8.6078; Fermi 10.7607/1.5291; logic 17.6532/10.2581; behavioral 2.7547/4.1616. Rates pool qualified windows within recording before equal-recording/person aggregation; they are not rates from pooling all participants' tokens. Task/order is confounded. Overall conditional rates are 0.9092/0.6139 per 100 tokens, a different unit from the figure.

Uncomputed metrics remain null with reasons; undefined precision remains undefined. No missing measurement, unknown report, calibration status or human event verdict is silently converted into a negative finding.
