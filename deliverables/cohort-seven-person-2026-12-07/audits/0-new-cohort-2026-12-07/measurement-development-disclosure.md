# Measurement development disclosure

The original eighteen Stage 1 feature names were selected using the FD23 development recording. Before fitting the seven-person models or inspecting their held-out scores, the first new P06/P03 extraction outputs revealed zero-duration ASR words. The speech measurement rules were repaired using that source evidence: unresolved words remain in the saved data, their containing ASR segments define conservative missingness intervals, and lexical sequences cannot cross those intervals. No word times or reference labels were invented.

The real-data repair control used P06 response `7DF8B827-22EC-4EA6-824D-8714E84B0264`. It retained 21 of 23 windows for applicable ASR measurements and masked the two windows intersecting the uncertain segment. Acoustic measurements retained their separate qualification gates. The original extraction receipt and its partial completion flag were preserved.

Sparse source framing and clock checks also used new P06, P03, and 5D source footage before model fitting. Accordingly, the six additional participants are new to the original feature-name selection but are not an externally isolated or entirely untouched measurement-development cohort. Describe their results as participant-held-out estimates after the disclosed measurement repair, not as an independent external validation.

The repaired implementation was archived in `model-code-freeze/snapshot.json` before fitting the new cohort. Model settings, predictor names, class assignments and targets were not selected using seven-person held-out scores. Future outcome-informed changes require a separate run and disclosure.
