# Final pre-fitting amendments

These amendments were recorded while extraction was still running, before seven-person model fitting or held-out score inspection. Earlier policy snapshots, controls, alerts and code archives remain intact. They are amendments to an inspectable analysis record, not external preregistration.

## Prediction unit

The requested application predicts assistance condition from each recording's mode-probability sequence. We therefore retain the original participant-aggregate Stage 2 baseline and additionally fit a recording-unit Stage 2 classifier. Both are reported, without selecting a method according to its score.

The recording-unit classifier uses the same six protocol modes and eighteen fixed sequence descriptors, L2 logistic C=1, and the same nested participant-excluded Stage 1 generators. Each training person has total objective weight one, shared equally by that person's usable recordings. Observed-feature moments are learned from training people only. Predictions are reported for each eligible held-out recording and also averaged within each held-out person. The independent sample remains seven participants. Source assignments are recorded conditions, not verified actual assistance use.

## A source shorter than the fixed window

The 5D participant's fermi-03 clip C8CF761F is 2.935354 seconds long, with 0.416 seconds of detected valid speech. The frozen ASR rule correctly skipped transcription for insufficient speech. It contains no full five-second window. Physical measurements and five derived events are retained; language remains unavailable, and no mode or assistance-window probability is invented. The recording remains in the source inventory and sequence output with an explicit whole-source unmodeled interval. Recording-level performance eligibility is defined before fitting by availability of a full source-origin five-second window; other eligible-recording failures or abstentions suppress complete-cohort headlines.

## One observed video timestamp collision

Original source B480614D from participant 0B has one exact duplicate video PTS: decoded frames 31 and 32 share 1.09986 seconds. Their pixels differ: the earlier frame is black and the later frame shows the camera scene. All 3,991 frames decode, all original file hashes verify, and the original media/export audit remains failed for its nonmonotonic timestamp. A separate source-specific frozen recovery rule keeps the last decoded frame at the equal PTS and excludes the earlier zero-presentation-duration frame. It produces 3,990 positive-duration, ordered intervals without changing source bytes, re-encoding, shifting clocks or changing the annotation timeline. The fourteen other recordings were individually admitted after their own successful integrity/decode checks.

The entire first five-second visual window is conservatively quarantined. Visual event and motion-reference rules are recomputed from saved neural outputs starting at five seconds; no event or trailing reference is carried across the quarantined interval. Audio measurements keep their independent source-quality gates. This is source-error handling, not outcome-based feature or model selection. The original failed audit, scoped admission, all timestamp rows, recovery controls and code/wrapper hashes are preserved.

## Frozen implementations

- Original raw extraction package: `e3d30015f661b964ddce9265b89343bd35fce130082da52646a6a4873cd6b691`.
- One-source raw timestamp-recovery fork: `73b4282e8fe8680afbfc6d3d896087ea93538889802cf6c06044533888ee94ec`; only media.py and pipeline.py differ from the raw package.
- Final feature/model package: `528328a33053188a7a3a8bb0bb6e52312da264d33dac4f5032bd70b9e81cc84b`, archived in model-code-freeze-v4 after 472 tests and 154 subtests passed.

Fixed feature names, target definitions, the five-second grid, outer participant splits and model hyperparameters remain as specified. New participants were used for disclosed measurement checks and repairs, so their held-out results are not an untouched external measurement-development test. The task bank is identical across all seven people; these estimates concern new people on the same tasks.
