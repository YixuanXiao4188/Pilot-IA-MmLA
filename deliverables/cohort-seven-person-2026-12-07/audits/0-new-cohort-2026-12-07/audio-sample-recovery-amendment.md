# Audio sample-overlap recovery amendment

This amendment records a source-quality repair before seven-person model fitting or held-out score inspection. Earlier failed receipts, policies and code archives are preserved.

B480614D has three overlapping native AAC sample spans and three corresponding resampled spans, despite strictly increasing frame-start timestamps. All occur before 1.088 seconds. The ambiguous resampled overlap union is 0.0428125 seconds. The source-specific recovery uses the union of native and resampled ambiguity with a 20 ms guard on either side, rounded outward to the original 16 kHz sample grid. The resulting invalid masks are [0.11225,0.169375], [0.275,0.324], and [1.0455,1.105375] seconds: 2,656 samples, or 0.166 seconds.

Sample indices and clocks are unchanged. These intervals are zero-padded as unknown input and excluded from valid audio exposure; they are not treated as observed silence. The first five seconds retain 96.68% valid audio exposure. All 2,079,077 samples after two seconds reproduce the original resampled chunks bitwise. Existing channel/opportunity gates apply without changing their thresholds. The separate visual quarantine remains the entire first five-second window.

The audio-only attempt reused four sealed visual/OpenFace raw files bitwise with a per-file checksum ledger. Only audio models and deterministic derivatives were rerun. The previous failed receipt remains unchanged and is explicitly superseded by a distinct, complete canonical attempt. The new attempt has 157 timed ASR words and zero untimed words; all raw engines completed. The original video/media/export failed audit status remains visible.

The isolated audio-recovery code fingerprint is 5a02616242650f19178883f029d86e9f89c79e042edd6706f44aa5cd88ff8808; controls, code/wrapper hashes, sample traces, invalid masks, copied-artifact hashes and explicit alert resolutions are retained. The frozen feature/model package remains 528328a33053188a7a3a8bb0bb6e52312da264d33dac4f5032bd70b9e81cc84b. No feature names, targets, model settings or folds were changed.

An actual postprocessing control produced 26 source-aligned windows: all first-window visual measurements remain missing/unqualified, while 16 independently qualified speech measurements are retained there. A failed attempt and its replacement count as one source, not two observations.
