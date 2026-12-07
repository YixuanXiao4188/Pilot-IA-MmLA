# InterviewPilot complete offline extraction suite

## Current seven-person study

The seven-person analyses supersede the single-person development results below.
Read the [research index](../RESEARCH-INDEX.md), [42-page report](../deliverables/pilot-report-2026-12-07/AI-Assistance-Mock-Interview-Pilot-Report.docx) and [presentation](../deliverables/pilot-presentation-2026-12-07/Pilot-Study-Presentation.pptx) for the exact inventories, scopes and results. Saved numeric inputs, targets, fitted coefficients, held-out predictions and frozen model code are published under `reproducibility/cohort-seven-person-2026-12-07/`. These are remapped publication copies, not replacements for canonical local outputs.

The final cohort has three assigned-assisted and four unassisted participants.
Hold out whole participants. Never split windows randomly across train/test.
Missing or uncertain report reference time is excluded from supervised mode
metrics, not converted to negative labels. Apparent coverage and operational
test success do not establish human measurement accuracy or psychological meaning.

## Two-stage temporal learning

```sh
.local-data/ml-env/bin/python -m pilot_features train-two-stage \
  .local-data/results/literature-features-2026-12-07 \
  --out .local-data/models/NEW_TWO_STAGE_RUN

.local-data/ml-env/bin/python -m pilot_features predict-modes \
  MODEL.json EXTRACTED_RESEARCH_WINDOWS.jsonl.gz \
  --out NEW_MODE_PROBABILITIES.jsonl.gz
```

Stage 1 fits independent sigmoid models to source-bound participant-report
occupancy in five-second windows. Concurrent labels remain independent;
unknown/uncertain-only reference time and unsupported labels stay masked.
Whole recordings are held out for the current single-person exploratory run;
with at least three people the evaluator holds out whole participants.
Preprocessing is trained within each fold. Scores are not independently calibrated.

Stage 2 derives probability trajectory descriptors and provides a fixed small
logistic assignment baseline. Nested evaluation rebuilds Stage 1 inside each
outer participant holdout; ordinary global OOF or training-set probabilities are
not accepted as proof of a valid two-stage test. Recorded assignment and verified
actual assistance use are separate target tracks.

The first actual run is `.local-data/models/two-stage-2026-12-07/`: 164 interview
windows, 134 sufficiently annotated windows, and three fitted mode channels
(`taking-in`, `remembering`, `working-out`). `wording`, `following` and `mixed`
remain unsupported. The cohort has one unassisted participant, so Stage 2 returns
`insufficient_classes_and_people` with no fitted model or assistance score.
Read its report for mixed first-stage results and the training-prior comparison;
execution success does not establish mode accuracy or assistance detection.

## Literature-derived feature extraction, verified 7 December 2026

The 18-family literature framework now has an additional implemented extraction layer:
`research_visual.py`, `research_speech.py`, `research_activity.py`, and `research_pipeline.py`.
New full-profile extraction runs it by default on the whole recording and joins
its values to selected modeling windows by exact source timestamps. Its explicit
feature registry and qualification rules are in the generated
`feature_dictionary.json`; `FEATURE-STATUS.csv` maps all 18 research families,
including those blocked by capture. The older catalog below describes the
original broad extraction suite, not completion of all 18 research constructs.

Upgrade already verified saved tracks without running neural models again:

```sh
bash scripts/extract-research-features.sh \
  .local-data/results/397_MMLA \
  .local-data/results/literature-features-new-run
```

The destination must be fresh and outside the input extraction tree. Source
bindings, sealed component metadata and runtime artifact paths are validated
before reuse. Unknown measurements remain null; qualification is determined by
declared channel exposure and event opportunity, not by whether an estimate was
returned. Both all-window and qualifying-window completion are exported.

The completed real-data run is `.local-data/results/literature-features-2026-12-07/`:
15 recordings, 182 full-source five-second windows, all 162 original analysis
windows preserved, including 144 interview windows from one participant.
`ml/X_core_complete.csv` contains 133 rows and 18 nonconstant measurement columns
(92.36% jointly complete interview windows). `ml/X_all_measured.csv` retains 51
variable measurements with their original missingness; a separate voiced-speech
matrix has 60 rows and eight acoustic/timing fields. These numbers describe this
development collection, not population accuracy or 18 fully captured constructs.

Predictor matrices are separate from identity/task metadata and participant
reports. The fixed learner accepts explicit registered research features through
`train --features-file .../ml/feature_selection.json`; its default compact feature
set remains unchanged. Unknown-label templates cannot train as negatives. Column
selection, imputation and normalization must be fitted inside training folds for
independent evaluation. No cross-person ML result can be established from this
one-participant collection.

Report standalone gaze separately from gaze–speech coordination. The research
layer implements seven standalone measurements (horizontal/vertical model
angles, angle-change speed, relative excursion count/occupancy/return count and
complete excursion duration) and four speech-conditioned overlap/lag measures.
The high-coverage core includes six standalone gaze columns and one non-VAD
coordination column; duration and the other coordination fields are conditional.
These approximately 5 Hz uncalibrated angles are not text-registered fixations
or saccades.

Pupillary response belongs under **future possible extensions**. Future capture
could add validated pupillometry, optical-context controls, predefined baselines
and blink/artifact masks to test incremental predictive value. It is not a
measurement extracted from the present recordings or a specific thought marker.

Version 0.2 implements the documented interview measurements and relevant EZ-MMLA-style video modalities in one local pipeline. All model inference uses local files. Source recordings, models, derived identifying data and quality images belong in the ignored `.local-data/` folder; recordings and transcripts are not uploaded to inference services.

The replacement [feature catalog](FEATURE-CATALOG.json) lists every implemented family and its method. The original 35-family registry was unavailable, so this is an explicit replacement inventory rather than a claim of identical legacy column names. A family is not one independent predictor. The compact primary dictionary remains 12+2; the expanded table contains many correlated descriptive fields.

## Run the full collection

The prepared environment is `.local-data/ml-env` (Python 3.12 on macOS arm64). Official model assets have been downloaded and verified. From the repository root:

```sh
bash scripts/extract-video-data.sh /absolute/path/to/recording-folder
```

The wrapper uses the full suite, retains every study role and resumes verified results. Supply a second argument to choose the output folder. The equivalent detailed command is:

```sh
.local-data/ml-env/bin/python -m pilot_features run \
  /absolute/path/to/recording-zips-or-videos \
  --out .local-data/results/study --profile full --roles all --workers 2 --resume
```

A file, a folder containing multiple study ZIPs/directories, or ordinary recordings can be supplied. The runner audits exports, processes clips in isolated recording workers, releases temporary media after each clip, preserves study roles and builds a combined dataset. It extracts completed interview, practice and reading clips; interrupted/unreferenced media are separately identified. They are never silently added to the main interview training population.

`--resume` verifies source/configuration/code fingerprints and derived-artifact SHA-256 manifests. It reuses complete unchanged results. Changed or incomplete attempts are preserved and retried in a separate attempt directory. Report content is fingerprinted, so editing annotation boundaries, text or uncertainty invalidates a stale report cache even when the annotation count is unchanged. Dataset collection selects one intact canonical receipt per source hash, so duplicate exports and superseded response masks are not combined or counted twice. A corrupt source or missing engine is reported explicitly while other source exports continue.

## Implemented measurements

| Area | Available output |
| --- | --- |
| Face and head | 478 face landmarks, facial matrices, pitch/yaw/roll, head-relative-shoulder motion, stillness, nod/shake and excursion/return candidates |
| Gaze and eyes | OpenFace gaze angles and changes, eyelid geometry, blink/closure/wink candidates, durations, rates, boundary censoring and valid-eye exposure |
| Facial activity | Eight AU cosine-score trajectories and summaries; 52 MediaPipe blendshapes; eight expression-head logits/scores |
| Body and hands | Pose/world landmarks, shoulder tilt, upper-arm/elbow/wrist geometry, consistent hand tracks, motion/acceleration, projected face/mouth/chin proximity and support candidates |
| Hand gestures | Actual MediaPipe GestureRecognizer scores and episodes, with separate observed segments, observed onsets and complete durations |
| Audio and prosody | Silero speech/probability tracks, internal pauses, onsets, F0 and amplitude dynamics, HNR, jitter/shimmer, formants, spectral descriptors and utterance-ending pitch slopes |
| Speech and language | Local Whisper draft/word times, token rates/diversity, filler identity/duration/flanking gaps, repetition/ngram/repair, hedge/recall/nonanswer/source/metatalk cues and heuristic content onset |
| Additional video modalities | COCO object boxes/scores, color components, ArUco markers, anatomical RGB/BVP tracks and POS/CHROM pulse candidates with abstention |
| Additional audio model | The six-category Wav2Vec2 ONNX model referenced by EZ-MMLA, with raw logits/scores and valid-speech eligibility |
| Reference data | Original participant interval reports, uncertainty, window overlaps, assignment provenance, question-bank snapshot and transcript-reference revisions |
| Analysis tools | Fixed grouped L2 models, training-only transforms, person-held-out display evaluation, opposite-arm paired assignment evaluation and inspectable split/prediction artifacts |

Event labels such as blink, nod, prolonged voicing, repair and near-chin support are explicit operational candidates with inspectable evidence. Projected hand proximity does not prove physical contact or writing. Expression-model scores are not verified emotions; pulse candidates are not calibrated physiological or medical measurements. No detector output is treated as observed behavior absence when its source is unavailable.

## Output files

The collection output contains `run.json`, per-source audits, per-clip `extraction.json`, and `dataset/`:

- `all_features.csv`: expanded numeric fields plus separately named identity/time/context metadata. Empty cells are missing, never substituted zeros.
- `dataset.jsonl.gz`: primary/expanded features, valid exposure, missing reasons, original report overlap and explicit unknown targets.
- `events.jsonl.gz`: source-timed event candidates, method evidence and censoring.
- `dataset_manifest.json`: source receipts, canonical selections, duplicates and exclusions.

Each clip also retains raw gzip JSONL trajectories, draft transcripts, independent component statuses, model hashes/configuration, a feature catalog and `qa/contact_sheet.jpg` plus `quality_report.json`. `derived_manifest.json` protects created artifacts for resume. Raw source hashes stay linked to export-relative filenames after temporary media is released.

Longer estimator contexts remain visible as `contexts` in JSONL and `context.*.start/end` CSV metadata, outside predictors. For example, a pulse estimate assigned to a five-second output window can use a trailing 10–20-second context. If that context crosses excluded response time or a response break, its selected-window feature is missing; the native evidence is still retained.

## Decisions already made

All operational defaults are chosen and versioned in code and output metadata; extraction does not stop to request coding choices. Exact rules are in each component's receipt.

- Five-second source-origin windows for the combined table; partial edges remain available in native outputs.
- At least 80% required-channel coverage for ordinary summaries. Pitch has its declared voiced-opportunity gate; extended acoustic windows additionally require 80% source audio.
- Eye events require agreement between blendshape scores and aspect-corrected eyelid geometry, hysteresis and valid visible eyes. Missing frames censor events. Rule v1.2 confirms observed closure episodes with a bilateral core and at most 100 ms for each fully observed unilateral transition; any observed both-open frame separates episodes. It never bridges missing states, source gaps or region boundaries. Onset rates exclude unobserved left-censored onsets; complete durations exclude either censored boundary.
- Head excursions use the declared angle thresholds. Gesture tracking requires reliable handedness/geometry; ambiguous tracks restart. Physical hand contact is not invented from 2D projection.
- Automatic known-prompt alignment uses frozen token-coverage/density thresholds. When no strong initial prompt match exists, the full recording is retained. Raw tracks always precede admission. Silent prompt reading and speaker identity are not established by ASR.
- POS/CHROM pulse estimation requires at least 10 seconds, at least 15 effective FPS, adequate anatomical RGB exposure, stable geometry/lighting and consistent spectral peaks. Short, static-color, motion-corrupted or ambiguous windows abstain.
- Draft ASR is preserved. Filler durations and cue counts refer to recognized/aligned drafts; omitted words cannot be certified as absent. Corrected/independent reference tracks remain separate.
- Original reports and assignment/context fields never enter automatic predictors. Unknown or uncertain targets are not negatives. The main learning command rejects identity/assignment fields and keeps all rows of a person together.

Encoded quarter-turn rotations and reflections are applied consistently without altering source PTS. Arbitrary non-orthogonal/perspective transforms are rejected instead of silently changing geometry. Mathematical image axes and model handedness remain distinct from independently established anatomical directions.

## Individual commands

```sh
# Audit source ZIP integrity, labels, coverage and full media decoding.
.local-data/ml-env/bin/python -m pilot_features audit participant.zip --out .local-data/audits/participant

# Full extraction of one file; default profile is full.
.local-data/ml-env/bin/python -m pilot_features extract interview.mov --out .local-data/features/clip

# One study export, retaining every recording role and reference record.
.local-data/ml-env/bin/python -m pilot_features extract-export participant.zip --out .local-data/features/participant --resume

# Rebuild combined tables from existing receipts without model inference.
.local-data/ml-env/bin/python -m pilot_features dataset .local-data/results/study --out .local-data/tables/study

# Inspect the inventory and environment.
.local-data/ml-env/bin/python -m pilot_features catalog
.local-data/ml-env/bin/python -m pilot_features doctor
```

`--profile core` requests only the original compact extraction path. `--max-seconds 30` or `--visual-stride 3` explicitly marks a preview. A new output path is used for direct extraction; the collection runner manages preserved retry attempts. No extraction result establishes source-specific accuracy merely because execution completed.

Optional supplied source-time regions use `{"reviewed": true, "regions": [[3.2, 42.6], [45, 90.4]]}` with `extract --regions`. Export region files map response UUIDs to such records. Automatic admission needs no supplied regions or human approval; an independent-review flag is never fabricated.

## Transcript references and learning

`review-transcript AUDIO_RESULT_JSON --out DIR` creates immutable drafts and reference templates. `import-reference REFERENCE --audio-result JSON --out DIR --reviewer agent` imports TXT or timed JSON/JSONL; `--independent` may be used only for an actually independent reference. WER/CER require a supplied independent-reference attestation. Independence is recorded, not automatically verified; an edited ASR draft must not be presented as an independent reference.

Labeled training JSONL rows have `participant_id`, `features`, `target` (0/1), `assessable: true` and `target_source`. Unknown target rows stay excluded. Recognized provenance tracks are independent researcher codes, agent observations, participant reports, assigned condition, rule proxies and synthetic controls; tracks cannot be merged silently.

```sh
.local-data/ml-env/bin/python -m pilot_features train labels.jsonl.gz --out .local-data/models/display-benchmark
.local-data/ml-env/bin/python -m pilot_features train dataset.jsonl.gz --mode assignment --out .local-data/models/assignment-benchmark
.local-data/ml-env/bin/python -m pilot_features predict model.json windows.jsonl.gz --out .local-data/predictions.jsonl.gz
```

The learner freezes L2 logistic regression at C=1 and threshold 0.5, with per-person total weight one and training-only person-balanced imputation/scaling. Display validation holds out whole people; its support gate requires eight positive-contributing people, eight negative-contributing people and 20 positive episodes. `--exploratory-small-sample` explicitly records a relaxed software/feasibility run. Failed folds are not dropped to improve scores.

Assignment mode aggregates only recorded condition from main-interview rows: equal weight within each question, then equal question means, one row per person and five frozen predictors. It holds out one person per arm and reports partner-wise correctness, not 56 independent people or actual momentary AI use. No independent labels or trained participant result are invented by the extraction command.

## EZ-MMLA mapping and limits of the capture

The suite reuses the [EZ-MMLA speech-expression model](https://mmla.gse.harvard.edu/tools/speech-emotion-recognition/) and the same broad measurement families in the [tool catalog](https://mmla.gse.harvard.edu/tools/). It runs everything locally rather than uploading participant recordings to a website.

MediaPipe supplies body/hand measurements; OpenFace supplies gaze/AUs/expression scores; faster-whisper supplies speech content; torchvision SSDLite supplies COCO objects; OpenCV supplies colors/markers. POS/CHROM are explicitly classical alternatives to the site's TS-CAN, not an assertion that TS-CAN was installed. Redundant versions of pose or object models are not separate independent measurements. Method/source/model-revision mappings are recorded in `registry.py` and each run's catalog.

Exact application/screen gaze requires missing calibration/screen geometry. Actual Cluely consultation requires tool telemetry or other direct evidence. Private thought is not a camera signal. These are missing observations, not extra software switches, and are not manufactured as verified features.

## Recreate and verify

```sh
ML_PYTHON=/absolute/path/to/python3.12 bash scripts/setup-ml.sh
.local-data/ml-env/bin/python -m pytest analysis/tests -q
```

`requirements-lock-macos-arm64.txt` pins the tested platform stack. OpenFace's official wheel retains historical training pins, so setup installs its version separately with `--no-deps` using `requirements-openface-inference.txt`; its inference adapter is tested against this explicit stack. `pip check` reports those upstream metadata differences. Package metadata is not rewritten. One OpenCV wheel owns the `cv2` namespace.

Verification receipts are local under `.local-data/extraction-audit/`: positive/negative gaze and expression examples, a real positive hand gesture, known-tone acoustics, synthetic blink/closure and timing boundaries, object/color/marker controls, known-pulse recovery with quality abstention, real speech-model inference and complete synthetic-export runs. Test counts and final source/code/model hashes are recorded in the verification receipts. Participant checks are recorded separately from software controls. The supplied participant export has completed all 15 recordings under `.local-data/results/397_MMLA`. Dated QA and provenance receipts are under `.local-data/extraction-audit/397_MMLA-final/`. This participant informed measurement fixes and is development data, not an untouched independent benchmark.

Recording workers: `run` and `extract-export` accept `--workers 1` through `--workers 4`. The wrapper uses two isolated processes. Each worker owns a separate clip and temporary media; the parent alone writes batch progress and the final dataset. Resume checks the exact code/configuration and artifact hashes. Whole-recording events remain available with `response_admission` tags even when modeling windows exclude a strongly aligned initial prompt. OpenFace and EZ use an anchored 5 Hz source clock with native-frame matching and explicit gap masks; their timestamps remain the actual decoded timestamps.

## Refreshing visual rules from verified tracks

`refresh-visual RECEIPT --out NEW_ATTEMPT --frozen-code ORIGINAL_PACKAGE_DIR` rederives compatible visual-event rules without neural inference or media decoding. It requires original package bytes matching the parent fingerprint and permits only the declared visual-rule/orchestration changes. Other module changes require fresh inference. It checks sealed source bindings and raw-engine records, copies raw trajectories and primary windows byte-for-byte, remaps metadata paths, rebuilds visual/expanded/quality artifacts, and writes explicit parent and code provenance. Parent outputs remain intact. Copied contact sheets retain their original frame selection and are labeled accordingly.

For the supplied archive, source checks found cropped shoulder/hand coverage, sparse quality-eligible pulse estimates, and sampled false fiducial proposals. ASR words remain drafts. Blink candidates include explicit boundary/transition evidence and still require independent references before physiological or population-accuracy claims. The combined dataset keeps all unknown targets unknown.
