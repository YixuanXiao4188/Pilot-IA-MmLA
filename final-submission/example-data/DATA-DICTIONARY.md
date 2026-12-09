# Real derived-data example

`real-data-example.csv` contains the seven pseudonymized participants and the
eighteen original behavioral model inputs in the **selected-response scope**.
These are real measurements from the completed pilot, copied from the existing
aliased repository analysis tables. They are not synthetic rows or human-validated
psychological measurements. No recording, transcript, original identifier or
device/session timestamp is included.

## Row unit and aggregation

One row is one participant. The source scope contains 1,410 automatically
selected five-second interview-response windows. For each feature, the analysis
averages observed qualified windows within a recording, then averages observed
recording means equally within a participant. A group mean averages its
participants equally. The three assigned-assisted participants are P02, P04 and
P05; P01, P03, P06 and P07 are unassisted.

The numeric strings in all 126 feature cells retain the source precision. All
seven participants have a value for each of these eighteen aggregate inputs.
That does **not** mean the inputs were jointly observed in every window: the
fixed eighteen-input set was jointly available in 1,074/1,410 selected windows
(76.2%). The separately reported twenty-field descriptive core is a different
inventory with 90.2% joint selected-window coverage.

An empty cell means missing/unqualified measurement, not zero. This particular
participant-summary file has no empty feature cells. A numeric zero is an
observed zero under the relevant measurement rule. Conditional opportunities
and aggregation denominators differ by feature.

## Metadata columns

| Column | Meaning |
| --- | --- |
| `participant_id` | Stable repository alias P01–P07. It is not an original participant/session identifier. |
| `assigned_assisted` | `1` = researcher-assigned Cluely assistance, `0` = researcher-assigned no external assistance. Assignment does not authenticate actual suggestion exposure or uptake. |

## Feature columns

Every feature is a participant mean of the window-level quantity described
below. A count column can therefore contain a fractional value. Count means
must not be read as total events, candidates per 1,000 tokens or events per
minute unless that denominator is explicitly in the column definition.

| Column | Stored unit | Measurement and interpretation limit |
| --- | --- | --- |
| `research_speech.conditional_phrase_candidate_count` | Mean candidates per qualified 5-s window | Matches English conditional forms such as “if,” “unless,” “assuming that” and “provided that.” Not verified reasoning clauses. |
| `research_speech.immediate_repetition_count` | Mean episodes per qualified 5-s window | Exact adjacent repeated tokens detected in ASR. Not verified disfluency or a measure of answer quality. |
| `research_speech.phrase_repetition_count` | Mean episodes per qualified 5-s window | Exact adjacent repeated 2–5-token phrases, using a longest-first rule. |
| `research_speech.silent_pause_count` | Mean pause onsets per qualified 5-s window | Fully observed internal VAD gaps of at least 0.2 s, assigned by onset. VAD does not establish speaker identity. |
| `research_speech.silent_pause_fraction` | Fraction, 0–1 | Fully observed internal-pause overlap divided by valid source-audio duration. Multiply by 100 for percent. |
| `research_speech.silent_pause_rate_per_valid_minute` | Pause onsets per valid minute | Window-level onset/valid-audio-minute rate, then recording/person aggregation. Not a pooled whole-person count divided by duration. |
| `research_speech.tentative_phrase_candidate_count` | Mean candidates per qualified 5-s window | Matches tentative lexical phrases, without semantic stance or uncertainty verification. |
| `research_visual.head_pitch_mean_deg` | Degrees | MediaPipe-derived head pitch. Mathematical model axes and camera setup remain relevant. |
| `research_visual.head_relative_hold_fraction` | Fraction, 0–1 | Low head motion relative to preceding local movement. Does not establish stillness of unobserved limbs. |
| `research_visual.head_speed_mean_deg_s` | Degrees/s | Estimated head angular-speed magnitude. |
| `research_visual.head_yaw_mean_deg` | Degrees | MediaPipe-derived head yaw, not a calibrated viewing target. |
| `research_visual.model_gaze_pitch_mean_deg` | Degrees | OpenFace camera-relative gaze pitch. Its sign is a model coordinate; anatomical up/down and screen targets are uncalibrated. |
| `research_visual.model_gaze_speed_mean_deg_s` | Degrees/s | Coarse 5-Hz camera-gaze angle-change speed. Cannot establish fine saccades or word-level reading. |
| `research_visual.model_gaze_yaw_mean_deg` | Degrees | OpenFace camera-relative gaze yaw. Does not identify an AI window or material being viewed. |
| `research_visual.relative_gaze_excursion_count` | Mean events per qualified 5-s window | Completed, uncensored axis-specific excursions relative to an initial model-angle baseline; axes may overlap. |
| `research_visual.relative_gaze_excursion_during_nonvad_fraction` | Fraction, 0–1 | Excursion occupancy during valid model-gaze/audio time without detected VAD speech. Not a planning label. |
| `research_visual.relative_gaze_excursion_occupancy` | Fraction, 0–1 | Union of axis-wise relative excursions divided by valid gaze time. Not verified looking away from an interviewer. |
| `research_visual.relative_gaze_return_count` | Mean events per qualified 5-s window | Observed axis-specific returns to the initial model-angle baseline, not returns to a known screen target. |

The feature definitions and qualifying rules are implemented in
[`research_speech.py`](../../analysis/pilot_features/research_speech.py) and
[`research_visual.py`](../../analysis/pilot_features/research_visual.py).
The selected-response mask is automatic prompt-region handling, not
human-verified diarization. ASR may omit or introduce candidate words, and
camera-relative angles have not been validated against calibrated screen gaze.

## Run the small demonstration

From the repository root, use Python 3.9 or later with no third-party packages:

```sh
python3 final-submission/example-data/demo.py
```

The default data file resolves relative to the script, rather than the current
directory; from another directory, invoke the script by its full path. To supply
another file with the same columns, use `--csv PATH`.
The demonstration checks row/label integrity, reports missing cells to stderr,
and prints equal-participant group means and their difference as CSV to stdout.
It does not fit a model, select features or compute significance tests. For
example, the gaze-pitch means are approximately +1.96° and -1.65°, a +3.61°
between-group difference. The degrees describe a machine-estimated angle; they
do not establish a psychological mechanism or reliable assistance detection.

Seven rows support this descriptive example. They do not form a new external
test set. The full analysis has repeatedly inspected these participants, and
the supplied labels identify assignment, not verified AI use.

## Provenance

See `PROVENANCE.json` for the pinned repository source commit, source-byte hashes,
column join and exact-copy verification. The source tables and broader
reproducibility files remain in the repository. The example deliberately
contains no raw media or transcript context.

The repository is private. Its URL does not by itself grant access; the
submission owner must give the instructor access to the submission materials.
