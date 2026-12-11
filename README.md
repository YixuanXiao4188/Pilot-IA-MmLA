# Interview Pilot

## Final course submission, 10 December 2026

Start with the [final-submission folder](final-submission/): a matching five-page
Word/PDF paper in the supplied SIGCHI template, three explanatory figures, real
example data and a runnable code bundle. The paper shows the actual study flow,
a 50-second aligned recording example and all seven participant summaries.
[Paper/figure source and data](research/final-paper-illustrated-2026-12-10/)
are included for inspection and reuse. The longer working report is a supplement.
The repository is public as verified 10 December 2026.

## Current pilot results, 7 December 2026

The completed pilot contains **seven participants** (three assigned assisted, four unassisted), **84 interview responses**, and 105 source movies including practice, final reading/paraphrase and device checks. The implemented research layer declares 79 numeric fields: **64 observed behavioral fields, 13 unavailable fields and two quality diagnostics**. A 20-field descriptive core is jointly qualified in 1, 272 of 1, 410 selected-response windows (90.2%). These coverage results establish computability; independent event and gaze-angle accuracy remain unverified.

- [Academic report, editable Word](deliverables/pilot-report-2026-12-07/AI-Assistance-Mock-Interview-Pilot-Report.docx): methods, actual results, all 79 fields, missing information, hypotheses and limitations.
- [Google Slides, current online presentation](https://docs.google.com/presentation/d/1tRr_xpWn24j1PsNWF_5CIHJBB08hyJuqoMea5nKFSS4/edit?usp=drivesdk): the native online version of the 20-slide, four-speaker talk.
- [Editable PowerPoint source](deliverables/pilot-presentation-2026-12-07/Pilot-Study-Presentation-20-Slides.pptx): **20 slides total, no backups**, planned for **four speakers in 15–18 minutes**. Motivation/background on slides 2–4 connects to explicit feasibility, behavior and modeling questions. `Pilot-Study-Presentation.pptx` is the matching canonical copy.
- [English speaking script](deliverables/pilot-presentation-2026-12-07/SPEAKING-SCRIPT.md): native presenter notes contain exactly the spoken paragraphs and handovers only. Speakers cover slides **1–6 / 7–10 / 11–14 / 15–20**, with handovers after slides 6, 10 and 14. Speaker/timing guidance stays on the slides and in documentation; citations remain in visible slide footers, the report and reference ledgers.
- [Research and results index](RESEARCH-INDEX.md): literature review, implementation, feature comparison, model outputs and independent checks.
- [Publication scope](research/presentation-release-2026-12-07/PUBLICATION-SCOPE.md): included work, source-preserving alias remapping and explicit exclusions.

The talk frames an **IA-informed MMLA pilot** around **F: measurement feasibility**, **B: behavior and reported-activity associations**, and **M: recognition and condition prediction**. Understanding externally supported answering and eventual detection of undisclosed assistance motivate the work; the current evidence concerns assigned condition. Detailed sequence-level Interaction Analysis and authenticated assistance uptake remain future work.

Participant-held-out results are exploratory. The original person-level two-stage route classifies 5/7 correctly, finding 1/3 assigned-assisted and 4/4 unassisted people. Sparse direct models in the selected-response scope reach 5/7, finding 2/3 and 3/4 respectively; full-window sparse models reach 3/7. Automatic reported-mode recognition remains weak. No raw-feature comparison survives its saved multiplicity correction, and no reliable detector of actual AI use has been established. All current outcomes target assigned condition, not authenticated use.

The offline researcher suite is documented in [analysis/README.md](analysis/README.md). The 12+2 compact dictionary and earlier single-person results are historical development inventories, separate from the later literature-derived research layer and seven-person analyses.

A native macOS prototype for the interview study: assignment, equipment checks, the researcher-supplied twelve-question bank, camera/microphone recording, replay annotation, and local export. It presents its own prompts and records through AVFoundation; Zoom is not required.

This is development software. Targeted checks now include a completed native camera/microphone session, replay, saved annotations, restart/rechecks, independently verified GUI export, native question-video playback, and a short real Cluely free-plan transcription/suggestion check alongside recording. The user also reported clear picture and speech, without identifying an exact clip. See `VERIFICATION.md` for the evidence and its scope.

## Download for participants

[Download the Mac participant kit, version 0.1.1](dist/InterviewPilot-Mac-Participant-Kit-0.1.1.zip) and follow the included `START HERE.txt`. On the GitHub file page, use the download button to save the ZIP. Participants need macOS 13 or later; the application includes Apple Silicon and Intel support. This update corrects camera setup for 720p cameras and still needs confirmation on the participant's Mac that reported the failure.

The repository contains the application source, tests, build/packaging tools, study prompts, documentation, reviewed participant kits, research reports and publication copies of numeric/model results. Personal videos, audio recordings, original participant/session exports, identity/source crosswalks and local build caches are excluded. Publication copies use P01–P07, remove raw transcript context and distinguish their own byte hashes from canonical source hashes. Some older verification receipts still require private local recordings. The researcher reference answers in `protocol/` are not included in the participant application.

## Build and open

Requirements: macOS 13 or later and an Apple toolchain with Swift Package Manager and the macOS SDK. No Python, Homebrew packages, or third-party Swift dependencies are required to build or run the participant application. The optional researcher-side analysis has its own Python environment described in `analysis/README.md`.

```sh
bash scripts/build-app.sh
open dist/InterviewPilot.app
```

Use `bash scripts/build-app.sh debug` for a debug build. By default, the script builds for the current Mac’s architecture. To include both Apple Silicon and Intel slices in one application, run:

```sh
bash scripts/build-app.sh release universal
```

Universal mode builds arm64 and x86_64 separately, combines the executables with `lipo`, and packages one architecture-independent resource bundle. Compilation for Intel does not establish that the app has been run or hardware-tested on an Intel Mac.

The script copies resource bundles, validates the property list, and applies an ad-hoc development signature. It does not obtain a Developer ID certificate, notarize the app, or change Gatekeeper settings. Participant distribution should use a tested, appropriately signed and notarized build.

Compiler and package caches stay inside `.build/`. If a local Command Line Tools installation cannot link SwiftPM’s `PackageDescription` manifest API, the script can compile the same dependency-free source files directly with `swiftc`. That fallback creates its resource accessor and resource bundle under `.build/`; it does not modify the SDK or installed toolchain. It also handles a duplicate `SwiftBridging` module declaration in affected CLT installations using a build-local virtual file overlay. To select the fallback explicitly, run `INTERVIEW_PILOT_DIRECT_BUILD=1 bash scripts/build-app.sh debug`. Project compilation errors still stop the build.

The app requests camera and microphone access at equipment setup. Permission approval is always the participant’s action. If access is denied, the Camera settings and Microphone settings buttons open the normal macOS recovery path. The app does not reset or edit privacy databases.

## Participant package

Send `dist/InterviewPilot-Mac-Participant-Kit.zip`. It contains the universal production application, `START HERE.txt`, and a file-integrity manifest. It does not contain test recordings, saved participants, researcher reference answers, source code, or a Cluely installer. Participants extract the ZIP, drag the app into Applications, and follow the included guide. They do not need Python, Xcode, Terminal, or Zoom.

**Camera compatibility update — version 0.1.1 (build 2).** Camera setup negotiates supported recording quality in the order 1080p → 720p → high-quality fallback, after connecting the selected devices. A 1080p camera is not required. Actual saved resolution is recorded in the media metadata. The update still needs retesting on the participant's Mac that reported the camera-setup error.

To replace an earlier copy, quit InterviewPilot, extract the new participant ZIP, and replace `InterviewPilot.app` in Applications. Keep existing recordings and the data folder at `~/Library/Application Support/InterviewPilot`; replacing the application does not require deleting them. Reopen the installed copy, use the same participant code on the same Mac, and repeat equipment checks.

If “The camera cannot be added” persists, quit other camera apps or browser camera tabs, reopen InterviewPilot and retry **Allow camera and microphone** or **Refresh camera and microphone**. Test the camera in Photo Booth if needed, then quit Photo Booth before retrying InterviewPilot. If it still fails, send the researcher the exact error or screenshot, Mac model, macOS version and app version.

This kit uses the existing ad-hoc development signature and is **not notarized**. The guide describes Apple's normal first-launch approval for a trusted but unverified app. Managed Macs may prevent that approval; participants should contact the researcher rather than change security protections. See [Apple's first-launch guidance](https://support.apple.com/102445).

Supply the approved study information, a participant code, any assigned condition, and the method for returning the exported study ZIP when sending the package. Cluely is installed separately from its official site only for participants assigned external assistance.

To regenerate and independently verify the kit after building and checking a new app:

```sh
python3 scripts/package-participant-app.py
python3 scripts/verify-participant-package.py dist/InterviewPilot-Mac-Participant-Kit.zip --receipt .local-data/fulltest/receipts/participant-package.json
```

These are researcher/development commands, not participant setup steps. Packaging refuses a stale or testing app and only includes the reviewed production bundle files. The ZIP's SHA-256 is also saved beside it in a `.zip.sha256` file. See `VERIFICATION.md` for package and relocated-launch checks.

## Assignment before equipment checks

The participant enters a study code and selects the instruction they received:

- Assigned to use Cluely.
- Assigned to answer without external assistance.
- No assignment: let the application assign the condition.

For the third option, make one independent 50/50 draw and persist it for that participant code. Reopening the application or entering that code again must return the saved assignment rather than draw again. The record preserves whether the condition was researcher-assigned or randomized, and when assignment occurred.

Independent 50/50 draws aim for equal proportions but do **not** guarantee an exactly balanced cohort. If the researchers need seven versus eight participants, issue those assignments directly. Participants should keep their assigned study code; a different code is a different local participant record.

## Questions and study flow

The bundled bank is `pilot-interview-1`, with `isPlaceholder: false`. It contains the researcher's twelve questions: three case studies, three estimation (Fermi) questions, three logic puzzles and three behavioral questions. All twelve prompts and the three behavioral follow-ups retain the supplied wording exactly. Only the behavioral questions have follow-ups.

The researcher confirmed the supplied case → estimation → logic → behavioral section order, with three questions in each section. Easy/Medium/Hard values are provisional intended-difficulty metadata, not validated item difficulties, and are hidden from the participant interface. The procedure has no prior-knowledge survey.

The self-guided opening appears before the consent confirmation. Condition-specific instructions appear after assignment, and each category's introduction appears at its first occurrence before question capture. The actual question stays hidden until recording starts. Both conditions allow writing notes; assisted participants use Cluely's free plan as their only external assistance for practice and interview answers, stopping it during replay and the final reading comparison.

The bundled configuration is `Sources/InterviewPilot/Resources/questions.json`. Required bank fields are `version`, `isPlaceholder`, `questions`, `readingText`, and `readingPrompt`; optional fields are `openingText`, `assistedInstructions`, and `unassistedInstructions`. Question objects use `id`, `kind`, `difficulty`, `prompt`, optional `followUp` and `mediaFile`, and optional `sectionID`, `sectionTitle`, and `sectionInstructions`. Older configurations and saved sessions may omit the new optional instruction fields.

New participant codes receive the current bank. Existing sessions retain their original question-bank snapshot, including earlier development questions; changing the bundled JSON does not rewrite saved records. A data-directory `questions.json` override takes precedence over the bundle, so check its version when configuring a new study.

To replace the bank without rebuilding, put a compatible `questions.json` in the application's data directory. Put custom video files in its `Media/` subdirectory and reference their relative filenames with `mediaFile`; absolute paths and traversal components are rejected. Alternatively, package video files under the source `Resources/` directory before building. The supplied twelve questions are text only; no researcher-recorded videos were supplied or installed. The native **Read prompt aloud** control remains available.

The researcher source and numerical reference answers are kept outside participant application resources in `protocol/researcher-supplied-interview.md`. Reference values are not validated scoring ground truth. The standalone library reading passage is a retained reference task and was not part of the supplied twelve questions.

Each question and its follow-ups are followed by replay review. In Cluely, choose End Session / Stop before replay; hiding the window does not stop listening. Start a new Cluely session before each subsequent assisted answer. The app records these confirmations as participant reports, not automatically verified state.

Before collection, rehearse the complete twelve-question bank with immediate annotation and the final reading task. Measure answering, review/annotation and setup time separately to set a realistic session duration. The opening does not promise a thirty-minute total session.

## Replay annotations

The editor is designed around selections of at most ten seconds. Participants can select a label or supply their own wording, edit selections, and express uncertainty.

- Adjacent same-label selections remain separate saved selections.
- For same-label overlaps, the earlier-starting selection keeps its overlap; later selections retain only uncovered portions.
- Different labels may overlap to represent concurrent activities.
- Coverage counts unique annotated time, not the sum of interval lengths.
- The target is at least 80% of the main interview clips overall, including silent pauses. Individual clips may be below 80%; the final coverage screen lets participants revisit them. Practice, setup tests, annotation periods, and the final reading comparison are excluded from this overall target. In this prototype, reading or playing the question after recording starts remains part of that question's clip; automatic exclusion of prompt-playback time is not implemented.
- Explicit uncertain/cannot-remember labels remain visible in the data and should be summarized separately from substantive labels.

Thirty minutes of eligible answer footage requires at least 144 ten-second selections to reach 80% coverage. Rehearsal should measure this burden and check that participants can use the editor comfortably.

## Cluely

Cluely is a separate application, used only by participants assigned to external assistance. Participants install it through its official route, sign into their own account, grant its required permissions, and use the free plan specified by the researchers. A short real free-plan test on the development Mac transcribed the native app's spoken check question and generated a relevant answer while the study app saved a 43-second camera/microphone recording. Screen context was disabled for that check; onboarding/sample content was not counted as live evidence. The Stop control and subsequent return to Listen were also observed. This test did not measure a full interview's quota or latency.

The prototype finds the installed Cluely (New) or Cluely application, or opens its official setup link, and asks the participant to verify setup and playback. These are participant confirmations, not automatic verification of Cluely's state. It does not import Cluely history or transcripts, replace Cluely, bypass its limits, automatically create accounts, or claim an embeddable live-answer SDK. Any future use of Cluely’s official CLI must verify free-account access, distribution rights, and the available session fields. A transcript timestamp is not proof of when an AI suggestion was displayed, read, or incorporated.

Internet is required for Cluely even when the study’s own question media and recordings remain local.

## Data and prototype limits

Recordings and annotations are stored locally under `~/Library/Application Support/InterviewPilot`. The `INTERVIEW_PILOT_DATA_DIR` environment variable can point development runs at an isolated folder. For example:

```sh
INTERVIEW_PILOT_DATA_DIR="$PWD/.study-data" ./dist/InterviewPilot.app/Contents/MacOS/InterviewPilot
```

Study exports take a private snapshot of regular nonhidden files, preserve media/events/annotations/assignment provenance, and add a SHA-256 manifest without changing original files. Export rejects symbolic links and checks ZIP integrity and exact member names. ZIP exports are saved in the data directory's `Exports/` folder and shown in Finder. Use a researcher-approved transfer method for any resulting export. Filenames can use study codes, but face and voice recordings remain identifiable. No cloud upload service is included.

This first application is a collection/annotation prototype. It does not establish a validated assistance detector, infer private thought, or run OpenFace and other heavy feature-extraction models during participant sessions. Optional offline researcher-side extraction is implemented under `analysis/`, including source-integrity and timestamp checks. Coarse gaze/head-pose and speech measurement quality still needs validation on the actual participant footage. Exact screen areas of gaze require calibration and validation that are not implemented here.

Study models and JSON protocol/session formats are separate from the SwiftUI/AVFoundation client. Local file locking and archive creation currently use macOS implementations. That boundary leaves room for a future Windows client, but the current executable and packaging are macOS-only. Windows recording, permission handling, UI, and Cluely setup would need their own implementation and testing.

Before participant use, verify the entire session on representative Macs: permission denial/recovery, recording and playback, sound routing with Cluely, assignment persistence, interval normalization and coverage, interrupted-session recovery, and export completeness. Preserve already saved material after interruptions and report missing data explicitly.

## Reproducible development checks

- `bash scripts/test-core.sh`: XCTest where available, otherwise an explicitly labeled compatibility runner for the local CLT limitation.
- `bash scripts/test-integration.sh`: actual production-model tests with generated AV fixtures and independent ZIP/checksum verification; no devices or Cluely opened.
- `bash Tests/Integration/run-capture-tests.sh`: controlled capture lifecycle and real synthetic H.264/PCM media tests. The restricted tool sandbox can block Apple’s encoder.
- `bash scripts/make-testing-app.sh [isolated-test-data-directory]`: a separately identified testing app; refuses stale binaries.

See `VERIFICATION.md` for the 231-assertion model suite and evidence. Both current application bundles contain the exact twelve prompts and three follow-ups, exclude researcher answers/source material, and pass signature checks. A bank-specific GUI check verified the readable opening before consent, both assigned-condition instruction branches and exact question-bank persistence without opening camera or microphone devices. A full twelve-question human rehearsal remains to be done.

Earlier native functional checks used the development bank: MacBook Pro Camera and an AirPods microphone produced eight MOV files that passed decoding checks, and the GUI ZIP contained ten verified manifest files and six responses with unchanged source contents. A separate short Cluely-concurrent clip used the built-in microphone and passed decoding checks. GUI checks also passed for fresh preflight approval, assisted-answer start, End Session/replay gating and consistent coverage rounding. Labels and confirmation toggles were automated test inputs, not participant cognition reports. Other Macs, Intel execution, a 30-minute stress run and independently measured audiovisual synchronization remain untested; packages use an ad-hoc development signature rather than Developer ID notarization.
