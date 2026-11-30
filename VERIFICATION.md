# Verification — November 30, 2026

## Camera compatibility update — 0.1.1 (build 2)

A participant using an unspecified Apple M1 Mac reported “The recording devices could not be prepared: The camera cannot be added,” despite camera and microphone permissions being enabled. Source review found that preparation selected 1080p against an empty capture session before adding the camera. A 720p-only camera could then be rejected without reaching the intended fallback. This is a confirmed configuration defect and a strong explanation of the report; the participant's exact model and device state remain unconfirmed.

Every preparation now resets to a camera-supported high-quality baseline, adds the actual camera, microphone and movie output, then selects 1080p → 720p → high only when both the selected camera and the complete session support it. The shared production policy has eight new regressions for a 720p-only camera, stale-1080p retry, supported 1080p, complete-graph veto, high fallback and configuration failures. All 31 capture cases passed outside the restricted media-codec sandbox; no hardware was opened by that suite. Fixture directory: `.build/capture-integration/fixtures/20261130-014003-69009`. The 231 production-model assertions and independent synthetic export checks also passed: `.local-data/fulltest/integration/run.aV6YBt/integration-receipt.json`.

The rebuilt universal release's isolated testing copy prepared the physical MacBook Pro camera and microphone, saved a 16.43519-second clip, and successfully repeated device preparation. Independent full-file FFmpeg decoding passed for 493 frames of 1920×1080 H.264 video and 48 kHz mono AAC audio. The test app was closed afterward. This checks the supported-1080p path on the development Mac; the 720p path is regression-tested with a controlled graph and still needs confirmation on the reporting participant's Mac. No new human speech-clarity or synchronization claim is made. Receipts: `.local-data/fulltest/receipts/camera-compatibility-report.json`, `camera-fix-native-decode.log`, `camera-fix-model-tests.log`, and `camera-fix-build.log`.

## Participant distribution kit

`dist/InterviewPilot-Mac-Participant-Kit.zip` and its versioned copy `dist/InterviewPilot-Mac-Participant-Kit-0.1.1.zip` contain the 0.1.1 production app, a short participant guide, and an integrity manifest. The ZIP is 966,936 bytes. Its SHA-256 is `14074262f58fcc77b6bad6e7fe351967d6fbe026527e252576ee1198fb572b2d`.

Independent verification of 0.1.1 passed the exact seven-file whitelist, CRC, every payload hash/size/permission, expected version/build, normal bundle identity, twelve exact questions in the confirmed section order, three behavioral follow-ups, no reference answers or study data, signature integrity, both architectures' macOS 13 deployment target, and system-only dynamic dependencies. Receipt: `.local-data/fulltest/receipts/participant-package-0.1.1.json`. Six intentionally malformed temporary archives were correctly rejected during the original 0.1.0 packaging checks; that historical receipt is `.local-data/fulltest/receipts/participant-package.json`.

A freshly extracted copy of the original 0.1.0 package was launched from a new `/private/tmp` folder. The displayed opening included the twelve-question bank; a process-path check confirmed the extracted executable was running, with the resource bundle available outside the development checkout. No camera or microphone was opened. Historical receipt: `.local-data/fulltest/receipts/participant-relocated-launch.json`.

The 0.1.1 package preserves the newly built and locally checked application bytes and its ad-hoc development signature; it does not provide Developer ID signing or Apple notarization. An actual internet-download/quarantine first launch was not tested locally. A participant launched 0.1.0 but reported the camera failure described above; the updated package has not been retested there. The included guide covers replacing an older app while retaining saved progress and normal trusted-app approval using Apple's documented Privacy & Security path. Cluely remains a separate official installation.

The latest macOS development package contains arm64 and x86_64 slices and the `pilot-interview-1` question bank. Release build, plist and ad-hoc signature checks pass; the separate testing app was repackaged from that build. Receipts: `.local-data/fulltest/receipts/pilot-bank-build.log`, `pilot-bank-testing-package.log` and `pilot-bank-packages.json`. Intel execution and Developer ID/notarized distribution remain unvalidated.

## Fixes made during full testing

- Replaced the SwiftUI video-player wrapper after the packaged annotation screen crashed in `_AVKit_SwiftUI` metadata initialization. The native `AVPlayerView` replacement opened and played the audiovisual fixture in the complete packaged screen. The exact underlying framework/compiler cause was not established.
- Hardened capture start/stop, stale callbacks, timeouts, cancellation, preparation/shutdown races, unexpected stops and partial-file preservation. Media validation decodes samples and rejects corrupt files, missing tracks and nonoverlapping actual audio/video content. Successful results preserve actual format/timing metadata.
- Rejected restored/undo annotations outside their recording bounds and duplicate quote IDs. Global coverage sums independent recording timelines. Audit events preserve submitted quotes and undo snapshots.
- Added concurrency-safe assignment persistence and rejection of Unicode aliases of participant codes.
- Changed ZIP export to a private snapshot with unique names, symlink rejection, checksums, integrity/member verification and unchanged original files.
- Added explicit participant-confirmed Cluely start/end markers, End Session instructions, installed-app discovery and permission-recovery buttons. These are not automatic Cluely state verification.
- Reset and persist device-playback confirmation before refreshing devices or recording a new test; clear the earlier Cluely-heard-prompt confirmation on refresh. Guards prevent duplicate asynchronous setup/recording operations. The UI also disables stale/incomplete setup continuation and uses consistent percentage rounding. Both the model regressions and the rebuilt release package's GUI regressions passed.

## Passed automated checks

| Suite | Result | Scope |
|---|---|---|
| StudyCore | 22 methods, 674 assertions, zero failures | Actual test bodies through the documented compatibility runner; includes 80 seeded overlap cases and concurrent assignment. Native XCTest is unavailable in the installed CLT. |
| Production study model | 231 assertions, passed | Actual assignment, restore, annotation/edit/undo, coverage, progression, export, preflight guards, legacy-bank compatibility, category introductions and saved-bank snapshots with synthetic media; no devices opened. |
| Capture integration | 31 cases, passed | Production preset negotiation regressions, controlled transport callbacks and real synthetic H.264/PCM encoding/decoding; no physical camera/mic. The encoder required approved execution outside the restricted tool sandbox. |
| Export verification | Passed | Independent Python ZIP CRC/member/size/SHA-256 checks against manifest, session and event records. |

Commands are in README.md. Latest model receipt: `.local-data/fulltest/integration/run.aV6YBt/integration-receipt.json`. Synthetic UI export receipt: `.local-data/fulltest/receipts/ui-export.json`. Latest completed native-session GUI export receipt: `.local-data/fulltest/native-export-validation.A9crZQ/receipt.json`. Earlier fixed-release GUI regression receipt: `.local-data/fulltest/receipts/fixed-build-regression.json`.

## Researcher-supplied question bank

The participant source configuration is now `pilot-interview-1`, with `isPlaceholder: false`. Independent exact-string comparison against `protocol/researcher-supplied-interview.md` passed for all twelve prompts and all three behavioral follow-ups. No other question has a follow-up. The numerical reference answers remain outside application resources.

The self-guided opening appears before consent, assigned-condition instructions appear after assignment, and category introductions appear on each category's first occurrence before capture; the question itself stays hidden until recording starts. New instruction/section fields are optional so older banks can remain readable. Existing participants retain their saved bank snapshot; new codes receive the current configured bank.

The researcher confirmed the supplied case, estimation, logic and behavioral section order, with three questions in each section. Both the source and packaged application were checked against that order. Difficulty tags are provisional metadata and hidden from participants. The source is text only: native **Read prompt aloud** is available, but no researcher-recorded question videos were supplied. The standalone library reading comparison is retained from the reference workflow.

The universal release and separate testing bundles both passed an independent resource check: twelve exact prompts, three exact follow-ups, no answer key or researcher source in participant resources, and valid signatures. The new bank's GUI check showed the complete opening before consent and the correct instructions for both assigned conditions. New isolated sessions saved the exact twelve-question bank and optional metadata. No camera or microphone was opened during this bank-specific UI check. Receipts: `.local-data/fulltest/receipts/pilot-bank-packages.json` and `pilot-bank-ui.json`.

A full twelve-question human rehearsal has not been performed. Measure answering plus immediate annotation time before collection; no thirty-minute total duration is established.

## Earlier passed native workflow checks

The native runs below exercised the earlier development question bank and recording/replay components. Their recordings and saved bank snapshots were preserved during the twelve-question update.

- Saved assignment before setup; researcher/random paths; conflicting selection restores the original condition; unaided setup omits Cluely requirements.
- Packaged replay screen opens, displays moving synthetic video and advances playback time.
- Twelve-second quote rejected; ten-second quote saved; same-label overlap trimmed; adjacent and concurrent labels retained; coverage counts unique time.
- Undo/redo restores annotations and coverage. A participant-created label can be edited and saved.
- The actual Export study ZIP button produced an archive from synthetic fixtures. Independent validation checked every member, size and SHA-256; all four synthetic response recordings were included.
- After the user enabled camera and microphone access, the separate testing app completed `LIVE-NATIVE-01`: native practice, four interview questions with follow-ups, final reading comparison, replay annotation, coverage review and GUI export. Each interview answer retained two quotes within the ten-second limit.
- Normal quit and reopen preserved the condition, question 2 position and two first-answer quotes, then required fresh device checks. Quit during active practice was blocked by the finish-operation alert; the recording was subsequently finished normally. Finishing an interview answer before its required follow-up was also blocked.
- The native session reached **96.2747%** unique main-interview coverage (75.07058 of 77.97538 seconds), while the reading comparison had no annotations. Practice and reading were excluded from the main denominator. Substantive-label coverage was 70.6256%; the remainder of covered time was uncertain-only.
- Its GUI-produced ZIP passed independent CRC, exact source/manifest/member matching, size and SHA-256 checks: **10 manifest files and six response recordings**. The fixed release package repeated that GUI export and passed the same independent checks, with unchanged source contents. Latest archive: `.local-data/fulltest/ui/Exports/InterviewPilot-9DAF4735-309E-4699-8111-DDFE37CCCFA1-4249CD94-CCD2-4ECA-8D92-4EB13630918B.zip`.
- In the separate `LIVE-VIDEO-01` check, a configured native question video automatically played, showed its picture and advanced its player clock while the app recorded camera/microphone input. The resulting 17.66865-second clip passed independent audio/video decoding. Receipt: `.local-data/fulltest/receipts/native-video-ui.json`.
- In the fixed release package, Refresh changed approved playback and Cluely-heard-prompt confirmations to false and disabled continuation. Starting a replacement device test also cleared the old approval before capture and persisted that reset. The newly saved clip remained unconfirmed until a new confirmation; Continue stayed disabled while setup requirements were incomplete.
- Assisted practice could not start until the per-answer Cluely-start confirmation was selected. With a fresh real Cluely session active, the fixed package saved a 27.83653-second practice recording. Replay, selections, quote creation and continuation were disabled until the End Session confirmation. After actual Cluely Stop returned to Listen, confirmation enabled replay; the clock advanced from 0.20 to 26.94 seconds and a ten-second quote was saved.
- Substantive-label coverage displays 71% consistently on coverage review and completion, matching rounding of the saved 70.6256% value.

Native UI evidence is recorded in `.local-data/fulltest/receipts/native-ui.json` and `.local-data/fulltest/receipts/fixed-build-regression.json`. Labels and confirmation toggles in these sessions were automated test inputs, not participant cognition reports or human confirmations of speech clarity.

## Passed physical recording and file checks

The native session used **MacBook Pro Camera** and **AirPods - Find My** as its microphone. Independent file analysis decoded all eight saved MOV files: two device tests, practice, four interview answers and reading. All contained 1920×1080 H.264 video and 24 kHz mono AAC audio. Saved video replay was visible and its playback clock advanced after reopening the app.

The four main interview clips had approximately 30 observed frames per second and maximum decoded timestamp gaps of 1/30 second. Practice and reading had maximum gaps of 0.1 seconds; their cause was not established. Audio was not digital silence; overall RMS levels across recordings ranged from approximately −71.5 to −36.6 dBFS. These signal checks do not independently establish speech intelligibility or audiovisual synchronization. Evidence: `.local-data/fulltest/receipts/native-media.json`.

The user separately reported that picture and speech were clear in response to the playback check. That human report was not tied to an exact identified clip, and is distinct from the file-level measurements.

## Passed short live Cluely check alongside recording

Using Cluely 2.1.30, the **Start with free** path and real `#/chat` route were exercised. Screen context was disabled for this audio check. The native app's known spoken question about organizing a busy day appeared in the live transcript at 0:27 and 1:18. Sending **Answer the latest question you heard** produced relevant suggestions about prioritizing tasks and calendar time blocking. Onboarding/sample notes were excluded from this evidence.

The study app simultaneously saved a 43.30483-second native device-test clip. After the AirPods became unavailable, setup successfully prepared MacBook Pro Camera and MacBook Pro Microphone; the AirPods disconnect cause was not established. Independent full-file analysis passed 1920×1080 H.264 video at approximately 30 observed fps and 48 kHz mono AAC audio, with unchanged source hashes. The maximum decoded video timestamp gap was 0.03334 seconds. These are media-integrity measurements, not a measured speech/video synchronization result.

Cluely's Stop control was clicked. A later verification after unlocking showed the real home/chat route with **Listen**, no active timer, and no Stop recording or Pause Audio Session controls. UI evidence: `.local-data/fulltest/receipts/cluely-live-ui.json`; independent clip analysis: `.local-data/fulltest/receipts/cluely-native-media.json`.

This establishes a short local audio/transcription/suggestion and simultaneous-recording path, plus the fixed release package's assisted start/stop/replay gates. Full interview duration, response latency and the free plan's available quota were not measured.

## Remaining boundaries

- No calibrated screen-gaze tracking or offline multimodal feature pipeline is implemented.
- A 30-minute stress run and independently measured audiovisual synchronization have not been performed.
- Successful physical-device and live Cluely checks were performed on one development Mac. The reported M1 camera failure still needs a retry using 0.1.1; successful recording on that participant's Mac is not yet established.
- Interrupted files are retained; abrupt power-loss movie recovery is not guaranteed.
- The 80% target covers unique main interview clip time, including pauses and recorded prompt reading/playback. Practice, device tests, reviews and reading comparison are excluded.
- Assignment is local to one code on one Mac. Independent 50/50 draws do not guarantee exact balance or cross-computer identity continuity.
