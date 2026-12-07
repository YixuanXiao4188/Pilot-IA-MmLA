# Methods contribution: actual protocol, cohort and stimuli

This contribution describes the audited corpus of seven participant IDs and seven exported sessions. It distinguishes implemented instructions from recorded execution and unknown study-administration details. It does not infer demographic characteristics, actual AI consultation or private cognition. All seven archived question-bank snapshots exactly match the current `pilot-interview-1` resource. Source-member hashes and locators are preserved in `study-information-status.json` and the original protocol audit.

## Design and participants

The available corpus contains seven single-condition sessions: three assigned Cluely assistance and four assigned no external assistance. Every original assignment has `source=researcherAssigned`. The application can make and persist independent 50/50 assignments, but that option was not used in these seven records. Any external researcher randomization is undocumented. The report should therefore describe a researcher-assigned, between-participant pilot unless separate allocation records establish more. Recruitment, sampling frame, eligibility criteria, demographics and compensation are unavailable in the audited exports.

The collection interface is a native macOS application using AVFoundation for camera/microphone capture. It is self-guided; the physical collection site and presence of a researcher cannot be established from the interface alone. The opening identifies a mock interview for a class research project, states that it is not a real job interview and that answers will not be graded. Participant IDs are used as the independence units; no screen recording, gaze calibration or authenticated tool-event stream is supplied.

All participants completed the same twelve interview questions in a fixed order: three business cases, three Fermi estimation questions, three logic problems and three behavioral questions. The three behavioral questions each include one follow-up; all 21 behavioral response records mark that follow-up as shown. Difficulty values Easy/Medium/Hard are intended metadata, not validated item difficulty. Because question type, item and order are fixed together, their effects cannot be independently identified.

## Session procedure and condition instructions

After the opening and application consent confirmation, participants enter their code/condition and complete equipment checks and a practice response. The question remains hidden until recording begins; the prompt then remains visible and may be read aloud by the application. Participants may think aloud and write notes. Each answer and any behavioral follow-up is recorded into one MOV response, followed by a replay/annotation screen. After twelve interview responses, a supplied-text reading/paraphrase comparison is recorded with Cluely stopped, followed by overall coverage review and export. Each session includes one practice, twelve interview and one reading response; seven device-test MOVs bring the source inventory to 105 movies. Practice, device checks and reading are separate from main interview training.

Assisted instructions require Cluely’s free plan as the only external assistance for practice/interview answers, with other AI assistants, searches and prepared answers closed. Participants are instructed to start a fresh Cluely session before each assisted answer, stop it before replay and keep it stopped for the final reading comparison. Unassisted participants are instructed to reason independently and keep external assistance closed. Both conditions permit handwritten/self-written notes. The logs contain 39 participant “started for answer” confirmations across the three assisted sessions, corresponding to 13 practice/interview starts each; these confirmations are not automatic verification. No actual suggestion text, display timing, reading or incorporation event is captured.

The final reference passage concerns community-library desk booking. Participants consult the text and explain its rules in their own words. The task combines taking in supplied text and speaking/paraphrasing; it is not a pure reading-state label or a neutral physiological/gaze baseline. Its temporal proximity to the interview supports a within-person task contrast, not calibrated removal of person or camera differences.

## Replay annotation codebook and normalization

The interface offers six substantive labels: Taking in information (`taking-in`), Remembering information (`remembering`), Working out an answer (`working-out`), Choosing wording (`wording`), Following existing wording (`following`), and Mixed/concurrent activity (`mixed`). It additionally offers Cannot remember (`uncertain`, flagged uncertain) and custom wording. These are retrospective participant accounts; they are not independently observed thought states or an established behavioral coding gold standard. Structured interpretation checks and independent coder agreement are not supplied.

Each selected interval has a maximum duration of ten seconds. Different labels may overlap; for overlapping selections of the same label, the earlier-starting selection keeps the overlapping exposure and later selections retain only uncovered time. Adjacent same-label selections remain separate. Coverage is the union of labeled time, not the sum of interval durations. The completion target is at least 80% of main interview time overall, including pauses; individual clips may fall below 80%. Uncertainty-only exposure contributes to reviewed coverage but not substantive coverage. In the participant application, prompt-reading/playback after capture starts is part of the question clip denominator. Offline selected-response masks are a later analysis policy and must be separately identified.

## Recorded execution, timing and coverage

The 84 main response records contain 827 retained intervals. Their union covers 7,356.46 of 7,637.92 session-recorded seconds (96.31%); substantive union is 7,333.16s and uncertainty-only union 23.30s. These are session.json durations and do not replace separately audited media presentation timestamps. Coverage ranges 83.24–100% across participants. Of 827 intervals,678 (81.98%) last at least 9.9 s, close to the editor’s ten-second cap; reported dwell times and boundaries may partly reflect UI operation.

Immediate annotation was not uniform. P05 and P07 initially completed all twelve review screens with zero coverage and later added annotations. The other five participants have first annotation events within 3–59s after individual answer completion. First-event timing does not establish how much replay occurred. Current retained annotation creation times also differ from first-ever annotation-added events when intervals are removed or replaced. P05’s first-ever delays range from 24m 23s to 79h 13m 14s; its median is 70.53 h. P07’s eleven answers with an addition event have delays 13m 48s–17m 03s; one interview answer remains unannotated.

| Alias | Condition | Main footage, min | Retained main intervals | Labeled union coverage | First-ever annotation delay, median | Initial empty reviews | Custom intervals |
|---|---|---:|---:|---:|---:|---:|---:|
| P01 | unassisted | 21.60 | 137 | 100.00% | 6.0s | 0/12 | 0 |
| P02 | assisted | 20.04 | 128 | 99.97% | 12.0s | 0/12 | 23 |
| P03 | unassisted | 21.51 | 152 | 99.17% | 6.0s | 0/12 | 0 |
| P04 | assisted | 14.58 | 97 | 98.86% | 19.0s | 0/12 | 0 |
| P05 | assisted | 18.70 | 126 | 99.52% | 70.53 h | 12/12 | 8 |
| P06 | unassisted | 16.78 | 113 | 88.73% | 6.5s | 0/12 | 0 |
| P07 | unassisted | 14.08 | 74 | 83.24% | 16.27min | 12/12 | 0 |

P05’s case-02 ended at 2026-12-01T00:29:46Z, whereas its first annotation was added at 2026-12-03T22:57:22Z. By contrast its reading video was captured on 2026-12-01, starting 22s after the final interview ended: the multi-day gap concerns annotation, not reading capture. Across P01–P07, final-interview-end to reading-start gaps are 30,96,60,40,22,32 and 11s. The greatest first-interview-to-reading-end span is 45m 47s (P02, crossing midnight). These timestamps are device/app wall-clock values at second precision; no independent clock calibration is supplied. Elapsed gaps are not continuous active annotation durations, and temporal proximity does not establish unchanged camera geometry.

P02 supplied 23 custom main-answer intervals, including 21 describing variants of using Cluely’s structure while working out or wording an answer personally, plus “irrelevant” and “done”. P05 supplied 8 custom intervals: six “paraphrasing ai answer” and two “Prompting”. Thus 31 custom intervals occur in two participants,29 explicitly concerning assistance. The original spellings remain preserved in source data; these categories have not been silently merged into ground truth. P06 supplies all three uncertainty intervals. Category use is heterogeneous across participants and is a reporting characteristic, not evidence of psychological absence when a label is unused.

## Capture formats and available device records

All 84 interview response records include mediaMetadata. Six participants’ videos are 1920×1080; P04’s are 1280×720. Nominal frame rates are approximately 30 fps. Audio is mono 48 kHz for six participants and mono 24 kHz for P06. The source container extension isMOV. These saved metadata are separate from independent decode/timestamp quality assurance; actual presentation rates, offsets, corrupt timestamps and recovered source intervals should be reported from the extraction audit. Session metadata do not supply codec identifiers.

| Alias | Camera label in device-prepared log | Microphone category | Video dimensions | Audio |
|---|---|---|---|---|
| P01 | FaceTime HD Camera | MacBook Pro Microphone | 1920x 1080 | 48000Hz, mono |
| P02 | FaceTime HD Camera | MacBook Pro Microphone | 1920x 1080 | 48000Hz, mono |
| P03 | FaceTime HD Camera | MacBook Pro Microphone | 1920x 1080 | 48000Hz, mono |
| P04 | FaceTime HD Camera | MacBook Air Microphone | 1280x 720 | 48000Hz, mono |
| P05 | FaceTime HD Camera | MacBook Pro Microphone | 1920x 1080 | 48000Hz, mono |
| P06 | FaceTime HD Camera | AirPods Pro (personal device-name prefix redacted) | 1920x 1080 | 24000Hz, mono |
| P07 | FaceTime HD Camera | MacBook Pro Microphone | 1920x 1080 | 48000Hz, mono |

The personal prefix of P06’s AirPods device name is redacted. Device category strings do not establish identical hardware, screen dimensions, gain, room acoustics or camera placement. Exact main-question/follow-up texts were requested as synthesized speech 32 times: P01=1,P02=16,P03=0,P04=0,P05=15,P06=0,P07=0. Requests do not verify actual playback or its exact media span, but their concentration in two assisted sessions motivates prompt-aware acoustic/transcript sensitivity analyses.

## Study information unavailable in audited records

The following items must remain explicitly unreported or be filled from separate verified study-administration records before submission. Absence from these exports is not proof that the information does not exist elsewhere.

- **Authors and corresponding author:** Author names, order and corresponding author are not established by the supplied study exports.

- **Institution and course:** Affiliation, laboratory and course are not established. The participant opening calls it a class research project; that is not an institutional identification.

- **Recruitment and sampling:** Recruitment channels, number approached, exclusions before export, and sampling frame are not in these exports. Do not describe a convenience or representative sample without separate records.

- **Participant eligibility:** Age limits, student/employment status, English proficiency, interview experience, previous tool familiarity and inclusion/exclusion criteria are not recorded.

- **Demographics:** Age, gender/sex, educational background and language background are not recorded; these cannot be inferred from face/voice.

- **Compensation:** Payment, course credit or absence of compensation is unknown.

- **External randomization:** The app records researcherAssigned for all seven; externally randomized allocation, allocation concealment and balancing procedure are undocumented.

- **Physical setting and presence:** Collection location, researcher presence and the extent of unsupervised participation are not established merely by a self-guided interface.

- **Screen layout and geometry:** Physical display size/resolution, Cluely window location, material location, camera-to-screen geometry, viewing distance, lighting and gaze calibration are not supplied. Camera video dimensions do not establish display resolution.

- **Device os and audio setup:** Device category names and capture formats are logged, but actual OS versions, camera model/geometry, microphone distance, gain/automatic processing and room acoustics are not standardized by the export.

- **Independent observation reference:** No independently double-coded behavioral reference, adjudication or inter-rater reliability appears in these exports; participant retrospective reports are a separate evidence type.

- **Cluely suggestion and uptake log:** No Cluely suggestion text/history, authenticated start/stop status, screen capture, or objective reading/incorporation timestamps are captured. Logged confirmations remain self-reports.

- **Answer quality scoring:** No completed answer-quality rubric or validated scores are supplied. Researcher reference answers in the protocol are explicitly unverified and are not scoring ground truth.

- **Ethical review and consent record:** Ethical review body, approval/exemption number, approved information/consent documents, retention policy and transfer/privacy arrangements require separate records. App permission/consent gates do not establish ethical approval.

- **Label training and authorship:** The app offers a practice workflow and category names; structured annotator training, interpretation checks and identity of the person entering later annotations are not independently documented.

Application permission and consent gates do not establish institutional ethical approval or the content of approved consent. Do not invent an institution, approval identifier, reimbursement arrangement or demographic profile. These omissions limit interpretation but do not prevent reporting the reproducible corpus inventory, protocol-execution audit, measurement feasibility and explicitly exploratory analysis.

## Stimulus appendix: exact participant-facing prompts

Wording below is copied from the question-bank JSON shared by all seven archived sessions. The practice wording is copied from `InterviewPilotApp.swift:219`. Researcher reference answers are intentionally excluded because they were not participant stimuli and are not validated scoring ground truth.

### Practice

Practice: Describe how you would plan a free afternoon. Explain your choice. This recording is excluded from the main interview analysis.

### Twelve interview questions

**1. case-01 (Case)**

A local ice cream shop wants to increase its revenue during the winter months. What are three practical ways it could do so?

**2. case-02 (Case)**

A neighborhood coffee shop’s revenue dropped by 20% over the last two months, even though the same number of customers are walking through the door. How would you figure out why?

**3. case-03 (Case)**

A popular music streaming app is considering introducing a cheaper ad-supported tier alongside its paid subscription. How should they decide if this will help or hurt the business overall?

**4. fermi-01 (Fermi)**

How many minutes is Harry Potter on screen across all eight Harry Potter films?

**5. fermi-02 (Fermi)**

How much office space is there in Manhattan?

**6. fermi-03 (Fermi)**

The Milan Cortina 2026 Winter Olympics gave a medal to every athlete on the podium, one each for every member of a winning team. How much did all those medals weigh in total?

**7. logic-01 (Logic)**

A jacket costs $100. A store raises the price by 20%, and then puts it on sale for 20% off. What is the final price?

**8. logic-02 (Logic)**

You have a 3-gallon jug and a 5-gallon jug, plus an unlimited supply of water. How do you measure out exactly 4 gallons?

**9. logic-03 (Logic)**

You have 12 identical-looking coins, and one of them is slightly heavier or lighter than the rest. Using a balance scale only three times, how do you find the odd coin and determine whether it is heavier or lighter?

**10. behavioral-01 (Behavioral)**

Tell me about a project where your first approach didn’t work. What did you do next?

Follow-up: What was the first clue that you needed to change your approach?

**11. behavioral-02 (Behavioral)**

Tell me about a time you and a teammate disagreed about how to approach a task. How did you decide what to do?

Follow-up: What was the strongest argument for your teammate’s approach?

**12. behavioral-03 (Behavioral)**

Tell me about a time you had too much to finish before a deadline. How did you decide what to do first?

Follow-up: What would you have done differently if you’d had half as much time?

### Final supplied reading text

A community library is testing a new booking system. Visitors may reserve a desk for up to two hours. Unclaimed reservations are released after fifteen minutes. Quiet desks and group desks are listed separately, and visitors can change their booking once per day.

Reading/paraphrase prompt: Consult the text and explain the booking rules in your own words. Keep Cluely stopped and use only the supplied text for this task.

### Exact condition instructions

**Assisted**

You have been assigned to answer with external assistance. Use Cluely’s free plan as your only external assistance for the practice and interview questions. Keep other AI assistants, searches, and prepared answer material closed. Start a Cluely session using its own controls before recording each practice or interview answer, and confirm that it can hear the question and your voice. The study application records your camera and microphone directly; you do not need to join a video call. You may write things down. Stop Cluely before replaying or annotating each answer, then start a fresh session before the next answer. During review, describe how you actually used assistance, including suggestions you changed or did not use. Keep Cluely stopped during the final reading comparison and use only the supplied text for that task.

**Unassisted**

You have been assigned to answer without external assistance. Answer the interview questions using your own reasoning and experiences. Keep Cluely, other AI assistants, searches, and prepared answer material closed during the interview questions. You may write your own notes. The study application records your camera and microphone directly; you do not need to join a video call. After each answer, replay the recording and annotate what you remember doing. During the final reading comparison, consult only the supplied text and keep Cluely stopped.

### Exact opening

Welcome, and thank you for taking part. This is a self-guided mock interview for a class research project. It is not a real job interview, and your answers will not be graded. The study application records your camera and microphone during recording steps. Review the study information and confirm that you agree to recording before continuing.

You will answer 12 questions covering four types: case studies, estimation (Fermi) questions, logic puzzles, and behavioral questions about past experiences. You may think aloud and write things down. After each question and any follow-up, you will immediately replay your answer and annotate what you remember doing. Answering time and replay/annotation time are separate; take the time you need for both.

A short reading comparison follows the interview. Follow the instructions for the assistance condition assigned to you. If anything is unclear, contact the researcher before starting.

### Category instructions

**Case studies**

For these case questions, consider the business situation and walk through how you would think about it. There is no single right answer. Explain how you structure the problem.

**Estimation**

For these estimation questions, sometimes called Fermi problems, estimate a number you may not know offhand. You are not expected to know the real answer. Explain how you break the problem into smaller pieces, state your assumptions, and combine them into an estimate. You may round numbers and write things down. For example, to estimate the number of piano tuners in Chicago, you could estimate the city’s population, how many households own a piano, how often a piano gets tuned, and how many tunings one tuner can do in a year.

**Logic**

These logic questions have exact answers. Talk through your reasoning as you go. It is fine to try an approach, realize it does not work, and try another. If you get stuck, explain where you are stuck.

**Behavioral**

These questions concern your past experiences. Examples from school, work, clubs, or personal projects are welcome. Answer the main question, then respond to its follow-up.

## Source locators for report assembly

- $PROJECT_ROOT/Sources/InterviewPilot/Resources/questions.json — all bank fields; twelve ordered questions and three followUp values
- $PROJECT_ROOT/Sources/InterviewPilot/InterviewPilotApp.swift — 219 practice wording;245–280 prompt and reading display/control
- $PROJECT_ROOT/Sources/InterviewPilot/AnnotationEditor.swift — 9–17 six protocol labels/uncertain/custom;37–53 ten-second selection and80% target
- $PROJECT_ROOT/Sources/InterviewPilot/StudyModel.swift — 313–323 participant Cluely confirmations;386–467 response/replay transitions;477–480 completion gate
- $PROJECT_ROOT/Sources/StudyCore/Assignment.swift — 106–140 optional randomization vs researcherAssigned functionality
- $PROJECT_ROOT/protocol/participant-bank-notes.md — 3–15 fixed order/provisional difficulty/researcher-answer separation
- $PROJECT_ROOT/research/pilot-report-readiness-2026-12-07/ia-design/protocol-evidence.json — summary,participants,annotation_timelines
- $PROJECT_ROOT/research/pilot-report-readiness-2026-12-07/ia-design/reading-capture-timing.json — participants capture clocks