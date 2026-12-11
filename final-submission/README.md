# Final project submission

Start with **[the five-page illustrated paper](FINAL-PAPER.pdf)**. Its
**[editable Word version](FINAL-PAPER.docx)** is the source of the PDF, using the
supplied SIGCHI template: native two-column text, 10 pt body, three figures, two
editable tables and fourteen references. [Readable manuscript](FINAL-PAPER.md).

The paper explains the participant task, recorded data, replay reports, five-second
features and two modeling routes before presenting the exploratory findings.
Seven people were assigned one condition each (3 assisted, 4 unassisted).
Prediction concerns assigned condition, not authenticated AI uptake.

## See the study and the data

| Material | What it shows |
| --- | --- |
| [Figure 1: study and pipeline](../research/final-paper-illustrated-2026-12-10/figures/fig1-study-pipeline.png) | A schematic of the question, camera/microphone recording, replay annotation and two analysis routes |
| [Figure 2: actual aligned data](../research/final-paper-illustrated-2026-12-10/figures/fig2-real-recording-excerpt.png) | P01's first case response, 0–50 s: measurements, reports and held-out mode scores |
| [Ten real five-second rows](../research/final-paper-illustrated-2026-12-10/figure-data/fig2-real-window-data.csv) | The numeric values behind Figure 2, including qualification flags and report/score columns |
| [Figure 3: every participant](../research/final-paper-illustrated-2026-12-10/figures/fig3-participant-patterns.png) | Seven individual summaries and group means for wording, working-out and estimated gaze pitch |
| [Figure definitions and provenance](../research/final-paper-illustrated-2026-12-10/figure-data/CAPTIONS.md) | Exact units, selection rule, denominators and interpretation limits; hashes in the adjacent provenance JSON |
| [Exact feature inventories](../research/final-paper-illustrated-2026-12-10/feature-inventories.csv) | Distinct 18-input model and 20-field core lists, their 23-field union, units and qualification rules |

Figure 1 is explicitly schematic. Figures 2 and 3 contain actual de-identified derived
measurements. The displayed mode scores are uncalibrated and the reports are
retrospective references, not independent cognitive ground truth. No participant
image or transcript is reproduced.

## Code and runnable examples

- [Code and example ZIP](CODE-AND-EXAMPLE.zip): collection/extraction/modeling
  source, frozen numeric results, the illustrated-paper sources and data, and an
  internal SHA-256 manifest. Start with its README.
- [Seven-person feature example](example-data/real-data-example.csv),
  [dictionary](example-data/DATA-DICTIONARY.md),
  [provenance](example-data/PROVENANCE.json) and
  [small demonstration](example-data/demo.py).
- [Extraction and modeling source](../analysis/pilot_features/),
  [setup instructions](../analysis/README.md) and [tests](../analysis/tests/).
- [Frozen inputs, fitted parameters and held-out predictions](../reproducibility/cohort-seven-person-2026-12-07/).
- [Collection application](../Sources/InterviewPilot/) and
  [paper/figure build instructions](../research/final-paper-illustrated-2026-12-10/PAPER-BUILD.md).

From the repository root, run with Python 3.9+ (standard library only):

```sh
python3 final-submission/example-data/demo.py
```

This computes descriptive equal-person feature means. It does not train a new
model or create a new test set. Full video re-extraction requires the separately
held recordings and pretrained dependencies. Raw media, transcript context,
identity maps and pretrained weights are excluded.

## Optional supplements

- [20-slide PowerPoint](../deliverables/pilot-presentation-2026-12-07/Pilot-Study-Presentation-20-Slides.pptx)
  and [exact speaking script](../deliverables/pilot-presentation-2026-12-07/SPEAKING-SCRIPT.md).
- [Detailed working report](../deliverables/pilot-report-2026-12-07/AI-Assistance-Mock-Interview-Pilot-Report.docx),
  retained as a longer inventory/evidence supplement.
- [Research and results index](../RESEARCH-INDEX.md).

## Access and version

The GitHub repository was verified **public on 10 December 2026**, with instructor
account `tiiltlab` having read access. Historical access notes in earlier
provenance files describe the state when those artifacts were prepared.
The [Drive copy](https://drive.google.com/drive/folders/1pozJPXTWN7W2jxk1y911IKkOorA6qMJ4)
contains individually shared files; folder-level faculty permission remains
unconfirmed. Use this GitHub folder as the verified submission link.

Authors: Joey Shao, Joseph Zhao, Luke de Souza and Yixuan Xiao.
