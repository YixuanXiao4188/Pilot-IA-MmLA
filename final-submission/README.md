# Final project submission

## Paper

Start with the **[final paper, PDF](FINAL-PAPER.pdf)**. The
**[editable Word version](FINAL-PAPER.docx)** contains the same manuscript.
It is **five pages including fourteen references**, in the ACM single-column
manuscript format, with two result tables. [Plain-text manuscript](FINAL-PAPER.md).

The paper examines an IA-informed multimodal pilot of mock interviews with
seven participants: three assigned assistance and four assigned no external
assistance. It reports extraction feasibility, exploratory behavioral
associations and participant-held-out model results, including weak recognition
and failed prediction outcomes. The target is **assigned condition**; actual
suggestion exposure and uptake were not authenticated. The work does not
establish a general detector of AI use or a direct measure of private thought.

## Code and example data

| Material | Entry point |
| --- | --- |
| Portable source and example bundle | [`CODE-AND-EXAMPLE.zip`](CODE-AND-EXAMPLE.zip), with an internal file/hash manifest and README |
| Real derived-data example | [`example-data/real-data-example.csv`](example-data/real-data-example.csv): seven aliased participant rows, eighteen original feature summaries and assigned-condition labels |
| Data definitions and scope | [`example-data/DATA-DICTIONARY.md`](example-data/DATA-DICTIONARY.md) |
| Source hashes and exact-copy provenance | [`example-data/PROVENANCE.json`](example-data/PROVENANCE.json) |
| Small runnable demonstration | [`example-data/demo.py`](example-data/demo.py), with [its saved output](example-data/demo-output.csv) |
| Extraction and modeling source | [`analysis/pilot_features/`](../analysis/pilot_features/), with [setup and CLI instructions](../analysis/README.md) |
| Two-stage model | [`two_stage.py`](../analysis/pilot_features/two_stage.py) |
| Direct and sparse model comparisons | [`direct_feature_assistance.py`](../analysis/pilot_features/direct_feature_assistance.py) and [`sparse_direct_assistance.py`](../analysis/pilot_features/sparse_direct_assistance.py) |
| Analysis tests | [`analysis/tests/`](../analysis/tests/) |
| Data-collection application source | [`Sources/InterviewPilot/`](../Sources/InterviewPilot/) |
| Frozen analysis snapshot | [`reproducibility/cohort-seven-person-2026-12-07/`](../reproducibility/cohort-seven-person-2026-12-07/): frozen code, numeric inputs/targets, fitted parameters and saved held-out predictions |

The example contains **real derived measurements**, not synthetic data or raw
recordings. All 126 feature values retain the source precision. Counts are
participant averages of qualified-window counts, fractions retain their stated
opportunity denominators, and gaze angles remain camera-relative estimates.
The dictionary explains these units and their limits.

From the repository root, run the demonstration with Python 3.9 or later:

```sh
python3 final-submission/example-data/demo.py
```

It uses only the Python standard library, checks missingness and participant
rows, and prints equal-participant group means. It performs no new model fit,
feature selection or significance test. These seven already-analyzed people
are not a new test set.

Raw video/audio, original participant/session exports, transcript context and
identity crosswalks are excluded. Full re-extraction requires authorized source
recordings and pretrained dependencies. The frozen snapshot supports inspection
of the retained numeric analyses; it cannot reproduce judgments that require
the omitted audio, text or interactional context.

## Optional supporting materials

- [Twenty-slide presentation, PowerPoint](../deliverables/pilot-presentation-2026-12-07/Pilot-Study-Presentation-20-Slides.pptx).
- [Exact presentation script](../deliverables/pilot-presentation-2026-12-07/SPEAKING-SCRIPT.md).
- [Detailed working report, Word](../deliverables/pilot-report-2026-12-07/AI-Assistance-Mock-Interview-Pilot-Report.docx), retained as a methods, feature-inventory and evidence supplement. It is longer than the primary final paper.
- [Research and results index](../RESEARCH-INDEX.md).

## Access

This repository is private. Viewing the submission requires an authorized
GitHub account; the folder URL alone does not grant access. The instructor's
provided GitHub username is `tiiltlab`.

A [Google Drive submission folder](https://drive.google.com/drive/folders/1pozJPXTWN7W2jxk1y911IKkOorA6qMJ4)
also contains the paper, code/example ZIP and presentation. **Folder permission
is pending**: the connector can share individual files but not folders, and
Chrome's saved security policy currently blocks Drive. All seven uploaded
files have verified reader permission for `marcelo.worsley@u.northwestern.edu`.
GitHub rejected a read-only invitation; no write permission was granted as a
substitute. See the [access receipt](../research/final-submission-2026-12-08/submission-access.json)
for the recorded state. The folder should not be submitted as accessible until
its sharing permission is confirmed.

Author names/order remain unavailable and the paper's byline is omitted.
