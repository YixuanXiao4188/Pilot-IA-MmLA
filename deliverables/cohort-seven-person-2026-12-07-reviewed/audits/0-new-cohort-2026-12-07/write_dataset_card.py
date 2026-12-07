#!/usr/bin/env python3
"""Freeze an inspectable cohort card/methods note without reading model metrics."""
import ast
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent
WORKSPACE = BASE.parents[2]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def literal_assignment(path, name):
    for statement in ast.parse(path.read_text()).body:
        if isinstance(statement, ast.Assign) and any(isinstance(target, ast.Name) and target.id == name for target in statement.targets):
            return ast.literal_eval(statement.value)
    raise ValueError("Missing declared policy: " + name)


def main():
    stamp = datetime.now(timezone.utc).isoformat()
    inventory_path = BASE / "inventory.json"
    inventory = json.loads(inventory_path.read_text())
    by_id = {r["participant_id"]: r for r in inventory["exports_and_wrappers"] if "participant_id" in r}
    participants = sorted(by_id.values(), key=lambda r: (r["assigned_condition"], r["participant_id"]))
    assert len(participants) == 7
    code = WORKSPACE / "analysis/pilot_features"
    names = list(literal_assignment(code / "two_stage.py", "FROZEN_STAGE1_FEATURES"))
    modes = list(literal_assignment(code / "two_stage.py", "DEFAULT_MODES"))
    assert len(names) == 18 and len(modes) == 6
    total = sum(r["coverage_by_role"]["interview"]["recorded_seconds"] for r in participants)
    known = sum(r["coverage_by_role"]["interview"]["substantive_union_seconds"] for r in participants)
    reports = sum(sum(r["label_counts_by_role"]["interview"].values()) for r in participants)
    uncertain = sum(r["coverage_by_role"]["interview"]["uncertain_only_seconds"] for r in participants)
    unknown = sum(r["coverage_by_role"]["interview"]["unreported_seconds"] for r in participants)
    rows = []
    for r in participants:
        c = r["coverage_by_role"]["interview"]
        events = sum(r["label_counts_by_role"]["interview"].values())
        dev = "development participant" if r["participant_id"].startswith("P07") else "new participant"
        rows.append(f'| `{r["participant_id"][:8]}` | {r["assigned_condition"]} | {dev} | 12 | {c["recorded_seconds"]:.3f} | {events} | {c["substantive_union_seconds"]:.3f} ({100*c["substantive_union_seconds"]/c["recorded_seconds"]:.2f}%) | {c["uncertain_only_seconds"]:.3f} | {c["unreported_seconds"]:.3f} |')
    table = "\n".join(rows)
    fixed_names = "\n".join("- `" + name + "`" for name in names)
    label_rows = "\n".join(f'| {label} | {item["interview_report_events"]} | {len(item["positive_participants"])} | {item["participants_by_condition"].get("unassisted", 0)} | {item["participants_by_condition"].get("assisted", 0)} |' for label, item in inventory["interview_label_support"].items())
    card = f'''# Seven-participant cohort dataset card

Prepared UTC: `{stamp}`. This document uses export metadata and inspected implementation policies. No model metrics were read to prepare it. The local timestamp is an audit record, not an externally registered preregistration.

## Cohort and independent sample

Seven distinct export participant UUIDs have recorded researcher assignments: **4 unassisted (0), 3 assisted (1)**. The independent evaluation unit is the participant, **n = 7**. There are **105 camera media sources**: 84 interview answers, 7 practice responses, 7 reading tasks and 7 unreferenced device checks. Each participant completed the same 12 interview questions.

Interview response duration totals **{total:.5f} seconds = {total/60:.3f} minutes** (approximately 127.3 minutes). The 84 recordings and future five-second windows are repeated observations within people, not 84 independent participants. Unique UUIDs do not alone establish distinct biological people.

| UUID prefix | Recorded condition | Analysis role | Interview recordings | Interview seconds | Interview report events | Substantive-known union seconds (%) | Uncertain-only seconds | Unreported seconds |
|---|---|---|---:|---:|---:|---:|---:|---:|
{table}

There are {reports} interview report events, including the three explicitly uncertain events in `P06`. Event durations overlap: total substantive-known exposure is the interval union, **{known:.3f}s**; uncertain-only exposure is **{uncertain:.3f}s**; unreported exposure is **{unknown:.3f}s**. Overlapping labels remain simultaneous. Unknown and uncertain-only time is not a negative label.

## Report references and class support

The source annotation protocol is `quotes-10s-union80-v1`; manifests use `interview-pilot-export-v1`, session schema 1. All observed condition assignments are recorded as `researcherAssigned`. These are retrospective participant reports of activity, not independent measurements of private mental states or verified actual assistance use.

| Protocol report label | Interview report events | Participants reporting label | Unassisted participants | Assisted participants |
|---|---:|---:|---:|---:|
{label_rows}

`remembering` is reported by three unassisted participants and no assisted participant. This association is vulnerable to reporting, task and condition confounding; it is not evidence that assistance removes remembering. `following` occurs in both assignment groups.

Seven distinct custom labels account for 31 interview report events across two assisted participants. Each custom label occurs in only one person. They remain source references and optional Stage 1 diagnostic targets; they never determine condition, select predictors or enter Stage 2's six protocol probability channels. A custom target can appear in multiple recordings from its one owner and still fail person generalization; retain its unsupported owner-held-out fold explicitly.

## Capture and scope limits

The source exports contain camera recordings and session/events/manifest metadata. No calibrated eye tracker, text-to-screen gaze registration, verified material-activity reference or pupillometry is established by these files. Head pose, model gaze, speech timing and draft lexical cues are measured descriptors or engineering proxies. They do not establish actual reading, planning, hidden cognition, physical contact or tool use.

Whole-source five-second windows include prompts and other audible voices; speaker identity is not independently established. Practice, reading and device-check sources are retained for provenance/inference, excluded from interview model fitting. Residual clip tails shorter than five seconds remain explicitly outside the modeled grid.

`P07` was used for measurement fixes and initial feature availability selection. It is a development participant. The **six newly supplied participants are the primary held-out evaluation subset**; all-seven LOPO results are descriptive and must be accompanied by the new-six summary. No person-level accuracy has yet been established by this card.

## Data integrity and reproducibility

Inventory: [inventory.json](inventory.json), SHA256 `{sha(inventory_path)}`. Metadata reads found no repeated participant UUID, reused private participant code, cross-participant declared media SHA, missing main question or invalid annotation. Codes/names are not reproduced in this card.

Metadata inventory media hashes/durations are source declarations. The raw runner performs streaming file hashes and decoded-media checks separately; model execution and per-field qualification are audited by [verify_combined.py](verify_combined.py). Completed source/frame/seal/coverage counts belong to the final QA receipt, not this pre-metrics card. No extraction or model outcome is inferred from metadata completeness.
'''
    methods = f'''# Fixed methods for the seven-participant two-stage analysis

Prepared UTC: `{stamp}`. This note records current implementation choices before inspecting seven-person model metrics. It is not a claim of statistical power, clinical validity, preregistration or successful model execution. Dataset facts are in [cohort-dataset-card.md](cohort-dataset-card.md).

## Outcomes and source-time windows

Stage 1 estimates **conditional retrospective report occupancy**, separately for each report label, on nonoverlapping, source-origin-aligned **5-second full interview windows**. For label L, the target is union seconds reported as L divided by union seconds covered by any substantive report in that window. A window is assessable only when substantive-known exposure covers at least **80%** of its duration. Substantive-known coverage takes precedence where uncertainty and a substantive report overlap. Uncertain-only time and unreported gaps are excluded; insufficient exposure leaves targets null/masked.

Simultaneous labels are retained and targets may sum above one. A zero target means L was not reported within otherwise substantive-known time; it does not verify psychological absence. The six configured labels are {", ".join("`"+m+"`" for m in modes)}. Observed custom labels are preserved separately, with their support limits. Noninterview windows have null training targets. Full parent reports, not summaries clipped to automatically selected response regions, define the targets.

Stage 2 predicts the **recorded researcher-assigned assisted/unassisted condition** (1/0), bound to each participant through sealed source metadata. Actual assistance use and compliance are unverified. Assignment, report text, labels, identity, question IDs, roles, source hashes, time metadata and quality/support indicators are not predictors.

## Stage 1 model and fixed inputs

The predictor list is the following **18 fields**, selected on the original development participant before the six new people were evaluated. New-cohort availability, variance or target associations do not select replacement columns.

{fixed_names}

Each label uses an independent L2-regularized logistic sigmoid with fractional binomial targets, fixed **C = 1**, unpenalized intercept, and L-BFGS-B optimization. This is a multilabel model, not a mutually exclusive softmax. Each eligible recording has total training weight one for that label; a recording's windows share that weight. There is no inverse-class balancing or multiplication of total weight by window count.

Observed-feature means and variances are estimated **only from the relevant training rows**, giving each recording equal weight. Missing values are imputed with those training means, then standardized with training scales. All-missing/constant training columns are disabled. All informative test inputs missing causes abstention, not an invented prediction. Positive and negative recording-weighted target mass and at least two positive-support recordings are required for a label model; this mathematical gate is not evidence of adequate person support. Failed/unsupported folds remain null. Probabilities are uncalibrated.

The model and preprocessing settings are fixed; **no hyperparameter search** is performed. Train-only transformations are repeated independently inside every outer and inner fold.

## Stage 2 inputs and nested participant exclusion

Only the **six configured protocol modes** enter Stage 2, regardless of which custom targets can be fitted. For each mode, the fixed descriptors are exposure-weighted probability **mean**, exposure-weighted **standard deviation**, and mean **absolute change between adjacent valid probability windows**: 6 × 3 = **18 inputs**. These summarize estimates, not observed mode truth. Missing probabilities, source gaps and region changes break adjacency; no hard-label replacement or interpolated probability is used.

Recording descriptors are averaged equally over observed recordings for each person (one interview recording per question). Stage 2 receives **one row per participant**, with equal participant weight, using fixed C = 1 L2 logistic regression and an unpenalized intercept. Observed mean imputation/standardization is learned from Stage 2 training people only. All-missing/constant training fields are disabled, and all-informative-missing held-out inputs cause abstention.

The end-to-end evaluation is nested **leave-one-participant-out**. For an outer held-out person:

1. Exclude that person and all their recordings from every Stage 1 generating model and from all Stage 2 training.
2. Within the other six people, generate Stage 2 training sequences by inner participant cross-fitting: each training person's probability sequence is generated without that person or the outer test person.
3. Fit a Stage 1 model on the six outer training people to generate the outer test person's sequence.
4. Fit Stage 2 on inner-cross-fitted training-person descriptors and predict the outer held-out person.

An ordinary collection-wide Stage 1 OOF export is insufficient for nested Stage 2 evaluation because its generators may have seen an outer test person's labels. The nested implementation validates explicit person/source exclusion provenance for every non-null supplied probability. The final all-person fitted model is a separate descriptive/future-inference artifact, not its own test result.

## Missingness, original partial runs and measurement checks

All raw receipts, statuses, model tracks, draft text and unresolved ASR words are preserved. A narrow opt-in policy admits successful raw visual/audio inference whose derived language/research outputs were partial solely because ASR timing contains unresolved words. It records the original raw completion flag as false, parent receipt SHA, partial component list and reuse policy; it does not relabel raw completion or rerun neural models.

Unresolved word anchors are localized conservatively to every containing saved ASR segment; any overlap masks ASR-dependent window features. Unknown or invalid localization masks ASR globally. Word times are never fabricated. Physical acoustic/VAD and visual measurements retain independent source/channel gates. Typical window measurement eligibility requires at least 80% valid channel exposure; F0 also needs at least 0.5 seconds of speech voicing, and conditional event durations need an observed event. No-opportunity/missing evidence stays null; qualified event counts may be zero.

The independent artifact audit checks source/QA bindings, original receipt checksums, derived seals, every decoded video frame against visual frames processed, registered feature schema, numeric/qualification consistency and independent ASR uncertainty masks. These are execution/provenance checks, not detector accuracy estimates.

## Evaluation and reporting boundaries

There are **seven independent participants**, four negative and three positive assignments. Repeated windows and 84 interview recordings do not enlarge that independent n. Both outer training classes must remain present and each fold must satisfy model support gates. Failed, unsupported or abstained predictions are retained; headline metrics are suppressed if required held-out coverage is incomplete.

Stage 1 reports recording-balanced soft cross-entropy, expected Brier score and squared error to conditional occupancy, alongside fold coverage and a training-prior baseline. Threshold-0.5 classifications are secondary descriptions of report occupancy, not ground-truth cognitive detection. Stage 2 reports held-out participant predictions and participant-level metrics/coverage against recorded assignment. Report each person's result, the seven-person descriptive aggregate and a primary six-new-person summary excluding `P07`; do not present recordings/windows as independent test cases.

With only seven people, the analysis is exploratory and unstable even when fitting gates pass. `remembering` reports occur only in unassisted participants, custom labels have one-person support, and task/reporting/condition differences can explain associations. Recorded assignment is not verified use; retrospective reports are not independent hidden-state references. Successful extraction, good source coverage, optimizer convergence or a high score cannot remove these limits.

Implementation sources captured by the policy receipt: `two_stage.py`, `temporal_modes.py`, `temporal_labels.py`, `assistance_sequence.py`, `research_pipeline.py`, and `research_speech.py`. Exact hashes are in [pre-metrics-policy.json](pre-metrics-policy.json). Subsequent implementation fixes require their own provenance; these captured choices must not be described as an external preregistration.
'''
    outputs = {"cohort-dataset-card.md": card, "academic-methods.md": methods}
    for name, body in outputs.items():
        with (BASE / name).open("x") as stream:
            stream.write(body)
    code_files = ["two_stage.py", "temporal_modes.py", "temporal_labels.py", "assistance_sequence.py", "research_pipeline.py", "research_speech.py"]
    proof = {"created_utc": stamp, "purpose": "Fix inspectable cohort/method choices before reading seven-person model metrics",
             "model_metrics_read_for_this_document": False, "external_preregistration": False,
             "inventory_sha256": sha(inventory_path), "participant_count": 7, "assigned_condition_counts": inventory["counts"]["conditions_by_unique_participant"],
             "source_count": 105, "interview_recordings": 84, "interview_seconds": total,
             "stage1_features": names, "stage2_modes": modes, "stage2_descriptor_suffixes": ["probability_mean", "probability_std", "consecutive_absolute_change_mean"],
             "stage2_feature_count": 18, "unit_of_independence": "participant", "hyperparameter_search": False,
             "source_module_sha256": {name: sha(code / name) for name in code_files},
             "document_sha256": {name: sha(BASE / name) for name in outputs}, "generator_sha256": sha(__file__)}
    with (BASE / "pre-metrics-policy.json").open("x") as stream:
        stream.write(json.dumps(proof, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"created_utc": stamp, "documents": list(outputs), "independent_people": 7, "interview_minutes": total/60}, indent=2))


if __name__ == "__main__":
    main()
