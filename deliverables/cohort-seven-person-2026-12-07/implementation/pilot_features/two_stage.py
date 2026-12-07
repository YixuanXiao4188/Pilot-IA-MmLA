"""Run window-mode probability learning and guarded sequence assistance models."""
from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from .common import code_fingerprint, read_jsonl, sha256, versions, write_json, write_jsonl
from .temporal_labels import prepare_temporal_labels
from .temporal_modes import evaluate_modes, fit_modes, predict_modes
from .assistance_sequence import evaluate_assistance, fit_assistance, summarize_sequence
from .recording_assistance import fit_recording_assistance, evaluate_recording_assistance, policy_text as recording_policy_text

VERSION = "two-stage-mode-sequence-1.4"
DEFAULT_MODES = ("taking-in", "remembering", "working-out", "wording", "following", "mixed")
# Fixed before the additional participants were extracted. New-cohort coverage,
# constancy and labels must not reselect these predictors for held-out results.
FROZEN_STAGE1_FEATURES = (
    "research_speech.conditional_phrase_candidate_count",
    "research_speech.immediate_repetition_count",
    "research_speech.phrase_repetition_count",
    "research_speech.silent_pause_count",
    "research_speech.silent_pause_fraction",
    "research_speech.silent_pause_rate_per_valid_minute",
    "research_speech.tentative_phrase_candidate_count",
    "research_visual.head_pitch_mean_deg",
    "research_visual.head_relative_hold_fraction",
    "research_visual.head_speed_mean_deg_s",
    "research_visual.head_yaw_mean_deg",
    "research_visual.model_gaze_pitch_mean_deg",
    "research_visual.model_gaze_speed_mean_deg_s",
    "research_visual.model_gaze_yaw_mean_deg",
    "research_visual.relative_gaze_excursion_count",
    "research_visual.relative_gaze_excursion_during_nonvad_fraction",
    "research_visual.relative_gaze_excursion_occupancy",
    "research_visual.relative_gaze_return_count",
)


def stage1_feature_policy():
    names = list(FROZEN_STAGE1_FEATURES)
    return {"names": names, "sha256": hashlib.sha256(json.dumps(names, separators=(",", ":")).encode()).hexdigest(),
            "selection": "Fixed original 18-field development inventory; no new-cohort coverage, variance or target-based reselection",
            "development_participant_id": "P07",
            "limitation": "The development participant remains in the cohort; aggregate LOPO results are not a wholly independent feature-development test."}


def stage2_mode_policy(source_labels):
    """Fixed protocol channels, independent of custom-label support/availability."""
    labels = list(source_labels)
    modes = list(DEFAULT_MODES)
    features = [label+"."+suffix for label in modes
                for suffix in ("probability_mean", "probability_std", "consecutive_absolute_change_mean")]
    return {"modes":modes,"features":features,"feature_count":len(features),
            "configured_modes_present":[label for label in modes if label in labels],
            "configured_modes_absent":[label for label in modes if label not in labels],
            "excluded_custom_labels":[label for label in labels if label not in modes],
            "selection":"Fixed six configured protocol modes and three descriptors each; custom-label availability and assignment metadata never select Stage2 predictors",
            "missing_mode_policy":"Absent/unsupported probabilities remain null; no hard labels or zeros are substituted",
            "stage1_export_policy":"All source-schema labels remain in Stage1 models and the original recording probability sequences"}


def _stage2_recordings(recordings, policy):
    """Copy the probability channel view without mutating full-schema exports."""
    modes = policy["modes"]
    return [{**recording,"windows":[
        {**window,"probabilities":{label:window["probabilities"].get(label) for label in modes},
         "label_status":{label:window.get("label_status",{}).get(label,"unsupported") for label in modes},
         "input_status":{label:window.get("input_status",{}).get(label) for label in modes}}
        for window in recording["windows"]]} for recording in recordings]


def _csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _adapt(rows):
    return [{**row, "targets": row["target_fractions"], "assessable": row["target_masks"]} for row in rows]


def prediction_rows(model, rows, *, scope):
    predictions = predict_modes(model, rows)
    return [{**{key: row.get(key) for key in ("row_id", "participant_id", "response_id", "source_sha256", "role", "start", "end")},
             **prediction, "prediction_scope": scope,
             "targets": row.get("targets", {}), "report_coverage": row.get("report_coverage", {})}
            for row, prediction in zip(rows, predictions)]


def _recordings(sources, predictions, folds, labels, *, scope):
    """Whole recording probability sequences; metadata stays outside features."""
    mapping = {source["source_sha256"]: {**source, "target_source": "assigned_condition", "windows": []}
               for source in sources if source["eligible_interview_training"]}
    fold_map = {fold["fold"]: fold for fold in folds}
    for prediction in predictions:
        digest = prediction["source_sha256"]
        if digest not in mapping:
            continue
        fold = fold_map[prediction["fold"]]
        provenance = {"out_of_fold": True, "training_participants": fold["training_participants"],
                      "training_recordings": fold["training_recordings"],
                      "held_out_participants": fold["held_out_participants"],
                      "held_out_recordings": fold["held_out_recordings"],
                      "evaluation_scope": scope, "probability_representation": "independent_sigmoid",
                      "probability_calibrated": False, "fold": prediction["fold"]}
        mapping[digest]["windows"].append({"start": prediction["start"], "end": prediction["end"],
                     "probabilities": {label: prediction["probabilities"].get(label) for label in labels},
                     "label_status": prediction.get("label_status", {}),
                     "input_status": prediction.get("input_status", {}), "prediction_provenance": provenance})
    for recording in mapping.values():
        recording["windows"].sort(key=lambda row: row["start"])
    return list(mapping.values())


def _value_sha256(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def nested_stage1_recordings(rows, sources, feature_names, labels, *, model_output_dir=None):
    """Generate genuinely outer-person-excluded stage1 sequences for stage2.

    For each outer test person, every inner train sequence is cross-fitted by
    person within the outer training cohort. The test person's stage1 model uses
    only the outer training cohort. No outer test labels fit either model.
    Optional model_output_dir persists these ACTUAL fits, without refitting or
    changing the returned sequences. Its index binds exact model-input order to
    original input-row indices and source identities for independent replay.
    """
    rows,sources,feature_names,labels=list(rows),list(sources),list(feature_names),list(labels)
    people = sorted({row["participant_id"] for row in rows})
    model_root=Path(model_output_dir) if model_output_dir is not None else None
    manifest=None
    if model_root is not None:
        if model_root.exists() and (not model_root.is_dir() or any(model_root.iterdir())):
            raise FileExistsError("Existing nested generating models are preserved; choose a new or empty directory")
        model_root.mkdir(parents=True,exist_ok=True)
        mapping=[{**{key:row.get(key) for key in ("row_id","participant_id","response_id","source_sha256","start","end")},
                  "input_row":i,"features_sha256":_value_sha256(row["features"]),
                  "targets_sha256":_value_sha256(row.get("targets",{})),
                  "assessable_sha256":_value_sha256(row.get("assessable",True))} for i,row in enumerate(rows)]
        mapping_path=model_root/"row_mapping.jsonl.gz"
        write_jsonl(mapping_path,mapping)
        manifest={"schema_version":"nested-stage1-generators-v1","persistence_only":True,"additional_fits":0,
                  "feature_names":feature_names,"features_sha256":_value_sha256(feature_names),"labels":labels,
                  "input_rows_sha256":_value_sha256(rows),"input_rows_hash_scope":"Canonical adapted input row list, including targets/assessable aliases",
                  "row_mapping_file":mapping_path.name,"row_mapping_sha256":sha256(mapping_path),
                  "row_index_semantics":"input_row indexes the original temporal_training_windows list, never a compressed known-label subset; training_input_rows lists exact model.fit input order. Per-label model.training_rows index that ordered fit list.",
                  "outer_folds":{}}
    outer = {}
    for outer_index,held in enumerate(people):
        training_indices=[i for i,row in enumerate(rows) if row["participant_id"]!=held]
        testing_indices=[i for i,row in enumerate(rows) if row["participant_id"]==held]
        training=[rows[i] for i in training_indices]
        testing=[rows[i] for i in testing_indices]
        inner = evaluate_modes(training, feature_names, labels, group_key="participant_id")
        train_sources = [source for source in sources if source["participant_id"] != held]
        training_sequences = _recordings(train_sources, inner["oof_predictions"], inner["folds"], labels,
                                         scope="nested_inner_person_held_out")
        fitted = fit_modes(training, feature_names, labels)
        predictions = prediction_rows(fitted, testing, scope="nested_outer_person_held_out")
        for row in predictions:
            row["fold"] = 0
        fold = {"fold": 0, "training_participants": sorted({r["participant_id"] for r in training}),
                "training_recordings": sorted({r["source_sha256"] for r in training}),
                "held_out_participants": [held], "held_out_recordings": sorted({r["source_sha256"] for r in testing})}
        test_sources = [source for source in sources if source["participant_id"] == held]
        testing_sequences = _recordings(test_sources, predictions, [fold], labels, scope="nested_outer_person_held_out")
        outer[held] = training_sequences + testing_sequences
        if model_root is not None:
            entry={"outer_heldout_participant":held,"outer_heldout_recordings":fold["held_out_recordings"],
                   "generators":[],"prediction_generator_by_participant":{}}
            def persist(generator_id,kind,model,fit_indices,predict_indices):
                relative=Path(f"outer-{outer_index:03d}")/(generator_id+".model.json")
                path=model_root/relative
                write_json(path,model)
                train_people=sorted({rows[i]["participant_id"] for i in fit_indices})
                train_sources=sorted({rows[i]["source_sha256"] for i in fit_indices})
                predicted_people=sorted({rows[i]["participant_id"] for i in predict_indices})
                if held in train_people or set(train_sources)&set(fold["held_out_recordings"]):
                    raise AssertionError("Nested model persistence found outer-test training leakage")
                if set(train_people)&set(predicted_people):
                    raise AssertionError("Nested model persistence found self-person training leakage")
                entry["generators"].append({"generator_id":generator_id,"kind":kind,
                    "model_file":relative.as_posix(),"model_sha256":sha256(path),
                    "training_input_rows":fit_indices,"prediction_input_rows":predict_indices,
                    "training_participants":train_people,"training_recordings":train_sources,
                    "held_out_participants":predicted_people,
                    "held_out_recordings":sorted({rows[i]["source_sha256"] for i in predict_indices}),
                    "outer_person_and_sources_excluded":True})
                for person in predicted_people:entry["prediction_generator_by_participant"][person]=generator_id
            for inner_fold in inner["folds"]:
                persist(f"inner-{inner_fold['fold']:03d}","nested_inner_person_held_out",inner_fold["model"],
                        [training_indices[i] for i in inner_fold["training_rows"]],
                        [training_indices[i] for i in inner_fold["held_out_rows"]])
            persist("outer-fit","nested_outer_person_held_out",fitted,training_indices,testing_indices)
            manifest["outer_folds"][held]=entry
    if model_root is not None:write_json(model_root/"index.json",manifest)
    return outer


def _probability_csv(path, predictions, labels):
    metadata = ["row_id", "participant_id", "response_id", "source_sha256", "start", "end", "fold"]
    fields = metadata + ["p." + label for label in labels] + ["status." + label for label in labels]
    _csv(path, fields, [{**{key: row.get(key) for key in metadata},
                        **{"p." + label: row["probabilities"].get(label) for label in labels},
                        **{"status." + label: row["label_status"].get(label) for label in labels}}
                       for row in predictions])


def _timeline_example(recordings, rows, labels, output_dir):
    """Scientific figure from OOF estimates, separate from annotation references."""
    if not recordings:
        return None
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    example = max(recordings, key=lambda recording: len(recording["windows"]))
    digest = example["source_sha256"]
    windows = example["windows"]
    references = [row for row in rows if row["source_sha256"] == digest]
    fig, axes = plt.subplots(2, 1, figsize=(11, 5.5), sharex=True, constrained_layout=True)
    colors = plt.get_cmap("tab10")
    plotted = []
    for index, label in enumerate(labels):
        p = [row["probabilities"].get(label) for row in windows]
        if not any(value is not None for value in p):
            continue
        x = [(row["start"] + row["end"]) / 2 for row in windows]
        axes[0].plot(x, [float("nan") if value is None else value for value in p],
                     marker=".", linewidth=1.5, color=colors(index), label=label)
        y = [row["targets"].get(label) for row in references]
        axes[1].plot([(row["start"] + row["end"]) / 2 for row in references],
                     [float("nan") if value is None else value for value in y],
                     marker=".", linewidth=1.2, color=colors(index), label=label)
        plotted.append(label)
    for axis in axes:
        axis.set_ylim(-.03, 1.03)
        axis.grid(alpha=.2)
        axis.legend(loc="upper right", fontsize=8, ncol=max(1, len(plotted)))
    axes[0].set_ylabel("Estimated probability")
    scopes = {window.get("prediction_provenance", {}).get("evaluation_scope") for window in windows}
    held_out = "participant-held-out" if "primary_leave_participant_out" in scopes else "recording-held-out (exploratory)"
    axes[0].set_title(f"Stage 1: {held_out} mode estimates (uncalibrated)")
    axes[1].set_ylabel("Reported occupancy")
    axes[1].set_title("Participant-report reference; unannotated time remains unknown")
    axes[1].set_xlabel("Source recording time (seconds)")
    path = output_dir / "mode-sequence-example.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return {"path": str(path), "response_id": example["response_id"], "source_sha256": digest,
            "selection": "Longest recording; not selected on prediction accuracy", "plotted_labels": plotted}


def run_two_stage(research_root, output_dir):
    research_root, output_dir = Path(research_root).resolve(), Path(output_dir).resolve()
    if output_dir == research_root or research_root in output_dir.parents or output_dir in research_root.parents:
        raise ValueError("Model output must be separate from extraction inputs")
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise FileExistsError("Existing modeling results are preserved; choose a new or empty output")
    output_dir.mkdir(parents=True, exist_ok=True)
    # Predeclared secondary unit, eligibility and weights before ANY fitting.
    recording_policy_file=output_dir/"recording-unit-policy.md"
    recording_policy_file.write_text(recording_policy_text())
    fingerprint = code_fingerprint()
    prepared = prepare_temporal_labels(research_root, output_dir / "labels")
    schema = json.loads(Path(prepared["labels_file"]).read_text())
    labels = [label["id"] for label in schema["labels"]]
    train_rows = _adapt(list(read_jsonl(prepared["rows_file"])))
    inference_rows = _adapt(list(read_jsonl(prepared["inference_rows_file"])))
    feature_file = research_root / "ml/feature_selection.json"
    source_feature_hash = sha256(feature_file) if feature_file.is_file() else None
    feature_policy = stage1_feature_policy()
    features = feature_policy["names"]
    write_json(output_dir / "stage1_feature_policy.json", feature_policy)
    print(f"Stage 1: {len(train_rows)} interview windows, {len(labels)} label channels, {len(features)} features", flush=True)
    evaluation = evaluate_modes(train_rows, features, labels)
    model = fit_modes(train_rows, features, labels)
    stage1 = output_dir / "stage1"
    stage1.mkdir()
    write_json(stage1 / "model.json", model)
    write_json(stage1 / "evaluation.json", evaluation)
    write_jsonl(stage1 / "oof_probabilities.jsonl.gz", evaluation["oof_predictions"])
    _probability_csv(stage1 / "oof_probabilities.csv", evaluation["oof_predictions"], labels)
    fitted_predictions = prediction_rows(model, inference_rows, scope="final_model_descriptive_inference_not_held_out")
    write_jsonl(stage1 / "final_model_probabilities.jsonl.gz", fitted_predictions)
    _probability_csv(stage1 / "final_model_probabilities.csv", fitted_predictions, labels)
    source_entries=json.loads((research_root/"run.json").read_text())["recordings"]
    durations={entry["source_sha256"]:entry["duration_seconds"] for entry in source_entries}
    mode_sources=[{**source,"source_duration_seconds":durations[source["source_sha256"]]} for source in prepared["sources_recordings"]]
    recordings = _recordings(mode_sources, evaluation["oof_predictions"], evaluation["folds"], labels,
                              scope=evaluation["evaluation_scope"])
    for recording in recordings:
        # Full five-second windows only; residual tails are explicitly unknown.
        source_duration=recording["source_duration_seconds"]
        end = max((window["end"] for window in recording["windows"]), default=0.)
        recording["unmodeled_source_intervals"] = [[end, source_duration]] if source_duration > end + 1e-6 else []
        recording["window_seconds"] = 5.
    write_jsonl(output_dir / "recording_probability_sequences.jsonl.gz", recordings)
    stage2_policy = stage2_mode_policy(labels)
    stage2_modes = stage2_policy["modes"]
    stage2_recordings = _stage2_recordings(recordings, stage2_policy)
    write_json(output_dir / "stage2_mode_policy.json", stage2_policy)
    sequence_summaries = [summarize_sequence(recording, stage2_modes) for recording in stage2_recordings]
    write_jsonl(output_dir / "recording_sequence_features.jsonl.gz", sequence_summaries)
    sequence_names = sorted({name for row in sequence_summaries for name in row["features"]})
    _csv(output_dir / "recording_sequence_features.csv", ["participant_id", "response_id", "source_sha256"] + sequence_names,
         [{**{key: row[key] for key in ("participant_id", "response_id", "source_sha256")}, **row["features"]} for row in sequence_summaries])
    # Small fixed Stage2 baseline; richer descriptors remain exported separately.
    stage2_features = stage2_policy["features"]
    stage2 = fit_assistance(stage2_recordings, stage2_modes, features=stage2_features, target_kind="assigned_condition")
    nested = None
    nested_models = None
    stage2_outer_folds = None
    support = stage2["metadata"]["support"]
    if support["people"] >= 3 and support["classes"] == [0, 1]:
        print("Stage 2: generating nested person-held-out Stage1 inputs", flush=True)
        nested_model_dir=output_dir/"nested_stage1_models"
        outer_folds = nested_stage1_recordings(train_rows, mode_sources, features, labels,
                                               model_output_dir=nested_model_dir)
        nested_manifest=nested_model_dir/"index.json"
        nested_models={"schema_version":"nested-stage1-generators-v1","index_file":str(nested_manifest),
                       "index_sha256":sha256(nested_manifest),"persistence_only":True,"additional_fits":0,
                       "features_sha256":_value_sha256(features),"input_rows_sha256":_value_sha256(train_rows)}
        stage2_outer_folds = {held:_stage2_recordings(items,stage2_policy) for held,items in outer_folds.items()}
        nested = evaluate_assistance(stage2_recordings, stage2_modes, outer_folds=stage2_outer_folds,
                                     features=stage2_features, target_kind="assigned_condition")
        write_json(output_dir / "stage2_nested_stage1_inputs.json", stage2_outer_folds)
        write_json(output_dir / "stage2_evaluation.json", nested)
    write_json(output_dir / "stage2_result.json", stage2)
    # Additional, separately declared recording-unit model. Existing aggregate
    # models above are not selected, replaced, tuned or re-fitted using it.
    recording_fit=fit_recording_assistance(stage2_recordings)
    recording_evaluation=evaluate_recording_assistance(stage2_recordings,outer_folds=stage2_outer_folds)
    recording_dir=output_dir/"stage2_recording_unit"
    recording_dir.mkdir()
    write_json(recording_dir/"final_fit.json",recording_fit)
    write_json(recording_dir/"evaluation.json",recording_evaluation)
    prediction_fields=["participant_id","response_id","source_sha256","target","target_source","source_duration_seconds",
                       "eligible","eligibility_reason","probability","prediction","abstention_reason","fold","training_prior_probability",
                       "imputed_feature_count","probability_calibrated"]
    _csv(recording_dir/"recording_predictions.csv",prediction_fields,
         [{name:row.get(name) for name in prediction_fields} for row in recording_evaluation["recording_predictions"]])
    person_fields=["participant_id","target","eligible","recordings_total","eligible_recordings","predicted_eligible_recordings",
                   "probability","prediction","training_prior_probability","abstention_reason","probability_calibrated"]
    _csv(recording_dir/"person_aggregate_predictions.csv",person_fields,
         [{name:row.get(name) for name in person_fields} for row in recording_evaluation["person_aggregate_predictions"]])
    figure = _timeline_example(recordings, train_rows, labels, output_dir)
    if fingerprint != code_fingerprint():
        raise RuntimeError("Model implementation changed during run; rerun with stable code in a new destination")
    if (prepared["source_run_sha256"] != sha256(research_root / "run.json") or
            prepared["source_windows_sha256"] != sha256(research_root / "all_source_windows.jsonl.gz")):
        raise RuntimeError("Extraction inputs changed during modeling; rerun with stable inputs")
    if source_feature_hash != (sha256(feature_file) if feature_file.is_file() else None):
        raise RuntimeError("Source feature-selection inventory changed during modeling")
    supported = [label for label in labels if model["models"][label]["status"] == "supported"]
    result = {"version": VERSION, "status": "completed_with_declared_support_limits", "completed_utc": datetime.now(timezone.utc).isoformat(),
              "code_fingerprint": fingerprint, "software": versions(["numpy", "scipy", "matplotlib"]),
              "source_research_run_sha256": sha256(research_root / "run.json"),
              "source_feature_windows_sha256": sha256(research_root / "all_source_windows.jsonl.gz"),
              "feature_list_sha256": feature_policy["sha256"], "feature_policy": feature_policy,
              "source_feature_selection_sha256": source_feature_hash, "label_preparation": prepared,
              "stage1": {"supported_labels": supported, "unsupported_labels": [x for x in labels if x not in supported],
                         "evaluation_scope": evaluation["evaluation_scope"], "metrics": evaluation["metrics"],
                         "probability_calibrated": False, "model": str(stage1 / "model.json")},
              "stage2": {"status": stage2["status"], "support": stage2["metadata"]["support"],
                         "trained": stage2.get("model") is not None, "target": "recorded assigned assistance condition, not verified actual use",
                         "mode_policy":stage2_policy,
                         "nested_stage1_models":nested_models,
                         "nested_evaluation_status": nested["status"] if nested else None},
              "stage2_recording_unit":{"status":recording_evaluation["status"],"final_fit_status":recording_fit["status"],
                         "policy_file":str(recording_policy_file),"policy_sha256":sha256(recording_policy_file),
                         "final_fit_file":str(recording_dir/"final_fit.json"),"evaluation_file":str(recording_dir/"evaluation.json"),
                         "coverage":recording_evaluation["coverage"],"recording_metrics":recording_evaluation["recording_metrics"],
                         "person_aggregate_metrics":recording_evaluation["person_aggregate_metrics"],
                         "existing_person_aggregate_baseline_unchanged":True},
              "counts": {"interview_windows": len(train_rows), "all_source_inference_windows": len(inference_rows),
                         "interview_recordings": len(recordings), "label_channels": len(labels), "supported_label_models": len(supported),
                         "features": len(features), "sequence_descriptors": len(sequence_names),"stage2_features":len(stage2_features)},
              "figure": figure,
              "limitations": ["Current-data estimates use retrospective self-reports, not independently observed internal cognition.",
                  "Within-person leave-recording-out results are exploratory, not new-person validation.",
                  "Sigmoid outputs are estimated probabilities; calibration has not been independently established.",
                  "The original 18 feature names are fixed from an earlier availability audit on P07; no new-cohort reselection. That development person remains in the cohort, so aggregate LOPO is not wholly independent feature-development validation.",
                  "Unknown labels and unsupported models stay null; no missing label becomes a negative.",
                  "A final partial interval shorter than five seconds is explicitly unmodeled, not a fabricated prediction."]}
    write_json(output_dir / "run.json", result)
    print(json.dumps({"stage1_supported": supported, "stage2_status": stage2["status"], "counts": result["counts"]}, indent=2))
    return result


def predict_mode_file(model_path, windows_path, destination):
    """Apply serialized stage1 probabilities to extracted new-video windows."""
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError("Existing probability predictions are preserved")
    model = json.loads(Path(model_path).read_text())
    rows = list(read_jsonl(windows_path))
    normalized = [{**row, "features": row.get("features", row.get("expanded_features", {}))} for row in rows]
    predictions = prediction_rows(model, normalized, scope="new_input_not_independently_validated")
    write_jsonl(destination, predictions)
    return {"predictions": len(predictions), "destination": str(destination.resolve()), "probability_calibrated": False}
