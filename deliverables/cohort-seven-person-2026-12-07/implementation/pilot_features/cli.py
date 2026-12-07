from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .common import versions, write_json

DEFAULT_MODELS = Path(".local-data/models")


def _regions(path):
    if path is None:
        return None, False
    record = json.loads(Path(path).read_text())
    if not isinstance(record, dict) or not isinstance(record.get("regions"), list):
        raise ValueError("Regions JSON must contain regions: [[start,end], ...], reviewed: true/false")
    return record["regions"], record.get("reviewed") is True


def parser():
    root = argparse.ArgumentParser(description="Offline extraction and data quality audit for InterviewPilot")
    commands = root.add_subparsers(dest="command", required=True)
    doctor = commands.add_parser("doctor", help="Show installed engines; does not download models")
    doctor.add_argument("--out", type=Path)
    inventory = commands.add_parser("catalog", help="Show every implemented family, rule distinction and EZ-MMLA mapping")
    inventory.add_argument("--out", type=Path)
    models = commands.add_parser("setup-models", help="Download official local inference weights; sends no recordings")
    models.add_argument("--models", type=Path, default=DEFAULT_MODELS)
    models.add_argument("--whisper-model", default="small.en", choices=("tiny.en", "base.en", "small.en", "medium.en"))
    audit = commands.add_parser("audit", help="Verify all ZIP/directory members, hashes, session labels and media decoding")
    audit.add_argument("source", type=Path)
    audit.add_argument("--out", type=Path, required=True)
    audit.add_argument("--metadata-only", action="store_true", help="Explicitly omit media decode checks")
    clip = commands.add_parser("extract", help="Run the complete local extraction suite on one recording")
    clip.add_argument("source", type=Path)
    clip.add_argument("--out", type=Path, required=True)
    clip.add_argument("--models", type=Path, default=DEFAULT_MODELS)
    clip.add_argument("--regions", type=Path, help="Reviewed source-time response-region JSON")
    clip.add_argument("--whisper-model", default="small.en", choices=("tiny.en", "base.en", "small.en", "medium.en"))
    clip.add_argument("--no-asr", action="store_true")
    clip.add_argument("--max-seconds", type=float, help="Explicit preview; not a complete-recording audit")
    clip.add_argument("--visual-stride", type=int, default=1, help="Default 1 processes every frame; larger values mark a preview")
    clip.add_argument("--profile", choices=("full", "research", "core"), default="full",
                      help="research runs complete literature-feature prerequisites and skips unrelated gesture/EZ models; requires full source, every frame and ASR")
    clip.add_argument("--context", type=Path, help="Optional known question/prompt context; automatic admission preserves all raw evidence")
    clip.add_argument("--no-contact-sheet", action="store_true")
    batch = commands.add_parser("extract-export", help="Audit one export and process recordings with their study roles retained")
    batch.add_argument("source", type=Path)
    batch.add_argument("--out", type=Path, required=True)
    batch.add_argument("--models", type=Path, default=DEFAULT_MODELS)
    batch.add_argument("--regions", type=Path, help="JSON mapping response IDs to reviewed region records")
    batch.add_argument("--whisper-model", default="small.en", choices=("tiny.en", "base.en", "small.en", "medium.en"))
    batch.add_argument("--profile", choices=("full", "research", "core"), default="full")
    batch.add_argument("--roles", choices=("all", "interview"), default="all")
    batch.add_argument("--resume", action="store_true")
    batch.add_argument("--workers", type=int, choices=range(1, 5), default=1, help="Isolated recording processes (1-4)")
    run = commands.add_parser("run", help="Process an input collection and build one source-aligned dataset")
    run.add_argument("source", type=Path)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--models", type=Path, default=DEFAULT_MODELS)
    run.add_argument("--profile", choices=("full", "research", "core"), default="full")
    run.add_argument("--roles", choices=("all", "interview"), default="all")
    run.add_argument("--resume", action="store_true")
    run.add_argument("--workers", type=int, choices=range(1, 5), default=1, help="Isolated recording processes (1-4)")
    run.add_argument("--whisper-model", default="small.en", choices=("tiny.en", "base.en", "small.en", "medium.en"))
    refresh = commands.add_parser("refresh-visual", help="Refresh visual rules from sealed raw tracks with verified unchanged model code")
    refresh.add_argument("receipt", type=Path)
    refresh.add_argument("--out", type=Path, required=True)
    refresh.add_argument("--frozen-code", type=Path, required=True, help="Original frozen package directory containing its Python files")
    dataset = commands.add_parser("dataset", help="Collect existing v2 receipts into CSV and JSONL without rerunning models")
    dataset.add_argument("roots", nargs="+", type=Path)
    dataset.add_argument("--out", type=Path, required=True)
    research = commands.add_parser("research-features", help="Derive the 18-family literature feature framework from verified saved tracks and export ML matrices")
    research.add_argument("roots", nargs="+", type=Path)
    research.add_argument("--out", type=Path, required=True)
    research.add_argument("--allow-partial-derivations", action="store_true",
                          help="Reuse sealed successful raw inference with untimed ASR; preserve original partial flags and re-derive explicit interval masks")
    review = commands.add_parser("review-transcript", help="Prepare immutable draft/reference artifacts")
    review.add_argument("audio_result", type=Path)
    review.add_argument("--out", type=Path, required=True)
    reference = commands.add_parser("import-reference", help="Import a transcript reference and calculate eligible WER/CER")
    reference.add_argument("reference", type=Path)
    reference.add_argument("--audio-result", type=Path, required=True)
    reference.add_argument("--out", type=Path, required=True)
    reference.add_argument("--reviewer", default="agent")
    reference.add_argument("--independent", action="store_true", help="Declare a genuinely independent source; edited ASR is not independent")
    reference.add_argument("--previous-review", type=Path)
    train = commands.add_parser("train", help="Fit the fixed grouped benchmark only on explicitly assessable labeled rows")
    train.add_argument("source", type=Path)
    train.add_argument("--out", type=Path, required=True)
    train.add_argument("--mode", choices=("display", "assignment"), default="display")
    train.add_argument("--features", help="Explicit comma-separated subset of the primary whitelist")
    train.add_argument("--features-file", type=Path, help="JSON feature list or research feature_selection.json (uses core); explicit registered measurements only")
    train.add_argument("--exploratory-small-sample", action="store_true", help="Explicitly relax person/episode support gate; no validity claim")
    infer = commands.add_parser("predict", help="Apply a saved research model to the identical feature dictionary")
    infer.add_argument("model", type=Path)
    infer.add_argument("source", type=Path)
    infer.add_argument("--out", type=Path, required=True)
    temporal = commands.add_parser("train-two-stage", help="Train window mode probabilities, build recording sequences and attempt guarded assistance modeling")
    temporal.add_argument("research_root", type=Path)
    temporal.add_argument("--out", type=Path, required=True)
    mode_infer = commands.add_parser("predict-modes", help="Apply a saved temporal mode model to extracted video windows")
    mode_infer.add_argument("model", type=Path)
    mode_infer.add_argument("windows", type=Path)
    mode_infer.add_argument("--out", type=Path, required=True)
    return root


def main(argv=None):
    args = parser().parse_args(argv)
    # Keep writable library caches next to local analysis outputs.
    os.environ.setdefault("MPLCONFIGDIR", str(Path(".local-data/matplotlib-cache").resolve()))
    os.environ.setdefault("HF_HOME", str((getattr(args, "models", DEFAULT_MODELS) / "huggingface-cache").resolve()))
    try:
        if args.command == "doctor":
            data = {"python": sys.version, "packages": versions(["interview-pilot-features", "av", "numpy", "mediapipe", "onnxruntime", "praat-parselmouth", "faster-whisper", "openface-test", "torch", "torchvision", "timm"]),
                    "participant_accuracy_verified": False}
            if args.out:
                write_json(args.out, data)
            print(json.dumps(data, indent=2))
        elif args.command == "catalog":
            from .registry import catalog
            data = catalog()
            if args.out:
                write_json(args.out, data)
            print(json.dumps(data, indent=2))
        elif args.command == "setup-models":
            from .visual import ensure_models
            from .openface import ensure_openface_models
            from .audio import _load_silero, _load_whisper
            from .gestures import ensure_gesture_model
            from .ez_mmla import ensure_ez_models
            data = {"mediapipe": ensure_models(args.models / "mediapipe"),
                    "openface": ensure_openface_models(args.models)}
            _, data["silero"] = _load_silero(str(args.models.resolve()))
            _, data["whisper"] = _load_whisper(args.whisper_model, str(args.models.resolve()))
            data["gestures"] = ensure_gesture_model(args.models)
            data["ez"] = ensure_ez_models(args.models)
            write_json(args.models / "model-receipt.json", data)
            print(f"Verified model receipt: {args.models / 'model-receipt.json'}")
        elif args.command == "audit":
            from .exports import audit_export
            data = audit_export(args.source, args.out, decode=not args.metadata_only)
            write_json(args.out / "audit.json", data)
            print(json.dumps({k: data[k] for k in ("participant_id", "integrity_pass", "main_interview", "issues", "warnings")}, indent=2))
            return 0 if data["integrity_pass"] else 2
        elif args.command == "extract":
            from .pipeline import extract_clip
            regions, reviewed = _regions(args.regions)
            data = extract_clip(args.source, args.out, args.models, regions=regions, reviewed=reviewed,
                                asr=not args.no_asr, whisper_model=args.whisper_model,
                                max_seconds=args.max_seconds, visual_stride=args.visual_stride,
                                profile=args.profile, context=json.loads(args.context.read_text()) if args.context else None,
                                make_contact_sheet=not args.no_contact_sheet)
            print(json.dumps({k: data[k] for k in ("extractors_completed", "suite_steps_finished", "measurement_accuracy_verified", "scope", "window_count", "elapsed_seconds")}, indent=2))
            return 0 if data["extractors_completed"] and data["suite_steps_finished"] else 2
        elif args.command == "extract-export":
            from .runner import process_export, collect_dataset
            data = process_export(args.source, args.out, args.models, profile=args.profile, roles=args.roles, resume=args.resume,
                                  whisper_model=args.whisper_model, regions=json.loads(args.regions.read_text()) if args.regions else None, workers=args.workers)
            data["dataset"] = collect_dataset([args.out], args.out / "dataset")
            write_json(args.out / "batch.json", data)
            print(f"Processed {len(data['clips'])} recordings; see {args.out / 'batch.json'}")
            return 0 if data["status"] == "complete" and data["clips"] else 2
        elif args.command == "run":
            from .runner import run_sources
            data = run_sources(args.source, args.out, args.models, profile=args.profile, roles=args.roles, resume=args.resume, whisper_model=args.whisper_model, workers=args.workers)
            print(json.dumps({"status": data["status"], "sources": data["source_count"], "dataset": data["dataset"]}, indent=2))
            return 0 if data["status"] == "complete" else 2
        elif args.command == "refresh-visual":
            from .refresh import refresh_visual
            data = refresh_visual(args.receipt, args.out, args.frozen_code)
            print(json.dumps({key: data[key] for key in ("code_fingerprint", "extractors_completed", "suite_steps_finished", "window_count")}, indent=2))
            return 0 if data["suite_steps_finished"] else 2
        elif args.command == "dataset":
            from .runner import collect_dataset
            data = collect_dataset(args.roots, args.out)
            print(json.dumps(data, indent=2))
        elif args.command == "research-features":
            from .research_pipeline import build_research_dataset
            data = build_research_dataset(args.roots, args.out, allow_partial_derivations=args.allow_partial_derivations)
            print(json.dumps({"status": data["status"], "counts": data["counts"],
                              "ml_joint_complete_fraction": data["ml_joint_complete_fraction"]}, indent=2))
            return 0 if data["status"] == "complete" else 2
        elif args.command in {"review-transcript", "import-reference"}:
            from .transcript_review import prepare_review, import_reference, score_reference
            data = json.loads(args.audio_result.read_text())
            audio = data.get("audio", data)
            if args.command == "review-transcript":
                result = prepare_review(audio, args.out)
            else:
                reference = import_reference(args.reference, args.out, reviewer=args.reviewer,
                                             independent_reference=args.independent, previous_review=args.previous_review)
                result = score_reference(audio, reference, args.out)
            print(json.dumps(result, indent=2))
        elif args.command == "train":
            from .learning import assignment_rows, evaluate
            from .common import read_jsonl, write_jsonl
            if (args.out / "evaluation.json").exists():
                raise FileExistsError("Existing evaluation is preserved; choose a new output directory")
            rows = list(read_jsonl(args.source))
            if args.mode == "assignment" and any(row.get("assigned_condition") for row in rows):
                rows = assignment_rows(rows)
                write_jsonl(args.out / "participant_assignment_rows.jsonl.gz", rows)
            if args.features and args.features_file:
                raise ValueError("Choose --features or --features-file")
            feature_names = tuple(args.features.split(",")) if args.features else None
            if args.features_file:
                requested = json.loads(args.features_file.read_text())
                feature_names = tuple(requested.get("core", [])) if isinstance(requested, dict) else tuple(requested)
                if not feature_names or not all(isinstance(name, str) for name in feature_names):
                    raise ValueError("Features file must provide a nonempty JSON string list or core list")
            data = evaluate(rows, mode=args.mode,
                            features=feature_names,
                            enforce_support=not args.exploratory_small_sample)
            write_json(args.out / "evaluation.json", data)
            write_jsonl(args.out / "held_out_predictions.jsonl.gz", data["held_out_predictions"])
            write_json(args.out / "split_manifest.json", [{k: fold[k] for k in ("fold", "held_out_participants", "training_participants", "status")} for fold in data["folds"]])
            if data.get("final_model"):
                write_json(args.out / "model.json", data["final_model"])
            print(json.dumps({"status": data["status"], "support": data["support"], "metrics": data.get("metrics")}, indent=2))
            return 0 if data["status"] == "complete" else 2
        elif args.command == "predict":
            from .learning import predict
            from .common import read_jsonl, write_jsonl
            rows = list(read_jsonl(args.source))
            if args.out.resolve() in {args.source.resolve(), args.model.resolve()} or args.out.exists():
                raise FileExistsError("Prediction output must be a new file; source data, models and existing results are preserved")
            model = json.loads(args.model.read_text())
            results = predict(model, rows)
            write_jsonl(args.out, [{"input_row": index, **row} for index, row in enumerate(results)])
            print(f"Wrote {len(results)} research predictions to {args.out}")
        elif args.command == "train-two-stage":
            from .two_stage import run_two_stage
            data = run_two_stage(args.research_root, args.out)
            return 0 if data["counts"]["supported_label_models"] else 2
        elif args.command == "predict-modes":
            from .two_stage import predict_mode_file
            print(json.dumps(predict_mode_file(args.model, args.windows, args.out), indent=2))
        return 0
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
