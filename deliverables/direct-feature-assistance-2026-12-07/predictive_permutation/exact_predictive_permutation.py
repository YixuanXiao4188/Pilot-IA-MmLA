"""Exact search-aware check of the 50 univariate LOPO feature classifiers.

Run from any directory: python exact_predictive_permutation.py [--repo PATH]
This supplementary analysis imports, and does not alter, the primary fixed-C=1
LOPO learner. It permutes participant condition labels, never windows/clips.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import importlib.util
import itertools
import json
import math
import platform
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    rows = list(rows)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def exact_tail(distribution, value):
    count = int(np.count_nonzero(np.asarray(distribution) >= value-1e-12))
    return count / len(distribution), count


def run(repo, analysis, output):
    output.mkdir(parents=True, exist_ok=True)
    module_path = repo / "analysis/pilot_features/direct_feature_assistance.py"
    spec = importlib.util.spec_from_file_location("fixed_primary_direct_feature_assistance", module_path)
    primary = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(primary)
    run_path = analysis / "run.json"
    input_paths = [run_path, analysis/"feature_associations.csv", analysis/"participant_feature_values.csv",
                   analysis/"details.json", module_path, Path(__file__)]
    metadata = json.loads(run_path.read_text())
    people = [row["participant_id"] for row in metadata["participants"]]
    observed_y = np.array([row["target"] for row in metadata["participants"]], dtype=int)
    assert len(people) == 7 and int(observed_y.sum()) == 3
    associations = read_csv(analysis/"feature_associations.csv")
    eligible = sorted(row["feature"] for row in associations if row["prediction_status"] == "complete_lopo")
    assert len(eligible) == 50
    participant_rows = read_csv(analysis/"participant_feature_values.csv")
    values = {(r["feature"], r["participant_id"]): float(r["value"]) if r["value"] else None
              for r in participant_rows}
    matrix = np.array([[values[feature, person] for feature in eligible] for person in people], dtype=float)
    assert np.isfinite(matrix).all()
    assert all(np.ptp(matrix[:, j]) > 1e-12 for j in range(len(eligible)))
    assert not set(eligible) & primary.QUALITY
    assignments = list(itertools.combinations(range(len(people)), int(observed_y.sum())))
    observed_combination = tuple(np.flatnonzero(observed_y).tolist())
    observed_index = assignments.index(observed_combination)
    targets = np.zeros((len(assignments), len(people)), dtype=int)
    for i, combination in enumerate(assignments):
        targets[i, list(combination)] = 1
    assert len(assignments) == math.comb(7, 3) == 35
    np.testing.assert_array_equal(targets[observed_index], observed_y)

    metric_names = ("accuracy", "balanced_accuracy", "auc")
    metrics = {key: np.full((len(assignments), len(eligible)), np.nan) for key in metric_names}
    original_minimize = primary.minimize
    context, optimizer_rows, fold_rows, long_rows = {}, [], [], []

    def audited_minimize(*args, **kwargs):
        result = original_minimize(*args, **kwargs)
        optimizer_rows.append({**context, "optimizer_in_call": context.get("optimizer_calls", 0),
                               "success": bool(result.success), "status": int(result.status),
                               "message": str(result.message), "iterations": int(result.nit),
                               "gradient_max_abs": float(np.max(np.abs(result.jac))),
                               "parameters_finite": bool(np.isfinite(result.x).all())})
        context["optimizer_calls"] = context.get("optimizer_calls", 0) + 1
        return result

    primary.minimize = audited_minimize
    details = json.loads((analysis/"details.json").read_text())
    max_observed_error = 0.
    try:
        for j, feature in enumerate(eligible):
            for i, target in enumerate(targets):
                context.clear()
                context.update(feature=feature, assignment_index=i, optimizer_calls=0)
                prediction = primary.lopo(matrix[:, j].tolist(), target.tolist(), people)
                assert prediction["status"] == "complete_lopo" and len(prediction["folds"]) == 7
                for key in metric_names:
                    metrics[key][i, j] = prediction["metrics"][key]
                long_rows.append({"feature": feature, "assignment_index": i,
                                  "observed_assignment": i == observed_index, **prediction["metrics"]})
                for fold_index, fold in enumerate(prediction["folds"]):
                    fold_rows.append({"feature": feature, "assignment_index": i,
                                      "fold_index": fold_index, **fold})
                if i == observed_index:
                    saved = details[feature]["prediction"]
                    for key in prediction["metrics"]:
                        error = abs(prediction["metrics"][key]-saved["metrics"][key])
                        max_observed_error = max(max_observed_error, error)
                    for a, b in zip(prediction["folds"], saved["folds"]):
                        assert a["held_person"] == b["held_person"]
                        max_observed_error = max(max_observed_error, abs(a["probability"]-b["probability"]))
            print(f"Completed {j+1}/{len(eligible)}: {feature}", flush=True)
    except BaseException:
        write_csv(output/"optimizer_audit_partial.csv", optimizer_rows)
        raise
    finally:
        primary.minimize = original_minimize

    assert max_observed_error < 1e-10, max_observed_error
    assert all(row["success"] and row["parameters_finite"] for row in optimizer_rows)
    assert all(np.isfinite(value).all() for value in metrics.values())
    assert len(fold_rows) == 35*50*7
    constant_fallbacks = sum(f["constant_training_fallback"] for f in fold_rows)
    assert len(optimizer_rows)+constant_fallbacks == len(fold_rows)

    feature_results = []
    for j, feature in enumerate(eligible):
        row = {"feature": feature}
        for key in metric_names:
            observed = float(metrics[key][observed_index, j])
            pvalue, extreme = exact_tail(metrics[key][:, j], observed)
            row.update({f"observed_{key}": observed, f"exact_{key}_p": pvalue,
                        f"{key}_extreme_assignments": extreme})
        feature_results.append(row)
    bh, by, holm = primary.adjust([row["exact_balanced_accuracy_p"] for row in feature_results])
    for row, b, y, h in zip(feature_results, bh, by, holm):
        row.update(balanced_accuracy_bh_q_50=b, balanced_accuracy_by_q_50=y,
                   balanced_accuracy_holm_p_50=h)
    feature_results.sort(key=lambda row: (-row["observed_balanced_accuracy"], row["feature"]))

    global_results = {}
    for key in metric_names:
        maximum = np.max(metrics[key], axis=1)
        observed = float(maximum[observed_index])
        pvalue, extreme = exact_tail(maximum, observed)
        global_results[key] = {"observed_maximum_across_50": observed,
                               "exact_search_aware_p": pvalue,
                               "extreme_assignments": extreme,
                               "max_statistic_each_assignment": maximum.tolist(),
                               "observed_winning_features": [eligible[j] for j in range(len(eligible))
                                                             if metrics[key][observed_index,j] >= observed-1e-12]}

    assignment_rows = [{"assignment_index": i, "observed_assignment": i == observed_index,
                        "assisted_people": "|".join(people[j] for j in assignment),
                        **{f"maximum_{key}_across_50": float(np.max(metrics[key][i])) for key in metric_names}}
                       for i, assignment in enumerate(assignments)]
    write_csv(output/"assignment_max_statistics.csv", assignment_rows)
    write_csv(output/"all_feature_assignment_metrics.csv", long_rows)
    write_csv(output/"feature_exact_predictive_tests.csv", feature_results)
    write_csv(output/"optimizer_audit.csv", optimizer_rows)
    write_csv(output/"fixed_participant_feature_matrix.csv",
              ({"participant_id": person, "observed_target": int(observed_y[i]),
                **{feature: float(matrix[i,j]) for j, feature in enumerate(eligible)}}
               for i, person in enumerate(people)))
    with gzip.open(output/"all_lopo_fold_predictions.jsonl.gz", "wt") as stream:
        for row in fold_rows:
            stream.write(json.dumps(row, allow_nan=False)+"\n")
    np.savez_compressed(output/"predictive_permutation_matrices.npz",
                        feature_names=np.asarray(eligible), people=np.asarray(people),
                        observed_target=observed_y, assignment_targets=targets,
                        feature_values=matrix, **metrics)
    summary = dict(
        completed_utc=datetime.now(timezone.utc).isoformat(), exploratory=True,
        objective="Search-aware exact permutation sensitivity for the 50 single-feature classifiers; separate from the 63-feature mean-association family",
        target="Researcher-assigned assistance condition, not independently verified use",
        independent_people=7, assisted_people=3, unassisted_people=4, features=50,
        assignments=len(assignments), observed_assignment_index=observed_index,
        inclusion="Same 50 nonconstant behavioral predictors with all seven participant summaries; feature values and selection fixed across assignments",
        learner="Imported primary univariate L2 logistic C=1, cutoff=.5; training-only scaling; full participant LOPO rerun for every assignment",
        null="Exchangeability of the three assisted assignments across seven participants; random assignment not established",
        tail="Upper tail including observed assignment, denominator=35, no +1 correction; tolerance=1e-12",
        search_accounting="Maximum metric across the same 50 features recomputed independently for every assignment",
        primary_predictive_statistic="maximum balanced accuracy across 50; accuracy/AUC supplementary",
        calibration="Probabilities uncalibrated; no independent winner validation",
        association_multiplicity="The primary 63-feature mean-difference family and its corrections are unchanged; predictive BH/BY/Holm uses a distinct 50-feature balanced-accuracy family",
        observed_replay_max_absolute_error=max_observed_error,
        fitted_or_fallback_folds=len(fold_rows), optimizer_fits=len(optimizer_rows),
        constant_training_fallbacks=constant_fallbacks,
        optimizer_successes=sum(row["success"] for row in optimizer_rows),
        optimizer_failures=sum(not row["success"] for row in optimizer_rows),
        max_final_gradient_max_abs=max(row["gradient_max_abs"] for row in optimizer_rows),
        optimizer_message_counts=dict(Counter(row["message"] for row in optimizer_rows)),
        predictive_balanced_accuracy_bh_below_05=sum(row["balanced_accuracy_bh_q_50"] < .05 for row in feature_results),
        global_max_results=global_results,
        top_feature_results=feature_results[:10],
        source_hashes={str(path.resolve()): sha(path) for path in input_paths},
        primary_run_code_hash=metadata["analysis_code_sha256"],
        runtime={"python":sys.version,"platform":platform.platform(),"numpy":np.__version__,"scipy":scipy.__version__})
    (output/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    print(json.dumps({"global_max_results": global_results,
                      "optimizer_fits":len(optimizer_rows),"optimizer_failures":summary["optimizer_failures"],
                      "max_gradient":summary["max_final_gradient_max_abs"],
                      "observed_replay_max_error":max_observed_error}, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[4])
    parser.add_argument("--analysis", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    run(args.repo.resolve(), args.analysis.resolve(), args.output.resolve())
