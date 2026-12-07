"""Fixed exploratory direct versus existing participant-level two-stage model.

Reproduce with: python3 compare_direct_fixed18.py [--repo PATH]
POLICY.md is written before fitting. No original model files are changed.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import platform
import sys
import warnings
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import minimize
from scipy.special import expit


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")


def write_csv(path, data):
    rows = list(data)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def aggregate(windows, names, people, *, selected=False):
    """Equal observed windows per recording, then observed recordings per person."""
    clips = defaultdict(list)
    for row in windows:
        if selected and not row["analysis_selected"]:
            continue
        clips[(row["participant_id"], row["response_id"], row["source_sha256"])].append(row)
    recordings = []
    for (person, response, digest), rows in sorted(clips.items()):
        values, support = {}, {}
        for name in names:
            observed = [row["features"].get(name) for row in rows if finite(row["features"].get(name))]
            values[name] = float(np.mean(observed)) if observed else None
            support[name] = len(observed)
        recordings.append(dict(participant_id=person, response_id=response, source_sha256=digest,
                               window_count=len(rows), features=values, observed_windows=support))
    participants = []
    for person in people:
        own = [row for row in recordings if row["participant_id"] == person]
        values, support, window_support = {}, {}, {}
        for name in names:
            observed = [row["features"][name] for row in own if finite(row["features"][name])]
            values[name] = float(np.mean(observed)) if observed else None
            support[name] = len(observed)
            window_support[name] = sum(row["observed_windows"][name] for row in own)
        participants.append(dict(participant_id=person, features=values,
                                 recording_count=len(own), window_count=sum(row["window_count"] for row in own),
                                 observed_recordings=support, observed_windows=window_support))
    return recordings, participants


def fit(rows, names):
    if len({row["participant_id"] for row in rows}) != len(rows):
        raise ValueError("Training requires one row per participant")
    x = np.array([[row["features"].get(name) if finite(row["features"].get(name)) else np.nan
                   for name in names] for row in rows], dtype=float)
    y = np.array([row["target"] for row in rows], dtype=float)
    if set(y) != {0., 1.}:
        raise ValueError("Both classes required in training")
    means, scales, enabled = [], [], []
    for column in x.T:
        observed = column[np.isfinite(column)]
        mean = float(observed.mean()) if len(observed) else 0.
        sd = float(observed.std()) if len(observed) else 0.
        means.append(mean)
        enabled.append(bool(len(observed) and sd > 1e-12))
        scales.append(sd if enabled[-1] else 1.)
    if not any(enabled):
        return None
    xx = ((np.where(np.isfinite(x), x, means)-means)/scales)[:, np.asarray(enabled)]
    prior = float(y.mean())
    def objective(theta):
        logits = xx@theta[:-1]+theta[-1]
        residual = expit(logits)-y
        return (float(np.sum(np.logaddexp(0., logits)-y*logits)+.5*(theta[:-1]@theta[:-1])),
                np.r_[xx.T@residual+theta[:-1], residual.sum()])
    def hessian(theta):
        probability = expit(xx@theta[:-1]+theta[-1])
        variance = probability*(1-probability)
        design = np.c_[xx, np.ones(len(xx))]
        return design.T@(variance[:, None]*design)+np.diag([1.]*xx.shape[1]+[0.])
    initial = np.zeros(xx.shape[1]+1)
    initial[-1] = math.log(prior/(1-prior))
    opt = minimize(objective, initial, method="trust-exact", jac=True, hess=hessian,
                   options={"gtol": 1e-7, "maxiter": 1000})
    if not opt.success or not np.isfinite(opt.x).all():
        raise RuntimeError(f"Optimizer failed: {opt.message}; gradient={opt.jac}")
    return dict(features=list(names), means=means, scales=scales, enabled=enabled,
                coefficients=opt.x[:-1].tolist(), intercept=float(opt.x[-1]),
                training_participants=[row["participant_id"] for row in rows],
                training_prevalence=prior, method="L2 logistic C=1; unpenalized intercept; one row per person",
                optimizer=dict(success=bool(opt.success), message=str(opt.message), iterations=int(opt.nit),
                               loss=float(opt.fun), gradient_max_abs=float(np.max(np.abs(opt.jac)))),
                probability_calibrated=False)


def predict(model, row):
    if model is None:
        return dict(probability=None, prediction=None, abstention_reason="no_informative_training_features")
    raw = [row["features"].get(name) for name in model["features"]]
    informative = [(j, value) for j, (value, on) in enumerate(zip(raw, model["enabled"])) if on]
    if not any(finite(value) for _, value in informative):
        return dict(probability=None, prediction=None, abstention_reason="all_informative_held_inputs_missing")
    z = [(value-model["means"][j])/model["scales"][j] if finite(value) else 0.
         for j, value in informative]
    p = float(expit(np.dot(z, model["coefficients"])+model["intercept"]))
    return dict(probability=p, prediction=int(p >= .5), abstention_reason=None,
                imputed_features=[model["features"][j] for j, value in informative if not finite(value)])


def loss_rows(targets, probabilities):
    out = []
    for y, p in zip(targets, probabilities):
        if not finite(p):
            out.append(dict(brier=None, cross_entropy=None, correct=None))
            continue
        safe = min(1-1e-15, max(1e-15, p))
        out.append(dict(brier=(p-y)**2, cross_entropy=-y*math.log(safe)-(1-y)*math.log1p(-safe),
                        correct=int((p >= .5) == bool(y))))
    return out


def metrics(targets, probabilities):
    if any(not finite(p) for p in probabilities):
        return None
    y, p = np.asarray(targets, dtype=int), np.asarray(probabilities, dtype=float)
    hard = p >= .5
    tp, fn = int(np.sum(hard & (y == 1))), int(np.sum(~hard & (y == 1)))
    fp, tn = int(np.sum(hard & (y == 0))), int(np.sum(~hard & (y == 0)))
    losses = loss_rows(y, p)
    assisted, unassisted = p[y == 1], p[y == 0]
    return dict(people=len(y), accuracy=(tp+tn)/len(y), balanced_accuracy=.5*(tp/(tp+fn)+tn/(tn+fp)),
                assisted_recall=tp/(tp+fn), unassisted_recall=tn/(tn+fp),
                brier=float(np.mean([r["brier"] for r in losses])),
                cross_entropy=float(np.mean([r["cross_entropy"] for r in losses])),
                auc=float(np.mean((assisted[:, None] > unassisted[None, :])+.5*(assisted[:, None] == unassisted[None, :]))),
                tp=tp, fp=fp, tn=tn, fn=fn)


def independent_sklearn_fit(train, held, names, model):
    """Independent transforms and sklearn optimizer for each actual held-out fold."""
    from sklearn.linear_model import LogisticRegression
    columns, held_values, means, scales = [], [], [], []
    for name in names:
        vals = [row["features"].get(name) for row in train]
        observed = [float(v) for v in vals if finite(v)]
        mean = sum(observed)/len(observed) if observed else 0.
        sd = math.sqrt(sum((v-mean)**2 for v in observed)/len(observed)) if observed else 0.
        if not observed or sd <= 1e-12:
            continue
        columns.append([(float(v)-mean)/sd if finite(v) else 0. for v in vals])
        value = held["features"].get(name)
        held_values.append((value-mean)/sd if finite(value) else 0.)
        means.append(mean); scales.append(sd)
    x = np.array(columns).T
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        learner = LogisticRegression(C=1., fit_intercept=True, solver="lbfgs", tol=1e-11, max_iter=10000)
        learner.fit(x, [row["target"] for row in train])
    if caught:
        raise RuntimeError("Independent sklearn fit emitted warning: "+"; ".join(str(w.message) for w in caught))
    independent_p = float(learner.predict_proba(np.array(held_values)[None, :])[0, 1])
    actual_p = predict(model, held)["probability"]
    error = abs(independent_p-actual_p)
    if error >= 1e-6:
        raise AssertionError((independent_p, actual_p, error))
    return dict(held_person=held["participant_id"], sklearn_probability=independent_p,
                implementation_probability=actual_p, absolute_error=error,
                sklearn_iterations=int(learner.n_iter_[0]), warning_count=len(caught),
                coefficient_max_abs_error=float(np.max(np.abs(learner.coef_[0]-model["coefficients"]))),
                intercept_absolute_error=float(abs(learner.intercept_[0]-model["intercept"])))


def run(repo, output):
    assert (output/"POLICY.md").is_file(), "Write policy before fitting"
    policy_hash = hashlib.sha256((output/"POLICY.md").read_bytes()).hexdigest()
    sys.path.insert(0, str(repo))
    from analysis.pilot_features.two_stage import FROZEN_STAGE1_FEATURES
    names = list(FROZEN_STAGE1_FEATURES)
    assert len(names) == len(set(names)) == 18
    analysis = output.parent
    cohort = repo/".local-data/models/cohort-seven-person-2026-12-07"
    source = repo/".local-data/results/cohort-seven-person-features-2026-12-07/all_source_windows.jsonl.gz"
    metadata_path = analysis/"run.json"
    meta = json.loads(metadata_path.read_text())
    people = [r["participant_id"] for r in meta["participants"]]
    targets = [r["target"] for r in meta["participants"]]
    with gzip.open(source, "rt") as stream:
        windows = [row for line in stream if (row := json.loads(line))["role"] == "interview"]
    assert len(windows) == 1487 and sum(r["analysis_selected"] for r in windows) == 1410
    assert len({r["source_sha256"] for r in windows}) == 83
    assert all(not finite(v) or r["qualification"].get(k) is True
               for r in windows for k, v in r["features"].items())
    key = lambda r: (r["participant_id"], r["response_id"], r["source_sha256"], r["start"], r["end"])
    with gzip.open(cohort/"stage1/oof_probabilities.jsonl.gz", "rt") as stream:
        old_keys = {key(json.loads(line)) for line in stream}
    assert len({key(r) for r in windows}) == len(windows) and {key(r) for r in windows} == old_keys
    old_path = cohort/"stage2_evaluation.json"
    old = json.loads(old_path.read_text())
    old_map = {r["participant_id"]: r for r in old["held_out_predictions"]}
    assert set(old_map) == set(people)
    assert [old_map[p]["target"] for p in people] == targets
    assert all(f["held_out_participant"] not in f["training_participants"] for f in old["folds"])
    old_probabilities = [old_map[p]["probability"] for p in people]
    old_metrics = metrics(targets, old_probabilities)
    assert abs(old_metrics["accuracy"]-old["metrics"]["accuracy"]) < 1e-12
    assert abs(old_metrics["brier"]-old["metrics"]["brier_score"]) < 1e-12
    old_losses = loss_rows(targets, old_probabilities)
    summaries, all_audits = {}, []
    for selected, scope in [(False, "primary_full_matched_1487"), (True, "supplementary_selected_1410")]:
        dest = output/scope
        dest.mkdir(parents=True, exist_ok=True)
        recordings, rows = aggregate(windows, names, people, selected=selected)
        rows = [{**row, "target": targets[i]} for i, row in enumerate(rows)]
        probabilities, predictions, models, audits = [], [], [], []
        for held, row in enumerate(rows):
            training = [r for j, r in enumerate(rows) if j != held]
            model = fit(training, names)
            assert row["participant_id"] not in model["training_participants"]
            result = predict(model, row)
            probabilities.append(result["probability"])
            models.append(dict(held_person=row["participant_id"], model=model))
            predictions.append(dict(participant_id=row["participant_id"], target=row["target"], **result,
                                    training_participants=model["training_participants"]))
            audit = independent_sklearn_fit(training, row, names, model)
            audits.append(audit); all_audits.append({"scope": scope, **audit})
        direct_metrics = metrics(targets, probabilities)
        direct_losses = loss_rows(targets, probabilities)
        pairs = []
        for i, person in enumerate(people):
            pairs.append(dict(participant_id=person, alias=meta["participants"][i]["alias"], target=targets[i],
                              direct_probability=probabilities[i], direct_prediction=predictions[i]["prediction"],
                              old_two_stage_probability=old_probabilities[i], old_two_stage_prediction=old_map[person]["prediction"],
                              direct_brier=direct_losses[i]["brier"], two_stage_brier=old_losses[i]["brier"],
                              brier_difference_direct_minus_two_stage=direct_losses[i]["brier"]-old_losses[i]["brier"],
                              direct_cross_entropy=direct_losses[i]["cross_entropy"], two_stage_cross_entropy=old_losses[i]["cross_entropy"],
                              cross_entropy_difference_direct_minus_two_stage=direct_losses[i]["cross_entropy"]-old_losses[i]["cross_entropy"],
                              direct_correct=direct_losses[i]["correct"], two_stage_correct=old_losses[i]["correct"]))
        all_windows = [r for r in windows if not selected or r["analysis_selected"]]
        person_support = []
        for row in rows:
            own = [r for r in all_windows if r["participant_id"] == row["participant_id"]]
            person_support.append(dict(participant_id=row["participant_id"], window_count=len(own),
                                       observed_person_features=sum(finite(v) for v in row["features"].values()),
                                       person_feature_fraction=sum(finite(v) for v in row["features"].values())/18,
                                       observed_window_feature_cells=sum(finite(r["features"].get(name)) for r in own for name in names),
                                       total_window_feature_cells=len(own)*18,
                                       window_feature_cell_fraction=sum(finite(r["features"].get(name)) for r in own for name in names)/(len(own)*18),
                                       complete18_windows=sum(all(finite(r["features"].get(name)) for name in names) for r in own)))
        final = fit(rows, names)
        write_json(dest/"fold_models.json", models)
        write_json(dest/"final_all_person_fit.json", final)
        write_json(dest/"participant_rows.json", rows)
        write_json(dest/"recording_rows.json", recordings)
        write_json(dest/"oof_predictions.json", predictions)
        write_json(dest/"sklearn_refit_audit.json", audits)
        write_csv(dest/"paired_person_predictions_losses.csv", pairs)
        write_csv(dest/"person_support.csv", person_support)
        write_csv(dest/"participant_feature_matrix.csv", ({"participant_id":r["participant_id"],"target":r["target"], **r["features"]} for r in rows))
        prior_probabilities = [(sum(targets)-targets[i])/6 for i in range(7)]
        summaries[scope] = dict(windows=len(all_windows), recordings=len(recordings), people=len(rows),
                               complete18_people=sum(all(finite(v) for v in row["features"].values()) for row in rows),
                               observed_participant_cells=sum(finite(v) for row in rows for v in row["features"].values()),
                               participant_cells=7*18, complete18_windows=sum(r["complete18_windows"] for r in person_support),
                               direct_metrics=direct_metrics, original_two_stage_metrics=old_metrics,
                               fixed_half_reference=metrics(targets, [.5]*7), training_prior_reference=metrics(targets, prior_probabilities),
                               paired_mean_brier_difference=float(np.mean([r["brier_difference_direct_minus_two_stage"] for r in pairs])),
                               paired_mean_cross_entropy_difference=float(np.mean([r["cross_entropy_difference_direct_minus_two_stage"] for r in pairs])),
                               people_with_lower_direct_brier=sum(r["brier_difference_direct_minus_two_stage"] < 0 for r in pairs),
                               sklearn_max_held_probability_error=max(r["absolute_error"] for r in audits),
                               all_optimizer_converged=all(m["model"]["optimizer"]["success"] for m in models) and final["optimizer"]["success"],
                               inference="Descriptive paired losses only; overlapping training folds and seven people do not support a superiority claim",
                               scope_comparison="Matched source-window support" if not selected else "Source scope changed; supplementary sensitivity, not a matched ablation")
        write_json(dest/"summary.json", summaries[scope])
    source_paths = [source, metadata_path, old_path, cohort/"stage1_feature_policy.json", cohort/"stage1/oof_probabilities.jsonl.gz",
                    repo/"analysis/pilot_features/two_stage.py", Path(__file__), output/"POLICY.md"]
    summary = dict(completed_utc=datetime.now(timezone.utc).isoformat(), exploratory=True, fixed_features=names,
                   primary_scope="primary_full_matched_1487", supplementary_scope="supplementary_selected_1410",
                   policy_written_before_fits=True, policy_hash=policy_hash,
                   original_two_stage_predictions_reused=True, previous_models_unchanged=True,
                   probability_calibrated=False, scope_results=summaries,
                   primary_estimand="Paired participant Brier loss direct minus original two-stage; negative favors direct descriptively",
                   caveat="Two fixed pipelines compared on seven existing people; feature development used FD23; not untouched validation or proof of the mode bottleneck's causal effect",
                   source_hashes={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths},
                   software=dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__,platform=platform.platform()))
    write_json(output/"summary.json", summary)
    write_csv(output/"all_sklearn_refits.csv", all_audits)
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[4])
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    run(args.repo.resolve(), args.output.resolve())
