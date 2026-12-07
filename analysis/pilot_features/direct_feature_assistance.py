"""Exploratory raw-feature associations and univariate participant-LOPO models.

No mode labels enter this analysis. Source extraction and previous ML outputs
are read-only. Counts/rates/durations retain their original window estimands.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import itertools
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

VERSION = "direct-feature-assistance-1.0"
QUALITY = {"research_visual.head_gaze_joint_valid_seconds", "research_visual.valid_bilateral_eye_seconds"}


def finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def aggregate(windows, feature, people, *, selected=True):
    """Equal qualified-window mean within clip, then equal observed-clip mean.

    Missing event opportunities remain missing. This is deliberately not a
    pooled-token rate, pooled-event duration, or whole-recording event count.
    """
    clips = defaultdict(list)
    for row in windows:
        if selected and not row["analysis_selected"]:
            continue
        clips[(row["participant_id"], row["response_id"], row["question_id"])].append(row)
    summaries = []
    for (person, response, question), rows in sorted(clips.items()):
        vals = [r["features"][feature] for r in rows if finite(r["features"].get(feature))]
        summaries.append(dict(participant_id=person, response_id=response, question_id=question,
                              observed_windows=len(vals), eligible_windows=len(rows),
                              coverage=len(vals)/len(rows), value=float(np.mean(vals)) if vals else None))
    participants = []
    for person in people:
        own = [r for r in summaries if r["participant_id"] == person]
        vals = [r["value"] for r in own if finite(r["value"])]
        obs = sum(r["observed_windows"] for r in own)
        total = sum(r["eligible_windows"] for r in own)
        participants.append(dict(participant_id=person, value=float(np.mean(vals)) if vals else None,
                                 recording_median=float(np.median(vals)) if vals else None,
                                 observed_recordings=len(vals), eligible_recordings=len(own),
                                 observed_windows=obs, eligible_windows=total,
                                 coverage=obs/total if total else None))
    return summaries, participants


def association(values, targets):
    """Absolute difference-of-means tail over every fixed-size assignment."""
    pairs = [(x, y) for x, y in zip(values, targets) if finite(x)]
    x = np.asarray([p[0] for p in pairs], dtype=float)
    y = np.asarray([p[1] for p in pairs], dtype=int)
    a, u = x[y == 1], x[y == 0]
    out = dict(n_assisted=len(a), n_unassisted=len(u))
    if not len(a) or not len(u):
        return {**out, "status": "group_missing"}
    delta = float(a.mean()-u.mean())
    out.update(assisted_mean=float(a.mean()), unassisted_mean=float(u.mean()),
               assisted_median=float(np.median(a)), unassisted_median=float(np.median(u)),
               mean_difference=delta,
               rank_biserial=float(np.mean(np.sign(a[:, None]-u[None, :]))),
               status="descriptive_only")
    if min(len(a), len(u)) < 2:
        return out
    if np.ptp(x) <= 1e-12:
        return {**out, "status": "constant", "exact_p": None}
    stats = []
    for ix in itertools.combinations(range(len(x)), len(a)):
        mask = np.zeros(len(x), dtype=bool)
        mask[list(ix)] = True
        stats.append(abs(float(x[mask].mean()-x[~mask].mean())))
    tolerance = 1e-12*max(1., abs(delta))
    count = sum(t >= abs(delta)-tolerance for t in stats)
    leave_one = []
    for i in range(len(x)):
        xx, yy = np.delete(x, i), np.delete(y, i)
        if np.any(yy == 1) and np.any(yy == 0):
            leave_one.append(float(xx[yy == 1].mean()-xx[yy == 0].mean()))
    return {**out, "status": "tested", "exact_p": count/len(stats),
            "extreme_assignments": count, "permutations": len(stats),
            "leave_one_difference_min": min(leave_one), "leave_one_difference_max": max(leave_one),
            "leave_one_same_direction_fraction": float(np.mean(np.sign(leave_one) == np.sign(delta)))}


def adjust(pvalues):
    """BH, arbitrary-dependence BY and family-wise Holm; no filtering by p."""
    p = np.asarray(pvalues, dtype=float)
    m = len(p)
    if not m:
        return [], [], []
    order = np.argsort(p, kind="stable")
    ranks = np.arange(1, m+1)
    bh_sorted = np.minimum.accumulate((p[order]*m/ranks)[::-1])[::-1]
    holm_sorted = np.maximum.accumulate(p[order]*(m-ranks+1))
    bh, by, holm = np.empty(m), np.empty(m), np.empty(m)
    bh[order] = np.minimum(1., bh_sorted)
    by[order] = np.minimum(1., bh_sorted*np.sum(1/ranks))
    holm[order] = np.minimum(1., holm_sorted)
    return bh.tolist(), by.tolist(), holm.tolist()


def metrics(y, p):
    y, p = np.asarray(y, dtype=int), np.asarray(p, dtype=float)
    hard = p >= .5
    a, u = p[y == 1], p[y == 0]
    tp, fn = int(np.sum(hard & (y == 1))), int(np.sum(~hard & (y == 1)))
    fp, tn = int(np.sum(hard & (y == 0))), int(np.sum(~hard & (y == 0)))
    safe = np.clip(p, 1e-15, 1-1e-15)
    return dict(n=len(y), accuracy=float(np.mean(hard == y)),
                balanced_accuracy=.5*(tp/(tp+fn)+tn/(tn+fp)),
                assisted_recall=tp/(tp+fn), unassisted_recall=tn/(tn+fp),
                auc=float(np.mean((a[:, None] > u[None, :])+.5*(a[:, None] == u[None, :]))),
                brier=float(np.mean((p-y)**2)),
                cross_entropy=float(-np.mean(y*np.log(safe)+(1-y)*np.log1p(-safe))),
                tp=tp, fp=fp, tn=tn, fn=fn)


def lopo(values, targets, people):
    """One predictor, one independent row per person; fixed C=1, no tuning.

    No imputation is used: incomplete participant support suppresses headline
    metrics. Constant training folds explicitly return their training prior.
    """
    if any(not finite(x) for x in values):
        return {"status": "incomplete_participant_support", "metrics": None, "folds": []}
    x, y = np.asarray(values, dtype=float), np.asarray(targets, dtype=float)
    if np.ptp(x) <= 1e-12:
        return {"status": "constant_participant_summary", "metrics": None, "folds": []}
    folds = []
    for held in range(len(x)):
        keep = np.arange(len(x)) != held
        train, yy = x[keep], y[keep]
        mean, scale, prior = float(train.mean()), float(train.std()), float(yy.mean())
        if not 0 < prior < 1:
            return {"status": "insufficient_training_classes", "metrics": None, "folds": folds}
        z = (train-mean)/scale if scale > 1e-12 else np.zeros(len(train))
        coefficient, intercept, fallback = 0., math.log(prior/(1-prior)), scale <= 1e-12
        if not fallback:
            def objective(theta):
                logits = z*theta[0]+theta[1]
                residual = expit(logits)-yy
                loss = np.sum(np.logaddexp(0., logits)-yy*logits)+.5*theta[0]**2
                return float(loss), np.array([z@residual+theta[0], residual.sum()])
            def hessian(theta):
                probability = expit(z*theta[0]+theta[1])
                variance = probability*(1-probability)
                return np.array([[np.sum(z*z*variance)+1., z@variance],
                                 [z@variance, variance.sum()]])
            opt = minimize(objective, [0., intercept], method="trust-exact", jac=True, hess=hessian,
                           options={"gtol": 1e-7, "maxiter": 1000})
            if not opt.success or not np.isfinite(opt.x).all():
                raise RuntimeError(f"Univariate optimizer failed: {opt.message}; gradient={opt.jac}; parameters={opt.x}; train={train}")
            coefficient, intercept = map(float, opt.x)
        transformed = (x[held]-mean)/scale if not fallback else 0.
        probability = float(expit(coefficient*transformed+intercept))
        folds.append(dict(held_person=people[held], training_people=[p for i, p in enumerate(people) if i != held],
                          training_mean=mean, training_scale=scale, coefficient=coefficient, intercept=intercept,
                          training_prior=prior, constant_training_fallback=fallback, target=int(y[held]),
                          held_value=float(x[held]), probability=probability, prediction=int(probability >= .5)))
    return dict(status="complete_lopo", metrics=metrics(y, [f["probability"] for f in folds]), folds=folds,
                training_prior_metrics=metrics(y, [f["training_prior"] for f in folds]),
                fixed_half_metrics=metrics(y, np.full(len(y), .5)))


def csv_write(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run(source, assignments, dictionary, output):
    output.mkdir(parents=True, exist_ok=True)
    definitions = json.loads(dictionary.read_text())["feature_definitions"]
    features = sorted(definitions)
    truth = json.loads(assignments.read_text())
    truth = [r for r in truth if r["role"] == "interview"]
    mapping = {(r["participant_id"], r["response_id"], r["source_sha256"]): r for r in truth}
    assert len(mapping) == len(truth), "Duplicate source assignment"
    conditions = defaultdict(set)
    for r in truth:
        conditions[r["participant_id"]].add(r["assigned_condition"])
    assert all(len(v) == 1 and next(iter(v)) in {"assisted", "unassisted"} for v in conditions.values())
    people = sorted(conditions)
    targets = [int(next(iter(conditions[p])) == "assisted") for p in people]
    with gzip.open(source, "rt") as f:
        windows = [r for line in f if (r := json.loads(line))["role"] == "interview"]
    keys = set()
    for r in windows:
        identity = (r["participant_id"], r["response_id"], r["source_sha256"])
        assert identity in mapping and mapping[identity]["question_id"] == r["question_id"]
        key = (*identity, r["start"], r["end"])
        assert key not in keys and abs(r["end"]-r["start"]-5.) < 1e-6
        keys.add(key)
        assert set(r["features"]) == set(features)
        assert all(not finite(v) or r["qualification"].get(k) is True for k, v in r["features"].items())
    rows, participant_rows, recording_rows, prediction_rows, details = [], [], [], [], {}
    for feature in features:
        clips, participants = aggregate(windows, feature, people)
        _, full = aggregate(windows, feature, people, selected=False)
        values = [r["value"] for r in participants]
        stats = association(values, targets)
        median_stats = association([r["recording_median"] for r in participants], targets)
        full_stats = association([r["value"] for r in full], targets)
        observed = [r for r in windows if r["analysis_selected"] and finite(r["features"][feature])]
        primary = dict(feature=feature, family=definitions[feature].get("family"), unit=definitions[feature]["unit"],
                       definition=definitions[feature]["definition"], qualifying_rule=definitions[feature]["qualifying_rule"],
                       observed_windows=len(observed), eligible_windows=sum(r["analysis_selected"] for r in windows),
                       window_coverage=len(observed)/sum(r["analysis_selected"] for r in windows),
                       participant_min_coverage=min((r["coverage"] for r in participants if r["coverage"] is not None), default=0.),
                       full_seven_people=all(finite(x) for x in values),
                       **stats, full_interview_mean_difference=full_stats.get("mean_difference"),
                       recording_median_difference=median_stats.get("mean_difference"))
        if feature in QUALITY:
            primary["status"] = "quality_only_not_behavior"
            for key in ("exact_p", "permutations", "extreme_assignments"):
                primary.pop(key, None)
            prediction = {"status": "quality_only_not_behavior", "metrics": None, "folds": []}
        elif not observed:
            primary["status"] = "unavailable_no_qualified_measurements"
            prediction = {"status": primary["status"], "metrics": None, "folds": []}
        else:
            prediction = lopo(values, targets, people)
        primary["prediction_status"] = prediction["status"]
        primary.update({"lopo_"+k: v for k, v in (prediction["metrics"] or {}).items()})
        # Same-question sensitivity restricts every participant to identical
        # observed question identities; never fits or selects a joint model.
        question_maps = {p: {r["question_id"]: r["value"] for r in clips
                             if r["participant_id"] == p and finite(r["value"])} for p in people}
        common = sorted(set.intersection(*(set(question_maps[p]) for p in people)))
        common_values = [float(np.mean([question_maps[p][q] for q in common])) if common else None for p in people]
        common_stats = association(common_values, targets)
        primary.update(common_observed_questions=len(common), common_question_mean_difference=common_stats.get("mean_difference"))
        rows.append(primary)
        for r in participants:
            participant_rows.append({"feature": feature, "target": targets[people.index(r["participant_id"])], **r})
        for r in clips:
            recording_rows.append({"feature": feature, **r})
        for r in prediction["folds"]:
            prediction_rows.append({"feature": feature, **{k: v for k, v in r.items() if k != "training_people"},
                                    "training_people": "|".join(r["training_people"])})
        details[feature] = dict(association=stats, median_sensitivity=median_stats,
                                full_interview_sensitivity=full_stats, common_question_sensitivity=common_stats,
                                common_questions=common, prediction=prediction)
    tested = [r for r in rows if r["status"] == "tested"]
    bh, by, holm = adjust([r["exact_p"] for r in tested])
    for r, b, y, h in zip(tested, bh, by, holm):
        r.update(bh_q=b, by_q=y, holm_adjusted_p=h)
    for filename, data in [("feature_associations.csv", rows), ("participant_feature_values.csv", participant_rows),
                           ("recording_feature_values.csv", recording_rows), ("single_feature_lopo_predictions.csv", prediction_rows)]:
        csv_write(output/filename, data)
    (output/"details.json").write_text(json.dumps(details, indent=2, allow_nan=False))
    metadata = dict(version=VERSION, completed_utc=datetime.now(timezone.utc).isoformat(),
                    exploratory=True, target="researcher-assigned assistance condition; not verified actual use",
                    source_files={str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in [source, assignments, dictionary]},
                    analysis_code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    independent_people=len(people), assisted_people=sum(targets), unassisted_people=len(targets)-sum(targets),
                    participants=[dict(participant_id=p, alias=f"P{i+1:02d}", target=t) for i, (p, t) in enumerate(zip(people, targets))],
                    source_interview_recordings=len(truth), represented_recordings=len({r["response_id"] for r in windows}),
                    interview_windows=len(windows), selected_interview_windows=sum(r["analysis_selected"] for r in windows),
                    feature_count=len(features), status_counts=dict(Counter(r["status"] for r in rows)),
                    multiplicity_family_size=len(tested), bh_below_05=sum(r["bh_q"] < .05 for r in tested),
                    by_below_05=sum(r["by_q"] < .05 for r in tested),
                    policy="Selected interview response windows regardless of mode annotation; qualified finite values only; equal windows within recording, equal observed recordings within person; no imputation, no covariates, no threshold tuning, no joint feature selection.",
                    test="Exact absolute mean-difference permutation tail, including observed assignment; all tested nonconstant behavioral fields form one correction family.",
                    assumptions="Participant assignment exchangeability is a null assumption, not established randomization. Correlated recordings/windows are never permutation units.",
                    predictions="Univariate L2 logistic C=1 per feature; leave one entire person out; training-only scaling; complete seven-person support required; constant-training folds explicitly use training prior; probability uncalibrated.",
                    limitations=["Only seven independent participants; all comparisons exploratory after previous analyses.",
                                 "Group assignment is not independently verified actual assistance use.",
                                 "Camera angle, physiology, microphone, language and ASR errors can confound group effects.",
                                 "Conditional-event features average available opportunities, not absence-coded zeros.",
                                 "Rates are means of qualified window rates, not pooled token/event rates; counts are mean count per five-second window.",
                                 "Ranking all features is exploratory selection; top-feature LOPO is not an independent winner validation.",
                                 "BH depends on correlation assumptions; BY and Holm supplied as conservative sensitivity.",
                                 "Selected response regions use extraction provenance; automatic prompt alignment is not independent human reference."])
    (output/"run.json").write_text(json.dumps(metadata, indent=2, allow_nan=False))
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--assignments", required=True, type=Path)
    parser.add_argument("--dictionary", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.source, args.assignments, args.dictionary, args.output), indent=2))
