"""Fixed participant-held-out research benchmarks with training-only transforms.

Labels must be supplied with provenance. Extraction does not invent private
thought labels; rule-proxy evaluations are explicitly marked as such.
"""
from __future__ import annotations

from itertools import product
import math

from .features import PRIMARY_FEATURES, COORDINATION_FEATURES

WHITELIST = PRIMARY_FEATURES + COORDINATION_FEATURES


def registered_research_features():
    """Explicit measurement registry; metadata and unavailable constructs excluded."""
    from .research_visual import FEATURE_DEFINITIONS as visual, UNAVAILABLE
    from .research_speech import FEATURE_DEFINITIONS as speech
    from .research_activity import FEATURE_NAMES as activity
    from .research_pipeline import QUALITY_ONLY_FIELDS
    blocked = {"substantive_answer_onset_s", "self_directed_talk_count"}
    names = (["research_visual." + key for key in visual if key not in UNAVAILABLE]
             + ["research_speech." + key for key in speech if key not in blocked]
             + ["research_activity." + key for key in activity])
    return tuple(name for name in names if name not in QUALITY_ONLY_FIELDS)
ASSIGNMENT_FEATURES = ("speech_fraction", "internal_pause_fraction", "recognized_words_per_minute",
                       "head_yaw_iqr_deg", "head_excursion_pause_overlap_fraction")
TARGET_SOURCES = {"independent_researcher", "agent_observation", "participant_report", "assigned_condition", "rule_proxy", "synthetic_control"}


def eligible_rows(rows):
    kept, excluded = [], []
    for index, row in enumerate(rows):
        if row.get("role") is not None and row["role"] != "interview":
            excluded.append({"row": index, "reason": "outside_main_interview_role"})
            continue
        target = row.get("target")
        if row.get("assessable") is not True or target not in (0, 1) or target is None:
            excluded.append({"row": index, "reason": "unknown_or_unassessable_target"})
            continue
        if not isinstance(row.get("participant_id"), str) or not row["participant_id"]:
            raise ValueError("Every labeled row needs a participant_id outside predictors")
        if row.get("target_source") not in TARGET_SOURCES:
            raise ValueError("Every target needs explicit supported provenance")
        if not isinstance(row.get("features"), dict):
            raise ValueError("Every row needs a separate numeric feature object")
        kept.append(dict(row, _input_row=index, target=int(target)))
    if not kept:
        raise ValueError("No assessable labeled rows. Unknown targets were not converted to negatives.")
    if len({row["target_source"] for row in kept}) != 1:
        raise ValueError("Evaluate target-source tracks separately; do not merge reports, independent references and proxy labels")
    return kept, excluded


def assignment_rows(rows):
    """One row/person, equal questions, from explicit recorded availability only."""
    import numpy as np
    persons = {}
    for row in rows:
        if row.get("role") != "interview" or row.get("assigned_condition") not in {"assisted", "unassisted"}:
            continue
        participant = row.get("participant_id")
        if not participant:
            raise ValueError("Assignment aggregation needs participant IDs")
        persons.setdefault(participant, []).append(row)
    output = []
    for participant, records in sorted(persons.items()):
        conditions = {row["assigned_condition"] for row in records}
        if len(conditions) != 1:
            raise ValueError("Inconsistent recorded assignment for one participant")
        question_set = {row.get("question_id") or row.get("response_id") for row in records}
        if not question_set or any(not isinstance(q, str) or not q for q in question_set):
            raise ValueError("Assignment aggregation needs question or response IDs")
        question_ids = sorted(question_set)
        features, support = {}, {}
        for feature in ASSIGNMENT_FEATURES:
            questions = []
            for question in question_ids:
                values = []
                for row in records:
                    if (row.get("question_id") or row.get("response_id")) != question:
                        continue
                    value = row.get("features", {}).get(feature)
                    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
                        values.append(value)
                if values:
                    questions.append(float(np.mean(values)))
            features[feature] = float(np.mean(questions)) if questions else None
            support[feature] = len(questions)
        condition = next(iter(conditions))
        output.append({"participant_id": participant, "features": features, "target": int(condition == "assisted"),
                       "target_source": "assigned_condition", "assessable": True,
                       "question_count": len(question_ids), "feature_question_support": support,
                       "aggregation": "Within-question mean of eligible primary-window values, then equal-question mean over observed questions; not a full-clip IQR or verified actual-use target."})
    if not output:
        raise ValueError("No recorded assignment/interview rows; do not infer assignment labels from faces, words or missingness")
    return output


def _matrix(rows, features):
    import numpy as np
    allowed = set(WHITELIST) | set(registered_research_features())
    if any(name not in allowed for name in features) or len(features) != len(set(features)):
        raise ValueError("Use an explicit unique subset of the registered measurement whitelist")
    values = []
    for row in rows:
        array = []
        for name in features:
            value = row["features"].get(name)
            if value is None:
                array.append(float("nan"))
            elif isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
                array.append(float(value))
            else:
                raise ValueError(f"Nonfinite or nonnumeric predictor {name}; use null for unavailable evidence")
        values.append(array)
    return np.asarray(values, dtype=float)


def fit(rows, features=WHITELIST, *, c=1.0):
    import numpy as np
    from scipy.optimize import minimize
    from scipy.special import expit
    if c != 1.0:
        raise ValueError("This benchmark freezes C=1; a tuning workflow needs separately declared nested evaluation")
    x = _matrix(rows, features)
    y = np.asarray([row["target"] for row in rows], dtype=float)
    if set(y) != {0, 1}:
        raise ValueError("Both target classes are required in every training fold")
    groups = sorted({row["participant_id"] for row in rows})
    indices = [[i for i, row in enumerate(rows) if row["participant_id"] == group] for group in groups]
    weights = np.zeros(len(rows), dtype=float)
    for positions in indices:
        weights[positions] = 1 / len(positions)
    means, scales, enabled = [], [], []
    for column in range(len(features)):
        observed_groups = [x[pos, column][np.isfinite(x[pos, column])] for pos in indices]
        observed_groups = [values for values in observed_groups if len(values)]
        mean = float(np.mean([values.mean() for values in observed_groups])) if observed_groups else 0.0
        variance = float(np.mean([np.mean((values - mean) ** 2) for values in observed_groups])) if observed_groups else 0.0
        active = bool(observed_groups) and variance > 1e-12
        means.append(mean); scales.append(math.sqrt(variance) if active else 1.0); enabled.append(active)
    enabled_array = np.asarray(enabled, dtype=bool)
    transformed = (np.where(np.isfinite(x), x, means) - means) / scales
    transformed = transformed[:, enabled_array]
    prevalence = float(np.sum(weights * y) / weights.sum())
    def objective(theta):
        coefficients, intercept = theta[:-1], theta[-1]
        logit = transformed @ coefficients + intercept
        loss = float(np.dot(weights, np.logaddexp(0, logit) - y * logit) + .5 * np.dot(coefficients, coefficients))
        residual = weights * (expit(logit) - y)
        gradient = np.r_[transformed.T @ residual + coefficients, residual.sum()]
        return loss, gradient
    initial = np.zeros(transformed.shape[1] + 1)
    initial[-1] = math.log(prevalence / (1 - prevalence))
    optimized = minimize(objective, initial, method="L-BFGS-B", jac=True, options={"maxiter": 2000, "gtol": 1e-8})
    if not optimized.success:
        raise ValueError(f"Fixed logistic optimization did not converge: {optimized.message}")
    return {"schema_version": 1, "method": "L2 logistic regression, C=1, unpenalized intercept",
            "features": list(features), "means": means, "scales": scales, "enabled": enabled,
            "coefficients": optimized.x[:-1].tolist(), "intercept": float(optimized.x[-1]),
            "training_prevalence": prevalence, "training_participants": groups,
            "weighting": "Each participant's eligible row weights sum to one; never rescaled to window count",
            "objective": "sum(weighted binary log loss) + coefficient_squared_norm/2",
            "optimization_loss": float(optimized.fun), "probability_calibrated": False}


def predict(model, rows):
    import numpy as np
    from scipy.special import expit
    raw = _matrix(rows, model["features"])
    enabled = np.asarray(model["enabled"], dtype=bool)
    x = (np.where(np.isfinite(raw), raw, model["means"]) - model["means"]) / model["scales"]
    scores = expit(x[:, enabled] @ np.asarray(model["coefficients"]) + model["intercept"])
    fallback = ~np.any(np.isfinite(raw[:, enabled]), axis=1) if enabled.any() else np.ones(len(rows), dtype=bool)
    scores[fallback] = model["training_prevalence"]
    return [{"score": float(score), "prediction": int(score >= .5), "all_informative_inputs_missing": bool(missing)}
            for score, missing in zip(scores, fallback)]


def _metrics(predictions):
    groups = {row["participant_id"] for row in predictions}
    counts = {group: sum(row["participant_id"] == group for row in predictions) for group in groups}
    tp = fp = tn = fn = 0.0
    for row in predictions:
        weight = 1 / counts[row["participant_id"]]
        if row["target"] == 1 and row["prediction"] == 1: tp += weight
        elif row["target"] == 0 and row["prediction"] == 1: fp += weight
        elif row["target"] == 0 and row["prediction"] == 0: tn += weight
        else: fn += weight
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    return {"weighted_confusion": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
            "weighted_precision": precision, "weighted_recall": recall,
            "weighted_f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "balanced_accuracy": (recall + specificity) / 2,
            "independent_participants": len(groups), "rows": len(predictions)}


def _positive_episodes(rows):
    if all(row.get("episode_id") is not None for row in rows if row["target"]):
        return len({(row["participant_id"], row["episode_id"]) for row in rows if row["target"]})
    if not all(isinstance(row.get("start"), (int, float)) and isinstance(row.get("end"), (int, float)) and row.get("response_id") for row in rows):
        return None
    count, previous = 0, None
    for row in sorted(rows, key=lambda row: (row["participant_id"], row["response_id"], row["start"])):
        continuing = previous and previous["target"] and previous["participant_id"] == row["participant_id"] and previous["response_id"] == row["response_id"] and abs(previous["end"] - row["start"]) <= 1e-6
        if row["target"] and not continuing:
            count += 1
        previous = row
    return count


def evaluate(rows, *, mode="display", features=None, enforce_support=True):
    rows, excluded = eligible_rows(rows)
    groups = sorted({row["participant_id"] for row in rows})
    names = tuple(features or (ASSIGNMENT_FEATURES if mode == "assignment" else WHITELIST))
    _matrix(rows, names)
    support = {"people_with_positive_rows": len({r['participant_id'] for r in rows if r['target'] == 1}),
               "people_with_negative_rows": len({r['participant_id'] for r in rows if r['target'] == 0}),
               "positive_episodes": _positive_episodes(rows)}
    gate = mode != "display" or (support["people_with_positive_rows"] >= 8 and support["people_with_negative_rows"] >= 8 and
                                 support["positive_episodes"] is not None and support["positive_episodes"] >= 20)
    if enforce_support and not gate:
        return {"status": "insufficient_label_support", "mode": mode, "support": support,
                "support_gate_pass": False, "features": list(names), "target_source": rows[0]["target_source"],
                "excluded_unknown_rows": excluded, "folds": [], "held_out_predictions": [],
                "required_support": "8 positive-contributing people, 8 negative-contributing people, 20 distinct positive episodes; a feasibility screen, not proof of power",
                "scientific_measurement_validation_established": False}
    if mode == "display":
        heldouts = [(person,) for person in groups]
    elif mode == "assignment":
        if len(rows) != len(groups) or not 3 <= len(names) <= 6:
            raise ValueError("Assignment benchmark requires one row per person and 3–6 frozen predictors")
        heldouts = list(product([row["participant_id"] for row in rows if row["target"] == 0],
                                [row["participant_id"] for row in rows if row["target"] == 1]))
    else:
        raise ValueError("mode must be display or assignment")
    if len(groups) < 3 or not heldouts:
        raise ValueError("Insufficient independent people/classes for the declared benchmark")
    folds, predictions, errors = [], [], []
    for number, held in enumerate(heldouts):
        train = [row for row in rows if row["participant_id"] not in held]
        test = [row for row in rows if row["participant_id"] in held]
        fold = {"fold": number, "held_out_participants": list(held), "training_participants": sorted({row['participant_id'] for row in train})}
        try:
            model = fit(train, names)
            fold["status"], fold["model"] = "complete", model
            for row, prediction in zip(test, predict(model, test)):
                predictions.append({"fold": number, "input_row": row["_input_row"], "participant_id": row["participant_id"],
                                    "target": row["target"], **prediction})
        except ValueError as exc:
            fold["status"], fold["error"] = "unestimable", str(exc)
            errors.append({"fold": number, "reason": str(exc)})
        folds.append(fold)
    result = {"schema_version": 1, "status": "complete" if not errors else "unestimable", "mode": mode,
              "target_source": rows[0]["target_source"], "features": list(names), "folds": folds,
              "held_out_predictions": predictions, "excluded_unknown_rows": excluded, "errors": errors,
              "scientific_measurement_validation_established": False,
              "evaluation_scope": "New participants on the supplied tasks; no claim of new-task or tool-use detection",
              "support": support, "support_gate_pass": gate, "support_gate_enforced": enforce_support}
    if not errors:
        result["metrics"] = _metrics(predictions)
        if mode == "assignment":
            result["metrics"]["mean_opposite_arm_pair_accuracy"] = sum(row["prediction"] == row["target"] for row in predictions) / len(predictions)
            correctness = {}
            for person in groups:
                individual = [row for row in predictions if row["participant_id"] == person]
                fraction = sum(row["prediction"] == row["target"] for row in individual) / len(individual)
                correctness[person] = {"correctness_fraction_across_partners": fraction, "partner_count": len(individual),
                                       "description": "always_correct" if fraction == 1 else "never_correct" if fraction == 0 else "sometimes_correct"}
            result["per_person_partner_results"] = correctness
            result["paired_scope"] = f"Benchmark trains on N-2={len(groups)-2} people; final model trains on N={len(groups)}. Pairs are dependent, and partner fractions are not a majority-vote deployment prediction."
        result["final_model"] = fit(rows, names)
    if result["target_source"] == "rule_proxy":
        result["interpretation"] = "This tests agreement with the defining extraction rule, not independent recognition validity."
    return result
