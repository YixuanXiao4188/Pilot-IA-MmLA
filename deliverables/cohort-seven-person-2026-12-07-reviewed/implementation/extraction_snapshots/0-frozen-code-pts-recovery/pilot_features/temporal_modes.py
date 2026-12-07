"""Independent sigmoid models for annotated temporal-mode occupancy fractions.

Fractions are conditional on annotated/assessable time, not hidden-state truth.
Every preprocessing parameter is fitted using training rows only. This module
does not select features, normalize labels into a simplex, or calibrate scores.
"""
from __future__ import annotations

import math
from collections import Counter

VERSION = "temporal-modes-soft-logistic-v1"
MASS_EPS = 1e-8
RESERVED = {"participant_id", "response_id", "question_id", "source_sha256", "role", "assigned_condition",
            "target", "targets", "target_fractions", "target_masks", "assessable", "row_id", "start", "end", "fold"}


def _finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _names(feature_names, labels):
    names=list(feature_names);labels=list(labels)
    if not labels or len(labels)!=len(set(labels)) or any(not isinstance(x,str) or not x for x in labels):
        raise ValueError("Use nonempty unique label names")
    if not names or len(names)!=len(set(names)) or any(not isinstance(x,str) or not x or x in RESERVED or x.startswith(("context.","metadata.","target.")) for x in names):
        raise ValueError("Use an explicit unique numeric measurement feature list; metadata/targets are not predictors")
    return names,labels


def _recording(row):
    identifier=row.get("source_sha256") or row.get("response_id")
    if not isinstance(identifier,str) or not identifier:
        raise ValueError("Every row requires a recording source hash or response_id outside predictors")
    return identifier


def _target(row,label):
    mask=row.get("assessable",True)
    if isinstance(mask,dict):mask=mask.get(label,False)
    if mask is None or mask is False:return None
    if mask is not True:raise ValueError("Assessability must be boolean or a per-label boolean dictionary")
    value=row.get("targets",{}).get(label)
    if value is None:return None
    if not _finite(value) or not 0<=value<=1:raise ValueError(f"Target {label} must be a finite fraction in[0,1] or null")
    return float(value)


def _matrix(rows,names):
    import numpy as np
    output=[]
    for row in rows:
        features=row.get("features")
        if not isinstance(features,dict):raise ValueError("Rows need a separate features dictionary")
        values=[]
        for name in names:
            value=features.get(name)
            if value is None:values.append(float("nan"))
            elif _finite(value):values.append(float(value))
            else:raise ValueError(f"Nonfinite/nonnumeric feature {name}; missing evidence must be null")
        output.append(values)
    return np.asarray(output,dtype=float).reshape(len(rows),len(names))


def _weights(rows):
    import numpy as np
    recordings=[_recording(r) for r in rows];counts=Counter(recordings)
    return np.asarray([1/counts[r] for r in recordings],dtype=float)


def _support(rows,label):
    import numpy as np
    indices=[i for i,r in enumerate(rows) if _target(r,label) is not None]
    eligible=[rows[i] for i in indices]
    y=np.asarray([_target(r,label) for r in eligible],dtype=float)
    weights=_weights(eligible)
    positive=float(weights@y) if len(y) else 0.0
    negative=float(weights@(1-y)) if len(y) else 0.0
    positive_recordings=sorted({_recording(r) for r,v in zip(eligible,y) if v>MASS_EPS})
    negative_recordings=sorted({_recording(r) for r,v in zip(eligible,y) if 1-v>MASS_EPS})
    reason=("no_assessable_targets" if not indices else "no_positive_target_mass" if positive<=MASS_EPS else
            "no_negative_target_mass" if negative<=MASS_EPS else "positive_support_in_fewer_than_two_recordings" if len(positive_recordings)<2 else None)
    support={"eligible_rows":len(indices),"recordings":len({_recording(r) for r in eligible}),
             "positive_mass_recording_weighted":positive,"negative_mass_recording_weighted":negative,
             "positive_recordings":positive_recordings,"negative_recordings":negative_recordings,
             "positive_recording_count":len(positive_recordings),"negative_recording_count":len(negative_recordings),
             "gate":"positive and negative recording-weighted target mass>1e-8; positive occupancy in>=2 distinct recordings",
             "gate_pass":reason is None,"reason":reason}
    return support,indices,y,weights


def _preprocess(x,rows):
    import numpy as np
    records=sorted({_recording(r) for r in rows})
    positions=[[i for i,r in enumerate(rows) if _recording(r)==record] for record in records]
    means=[];scales=[];active=[];observed_counts=[]
    for j in range(x.shape[1]):
        groups=[x[pos,j][np.isfinite(x[pos,j])] for pos in positions]
        groups=[v for v in groups if len(v)]
        mean=float(np.mean([v.mean() for v in groups])) if groups else 0.0
        variance=float(np.mean([np.mean((v-mean)**2) for v in groups])) if groups else 0.0
        if not math.isfinite(mean) or not math.isfinite(variance):raise ValueError("Nonfinite training preprocessing moments")
        enabled=bool(groups) and variance>1e-12
        means.append(mean);scales.append(math.sqrt(variance) if enabled else 1.0);active.append(enabled)
        observed_counts.append(sum(len(v) for v in groups))
    return {"means":means,"scales":scales,"enabled":active,"training_observed_counts":observed_counts,
            "rule":"Training-only equal-recording observed means/variances; null->training mean; nonvarying/all-missing columns disabled"}


def _transform(raw,pre):
    import numpy as np
    enabled=np.asarray(pre["enabled"],dtype=bool)
    return ((np.where(np.isfinite(raw),raw,pre["means"])-pre["means"])/pre["scales"])[:,enabled]


def fit_modes(rows,feature_names,labels):
    """Fit C=1 one-vs-rest logistic models using fractional binomial targets.

    Each label uses only its assessable training rows. Each recording's eligible
    row weights sum to one. No inverse-class balancing or row-count rescaling.
    Unsupported labels are retained with null coefficients and explicit reasons.
    """
    import numpy as np
    from scipy.optimize import minimize
    from scipy.special import expit
    rows=list(rows);names,labels=_names(feature_names,labels)
    raw=_matrix(rows,names)
    for row in rows:_recording(row)
    models={}
    for label in labels:
        support,indices,y,weights=_support(rows,label)
        entry={"status":"unsupported","reason":support["reason"],"support":support,
               "training_prior":float(weights@y/weights.sum()) if len(y) else None,
               "training_rows":indices,"preprocessing":None,"coefficients":None,"intercept":None}
        if not support["gate_pass"]:models[label]=entry;continue
        training=[rows[i] for i in indices]
        try:
            pre=_preprocess(raw[indices],training);entry["preprocessing"]=pre
            if not any(pre["enabled"]):
                entry["reason"]="no_varying_informative_training_features";models[label]=entry;continue
            x=_transform(raw[indices],pre);prior=entry["training_prior"]
            def objective(theta):
                z=x@theta[:-1]+theta[-1]
                loss=float(weights@(np.logaddexp(0,z)-y*z)+.5*(theta[:-1]@theta[:-1]))
                residual=weights*(expit(z)-y)
                return loss,np.r_[x.T@residual+theta[:-1],residual.sum()]
            initial=np.zeros(x.shape[1]+1);initial[-1]=math.log(prior/(1-prior))
            fit=minimize(objective,initial,method="L-BFGS-B",jac=True,
                         options={"maxiter":2000,"gtol":1e-8,"ftol":1e-12})
            if not fit.success or not np.isfinite(fit.x).all():
                entry.update(status="fit_failed",reason="optimizer_did_not_converge",optimization_message=str(fit.message))
            else:
                entry.update(status="supported",reason=None,coefficients=fit.x[:-1].tolist(),intercept=float(fit.x[-1]),
                             optimization_loss=float(fit.fun),optimization_iterations=int(fit.nit))
        except (ValueError,FloatingPointError,OverflowError) as exc:
            entry.update(status="fit_failed",reason=f"training_preprocessing_or_optimizer_failure:{type(exc).__name__}:{exc}")
        models[label]=entry
    return {"version":VERSION,"feature_names":names,"labels":labels,"models":models,
            "method":"independent L2 soft-label logistic sigmoid; C=1; intercept unpenalized",
            "objective":"sum(recording-balanced soft binary cross-entropy)+0.5*sum(coefficient^2)",
            "weighting":"Each eligible recording has total weight1 per label; no rescaling to number of windows",
            "probability_calibrated":False,"labels_are_mutually_exclusive":False,
            "target_semantics":"Reported/annotated occupancy conditional on assessable annotated time; not hidden-state truth",
            "training_row_count":len(rows),"training_recordings":sorted({_recording(r) for r in rows}),
            "scientific_accuracy_established":False}


def predict_modes(model,rows):
    """Return independent sigmoid probabilities; all-informative-missing abstains."""
    import numpy as np
    from scipy.special import expit
    rows=list(rows);names,labels=_names(model["feature_names"],model["labels"])
    raw=_matrix(rows,names)
    output=[{"probabilities":{},"label_status":{},"input_status":{},"probability_calibrated":False} for _ in rows]
    for label in labels:
        trained=model["models"][label]
        if trained["status"]!="supported":
            for out in output:
                out["probabilities"][label]=None;out["label_status"][label]=trained["status"]
                out["input_status"][label]={"reason":trained["reason"],"all_informative_inputs_missing":None,"missing_features":None}
            continue
        pre=trained["preprocessing"];enabled=np.asarray(pre["enabled"],dtype=bool)
        transformed=_transform(raw,pre)
        probabilities=expit(transformed@np.asarray(trained["coefficients"])+trained["intercept"])
        for i,out in enumerate(output):
            missing=[names[j] for j in range(len(names)) if not np.isfinite(raw[i,j])]
            no_input=not bool(np.isfinite(raw[i,enabled]).any())
            out["probabilities"][label]=None if no_input else float(probabilities[i])
            out["label_status"][label]="abstained_missing_inputs" if no_input else "supported"
            out["input_status"][label]={"all_informative_inputs_missing":no_input,"missing_features":missing,
                                        "imputed_feature_count":int(sum(not np.isfinite(raw[i,j]) for j in range(len(names)) if enabled[j])),
                                        "used_training_prior_as_prediction":False}
    return output


def _classification(tp,fp,tn,fn):
    precision=tp/(tp+fp) if tp+fp else None
    recall=tp/(tp+fn) if tp+fn else None
    specificity=tn/(tn+fp) if tn+fp else None
    return {"precision":precision,"recall":recall,"specificity":specificity,
            "f1":2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
            "balanced_accuracy":(recall+specificity)/2 if recall is not None and specificity is not None else None,
            "recording_weighted_confusion":{"tp":tp,"fp":fp,"tn":tn,"fn":fn}}


def _metrics(rows,targets,probabilities):
    import numpy as np
    if not rows:return None
    y=np.asarray(targets,dtype=float);p=np.asarray(probabilities,dtype=float);w=_weights(rows);total=float(w.sum())
    safe=np.clip(p,1e-15,1-1e-15)
    ce=float(w@(-y*np.log(safe)-(1-y)*np.log1p(-safe))/total)
    brier=float(w@(y*(1-p)**2+(1-y)*p**2)/total)
    hard=p>=.5;truth=y>=.5
    tp=float(w@(hard&truth));fp=float(w@(hard&~truth));tn=float(w@(~hard&~truth));fn=float(w@(~hard&truth))
    etp=float(w@(y*hard));efp=float(w@((1-y)*hard));etn=float(w@((1-y)*~hard));efn=float(w@(y*~hard))
    return {"soft_cross_entropy":ce,"expected_brier":brier,"squared_error_to_occupancy":float(w@((p-y)**2)/total),
            "rows":len(rows),"recordings":len({_recording(r) for r in rows}),
            "secondary_threshold_0_5":{**_classification(tp,fp,tn,fn),"reference":"target_fraction>=0.5","prediction":"probability>=0.5"},
            "secondary_fractional_confusion_at_0_5":{**_classification(etp,efp,etn,efn),"reference":"fractional positive/negative occupancy mass","prediction":"probability>=0.5"},
            "weighting":"Equal recording total weight1 over eligible evaluated rows; expected Brier is not detection accuracy"}


def evaluate_modes(rows,feature_names,labels,group_key="response_id"):
    """OOF person-held-out when>=3 people, otherwise exploratory group-held-out.

    Headline metrics require predictions for *every* eligible label row; failed
    folds are never dropped to improve an aggregate. The fold-training prior
    baseline is retained even where a classifier lacks required label support.
    """
    rows=list(rows);names,labels=_names(feature_names,labels);_matrix(rows,names)
    for row in rows:_recording(row)
    people=sorted({r["participant_id"] for r in rows if isinstance(r.get("participant_id"),str) and r["participant_id"]})
    person_split=len(people)>=3
    actual_key="participant_id" if person_split else group_key
    groups=[]
    for row in rows:
        group=row.get(actual_key)
        if not isinstance(group,str) or not group:raise ValueError(f"Every evaluation row needs nonempty {actual_key}")
        groups.append(group)
    record_groups={}
    for row,group in zip(rows,groups):
        record=_recording(row)
        if record in record_groups and record_groups[record]!=group:
            raise ValueError("One physical recording appears in different held-out groups")
        record_groups[record]=group
    oof=[None]*len(rows);folds=[]
    unique=sorted(set(groups))
    for fold,heldout in enumerate(unique):
        train=[i for i,g in enumerate(groups) if g!=heldout];test=[i for i,g in enumerate(groups) if g==heldout]
        model=fit_modes([rows[i] for i in train],names,labels)
        predictions=predict_modes(model,[rows[i] for i in test])
        statuses=[x["status"] for x in model["models"].values()]
        folds.append({"fold":fold,"group_key":actual_key,"held_out_group":heldout,
                      "training_participants":sorted({rows[i].get("participant_id") for i in train if rows[i].get("participant_id")}),
                      "held_out_participants":sorted({rows[i].get("participant_id") for i in test if rows[i].get("participant_id")}),
                      "training_recordings":sorted({_recording(rows[i]) for i in train}),
                      "held_out_recordings":sorted({_recording(rows[i]) for i in test}),
                      "training_rows":train,"held_out_rows":test,"model":model,
                      "status":"complete" if all(s=="supported" for s in statuses) else "partial"})
        for i,prediction in zip(test,predictions):
            metadata={k:rows[i].get(k) for k in ("participant_id","response_id","source_sha256","start","end")}
            oof[i]={**metadata,**prediction,"input_row":i,"row_id":rows[i].get("row_id",i),"fold":fold,
                    "targets":{label:_target(rows[i],label) for label in labels},
                    "training_prior_probabilities":{label:model["models"][label]["training_prior"] for label in labels}}
    metrics={}
    for label in labels:
        support,eligible,targets,_=_support(rows,label)
        probabilities=[oof[i]["probabilities"][label] for i in eligible]
        baseline=[oof[i]["training_prior_probabilities"][label] for i in eligible]
        covered=sum(p is not None for p in probabilities)
        all_covered=bool(eligible) and covered==len(eligible) and len(unique)>=2 and support["gate_pass"]
        baseline_ready=bool(eligible) and all(p is not None for p in baseline) and len(unique)>=2
        model_metrics=_metrics([rows[i] for i in eligible],targets,probabilities) if all_covered else None
        baseline_metrics=_metrics([rows[i] for i in eligible],targets,baseline) if baseline_ready else None
        improvement=None
        if model_metrics and baseline_metrics:
            improvement={"soft_cross_entropy_reduction":baseline_metrics["soft_cross_entropy"]-model_metrics["soft_cross_entropy"],
                         "expected_brier_reduction":baseline_metrics["expected_brier"]-model_metrics["expected_brier"]}
        metrics[label]={"status":"complete" if all_covered else "unsupported_or_incomplete_oof",
                        "reason":support["reason"] or (None if all_covered else "at_least_one_eligible_fold_or_input_unsupported"),
                        "support":support,"eligible_rows":len(eligible),"predicted_rows":covered,
                        "coverage":covered/len(eligible) if eligible else None,
                        "model":model_metrics,"training_prior_baseline":baseline_metrics,"improvement_vs_prior":improvement,
                        "no_successful_fold_only_headline":True,
                        "eligible_prediction_status_counts":dict(Counter(oof[i]["label_status"][label] for i in eligible))}
    statuses=[v["status"] for v in metrics.values()]
    return {"version":VERSION,"status":"complete" if statuses and all(s=="complete" for s in statuses) else "partial",
            "evaluation_scope":"primary_leave_participant_out" if person_split else "exploratory_leave_"+actual_key+"_out",
            "group_key":actual_key,"exploratory":not person_split,"participant_count":len(people),"group_count":len(unique),
            "feature_names":names,"labels":labels,"folds":folds,"oof_predictions":oof,"held_out_predictions":oof,
            "metrics":metrics,"probability_calibrated":False,"scientific_accuracy_established":False,
            "limitations":["Soft target is annotated/report occupancy conditional on annotated time, not hidden-state ground truth.",
                           "Independent label sigmoids need not sum to1; overlap is allowed.",
                           "Fixed externally supplied feature names; any earlier developmental feature selection must be disclosed and repeated within training folds if part of a future evaluation.",
                           "Unsupported classes/folds and all-informative-missing inputs remain null; incomplete-label headline metrics remain null."]}
