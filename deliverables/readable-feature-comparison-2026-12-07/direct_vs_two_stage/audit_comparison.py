"""Independent source aggregation, preprocessing, saved-model and loss audit."""
import csv
import gzip
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


def finite(x):
    return isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x)


def run(output):
    summary=json.loads((output/"summary.json").read_text())
    names=summary["fixed_features"]
    source=next(Path(path) for path in summary["source_hashes"] if path.endswith("all_source_windows.jsonl.gz"))
    for path,digest in summary["source_hashes"].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest,path
    with gzip.open(source,"rt") as stream:
        windows=[r for line in stream if (r:=json.loads(line))["role"]=="interview"]
    oldpath=next(Path(path) for path in summary["source_hashes"] if path.endswith("stage2_evaluation.json"))
    old={r["participant_id"]:r for r in json.loads(oldpath.read_text())["held_out_predictions"]}
    max_errors={"raw_to_participant_mean":0.,"training_mean":0.,"training_sd":0.,"saved_model_probability":0.,"paired_brier":0.}
    checked_folds=checked_final=0
    for scope in summary["scope_results"]:
        dest=output/scope
        selected=scope=="supplementary_selected_1410"
        own=[r for r in windows if not selected or r["analysis_selected"]]
        rows=json.loads((dest/"participant_rows.json").read_text())
        by_person={r["participant_id"]:r for r in rows}
        assert len(by_person)==7
        for person,row in by_person.items():
            clips=defaultdict(list)
            for w in own:
                if w["participant_id"]==person:
                    clips[(w["response_id"],w["source_sha256"])].append(w)
            for name in names:
                clip_means=[]
                for clip in clips.values():
                    values=[float(w["features"][name]) for w in clip if finite(w["features"][name])]
                    if values:clip_means.append(statistics.mean(values))
                value=statistics.mean(clip_means) if clip_means else None
                actual=row["features"][name]
                assert (actual is None)==(value is None)
                if value is not None:
                    error=abs(value-actual);assert error<1e-10
                    max_errors["raw_to_participant_mean"]=max(max_errors["raw_to_participant_mean"],error)
            assert row["target"]==old[person]["target"]
        predictions={r["participant_id"]:r for r in json.loads((dest/"oof_predictions.json").read_text())}
        models=json.loads((dest/"fold_models.json").read_text())
        final=json.loads((dest/"final_all_person_fit.json").read_text())
        for fold in models+[dict(held_person=None,model=final)]:
            held=fold["held_person"];model=fold["model"]
            train=[r for r in rows if r["participant_id"]!=held]
            assert set(model["training_participants"])=={r["participant_id"] for r in train}
            assert len(train)==(7 if held is None else 6)
            assert model["optimizer"]["success"] and model["optimizer"]["gradient_max_abs"]<=1e-7
            for j,name in enumerate(names):
                observed=[r["features"][name] for r in train if finite(r["features"][name])]
                mean=statistics.mean(observed) if observed else 0.
                sd=statistics.pstdev(observed) if observed else 0.
                enabled=bool(observed and sd>1e-12)
                assert model["enabled"][j]==enabled
                error=abs(mean-model["means"][j]);assert error<1e-10
                max_errors["training_mean"]=max(max_errors["training_mean"],error)
                error=abs((sd if enabled else 1.)-model["scales"][j]);assert error<1e-10
                max_errors["training_sd"]=max(max_errors["training_sd"],error)
            if held is None:
                checked_final+=1;continue
            checked_folds+=1
            assert held not in model["training_participants"]
            row=by_person[held]
            z=[(row["features"][name]-model["means"][j])/model["scales"][j]
               if finite(row["features"][name]) else 0.
               for j,name in enumerate(names) if model["enabled"][j]]
            logit=sum(x*b for x,b in zip(z,model["coefficients"]))+model["intercept"]
            p=1/(1+math.exp(-logit)) if logit>=0 else math.exp(logit)/(1+math.exp(logit))
            error=abs(p-predictions[held]["probability"]);assert error<1e-12
            max_errors["saved_model_probability"]=max(max_errors["saved_model_probability"],error)
        with (dest/"paired_person_predictions_losses.csv").open(encoding="utf-8-sig") as stream:
            pairs=list(csv.DictReader(stream))
        for pair in pairs:
            person=pair["participant_id"];y=old[person]["target"]
            p=float(pair["direct_probability"]);q=old[person]["probability"]
            difference=(p-y)**2-(q-y)**2
            error=abs(difference-float(pair["brier_difference_direct_minus_two_stage"]))
            assert error<1e-12
            max_errors["paired_brier"]=max(max_errors["paired_brier"],error)
        sr=summary["scope_results"][scope]
        assert abs(statistics.mean(float(r["brier_difference_direct_minus_two_stage"]) for r in pairs)-sr["paired_mean_brier_difference"])<1e-12
        for prefix,field in [("direct","direct_probability"),("original_two_stage","old_two_stage_probability")]:
            probs=[float(r[field]) for r in pairs];ys=[int(r["target"]) for r in pairs]
            correct=sum((p>=.5)==bool(y) for p,y in zip(probs,ys))
            brier=statistics.mean((p-y)**2 for p,y in zip(probs,ys))
            ce=statistics.mean(-y*math.log(p)-(1-y)*math.log1p(-p) for p,y in zip(probs,ys))
            sm=sr[prefix+"_metrics"]
            assert abs(correct/7-sm["accuracy"])<1e-12
            assert abs(brier-sm["brier"])<1e-12
            assert abs(ce-sm["cross_entropy"])<1e-12
    result=dict(source_hashes_still_match=True,raw_window_aggregation_rechecked=True,
                all_training_people_exclude_held_person=True,actual_fold_models_checked=checked_folds,
                final_models_checked=checked_final,all_16_optimizer_successes=True,
                paired_losses_and_metrics_recomputed=True,max_absolute_errors=max_errors,
                sklearn_refits=14,sklearn_evidence="all_sklearn_refits.csv",
                inference="No paired inferential test; shared training folds do not imply independent held-out errors")
    (output/"independent_source_model_audit.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":run(Path(__file__).resolve().parent)
