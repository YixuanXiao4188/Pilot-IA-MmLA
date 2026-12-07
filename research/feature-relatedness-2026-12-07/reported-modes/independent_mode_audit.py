"""Independent original-interval, effect and fixed-model arithmetic audit.

Uses a boundary-segment sweep rather than the analysis interval-union function.
Recomputes existing comparisons only; no additional model/feature search.
"""
import csv,gzip,hashlib,itertools,json,math,statistics,zipfile
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
MODES=("taking-in","remembering","working-out","wording","following","mixed")

def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def num(x):return float(x) if x!="" and x is not None else None

def main():
    evidence=ROOT/"research/pilot-report-readiness-2026-12-07/ia-design/protocol-evidence.json"
    meta=json.loads(evidence.read_text())["participants"]
    people=[p["participant_id"] for p in meta];aliases={p["participant_id"]:p["alias"] for p in meta}
    truth={};recordings=[];source_hashes={};clamped=0;maximum_error=0.
    def equal(a,b,where,tolerance=1e-9):
        nonlocal maximum_error
        if a is None or b is None:assert a is b,(where,a,b)
        else:
            error=abs(float(a)-float(b));assert error<tolerance,(where,a,b,error)
            maximum_error=max(maximum_error,error)
    for p in meta:
        with zipfile.ZipFile(p["archive"]) as archive:raw=archive.read(p["session_member"])
        digest=hashlib.sha256(raw).hexdigest();assert digest==p["session_sha256"]
        source_hashes[p["archive"]+"::"+p["session_member"]]=digest
        session=json.loads(raw)
        assert session["assignment"]["participantID"]==p["participant_id"]
        assert session["assignment"]["condition"]==p["assignment"]
        assert session["assignment"]["source"]=="researcherAssigned"
        truth[p["participant_id"]]=int(session["assignment"]["condition"]=="assisted")
        for response in session["responses"]:
            if response["role"]!="interview":continue
            total=float(response["duration"]);intervals=[];boundaries={0.,total}
            for a in response["annotations"]:
                lo=max(0.,float(a["start"]));hi=min(total,float(a["end"]))
                clamped+=int(lo!=a["start"] or hi!=a["end"])
                if hi<=lo:continue
                kind="uncertain" if a["isUncertain"] else a["labelID"] if a["labelID"] in MODES else "custom"
                intervals.append((lo,hi,kind));boundaries.update([lo,hi])
            cuts=sorted(boundaries);pieces=defaultdict(list)
            for a,b in zip(cuts,cuts[1:]):
                midpoint=(a+b)/2
                active={kind for lo,hi,kind in intervals if lo<=midpoint<hi}
                modes=active&set(MODES);seconds=b-a
                for mode in modes:pieces[mode].append(seconds)
                if modes:pieces["protocol"].append(seconds)
                elif "custom" in active:pieces["custom_only"].append(seconds)
                elif "uncertain" in active:pieces["uncertain_only"].append(seconds)
                else:pieces["unreported"].append(seconds)
            seconds={name:math.fsum(pieces[name]) for name in [*MODES,"protocol","custom_only","uncertain_only","unreported"]}
            equal(sum(seconds[k] for k in ["protocol","custom_only","uncertain_only","unreported"]),total,"recording partition")
            recordings.append(dict(person=p["participant_id"],response=response["id"],question=response["questionID"],duration=total,
                                   seconds=seconds,shares={m:seconds[m]/seconds["protocol"] if seconds["protocol"]>0 else None for m in MODES}))
    assert len(recordings)==84 and sum(truth.values())==3 and len(truth)==7
    saved=read(HERE/"recording_mode_profiles.csv")
    actual={(r["participant_id"],r["response_id"]):r for r in saved}
    assert len(actual)==len(saved)==84
    for r in recordings:
        a=actual[r["person"],r["response"]];s=r["seconds"]
        assert a["question_id"]==r["question"] and (a["assigned_condition"]=="assisted")==bool(truth[r["person"]])
        equal(num(a["session_duration_s"]),r["duration"],"duration")
        for field,key in [("protocol_union_s","protocol"),("custom_only_s","custom_only"),("uncertain_only_s","uncertain_only"),("unreported_s","unreported")]:equal(num(a[field]),s[key],field)
        equal(num(a["all_substantive_union_s"]),s["protocol"]+s["custom_only"],"substantive union")
        equal(num(a["overlap_excess_s"]),sum(s[m] for m in MODES)-s["protocol"],"overlap")
        for m in MODES:
            equal(num(a[m+"_seconds"]),s[m],m+" numerator")
            equal(num(a[m+"_share"]),r["shares"][m],m+" share")
        assert (a["usable_protocol_profile"]=="True")==bool(s["protocol"]>0)
    participant={};question_sets={}
    for person in people:
        own=[r for r in recordings if r["person"]==person];usable=[r for r in own if r["seconds"]["protocol"]>0]
        question_sets[person]={r["question"] for r in usable}
        participant[person]={m:statistics.mean(r["shares"][m] for r in usable) for m in MODES}
    prows=read(HERE/"participant_mode_profiles.csv");assert len(prows)==7
    for a in prows:
        person=a["participant_id"];assert int(a["target"])==truth[person]
        own=[r for r in recordings if r["person"]==person]
        assert int(a["recordings_total"])==len(own)
        assert int(a["recordings_with_protocol_exposure"])==sum(r["seconds"]["protocol"]>0 for r in own)
        for m in MODES:equal(num(a[m]),participant[person][m],"participant "+m)
        for field,key in [("protocol_union_s","protocol"),("custom_only_s","custom_only"),("uncertain_only_s","uncertain_only"),("unreported_s","unreported")]:equal(num(a[field]),sum(r["seconds"][key] for r in own),field)
    common=set.intersection(*(question_sets[p] for p in people));assert len(common)==11
    long=read(HERE/"participant_mode_values_long.csv");assert len(long)==42
    for a in long:
        person,mode=a["participant_id"],a["mode"];own=[r for r in recordings if r["person"]==person and r["seconds"]["protocol"]>0]
        equal(num(a["equal_recording_mean_share"]),participant[person][mode],"long primary")
        weighted=sum(r["seconds"][mode] for r in own)/sum(r["seconds"]["protocol"] for r in own)
        equal(num(a["known_exposure_weighted_share"]),weighted,"long weighted")
        assert int(a["recordings_with_positive_mode_report"])==sum(r["seconds"][mode]>0 for r in own)
    y=np.array([truth[p] for p in people]);associations=read(HERE/"mode_associations.csv");assert len(associations)==6
    bymode={r["mode"]:r for r in associations};computed=[]
    for m in MODES:
        x=np.array([participant[p][m] for p in people]);a=x[y==1];u=x[y==0];delta=float(a.mean()-u.mean())
        rbc=float(np.mean(np.sign(a[:,None]-u[None,:])))
        null=[]
        for chosen in itertools.combinations(range(7),3):
            selected=np.zeros(7,dtype=bool);selected[list(chosen)]=True
            null.append(abs(float(x[selected].mean()-x[~selected].mean())))
        extreme=sum(v>=abs(delta)-1e-12*max(1.,abs(delta)) for v in null);pvalue=extreme/35
        row=bymode[m]
        for field,v in [("assisted_mean",float(a.mean())),("unassisted_mean",float(u.mean())),("mean_difference",delta),("rank_biserial",rbc),("exact_absmean_p",pvalue)]:equal(num(row[field]),v,m+field)
        assert int(row["extreme_assignments"])==extreme and int(row["permutations"])==35
        assert int(row["n_assisted"])==3 and int(row["n_unassisted"])==4
        weighted=[];common_means=[]
        for person in people:
            own=[r for r in recordings if r["person"]==person and r["seconds"]["protocol"]>0]
            weighted.append(sum(r["seconds"][m] for r in own)/sum(r["seconds"]["protocol"] for r in own))
            common_means.append(statistics.mean(r["shares"][m] for r in own if r["question"] in common))
        for field,v in [("weighted_exposure_mean_difference",float(np.mean(np.array(weighted)[y==1])-np.mean(np.array(weighted)[y==0]))),("common_question_mean_difference",float(np.mean(np.array(common_means)[y==1])-np.mean(np.array(common_means)[y==0])))]:equal(num(row[field]),v,m+field)
        computed.append(dict(mode=m,p=pvalue,assisted_mean=float(a.mean()),unassisted_mean=float(u.mean()),mean_difference=delta,rank_biserial=rbc))
    order=sorted(range(6),key=lambda i:computed[i]["p"]);bh=[None]*6;running=1.
    for position in range(5,-1,-1):
        i=order[position];running=min(running,computed[i]["p"]*6/(position+1));bh[i]=min(1.,running)
    harmonic=sum(1/i for i in range(1,7));holm=[None]*6;running=0.
    for position,i in enumerate(order):running=max(running,computed[i]["p"]*(6-position));holm[i]=min(1.,running)
    for i,c in enumerate(computed):
        for field,v in [("bh_q",bh[i]),("by_q",min(1.,bh[i]*harmonic)),("holm_adjusted_p",holm[i])]:equal(num(bymode[c["mode"]][field]),v,c["mode"]+field)
    reference=json.loads((HERE/"retrospective_report_reference.json").read_text())
    x=np.array([[participant[p][m] for m in MODES] for p in people]);prob=[];refit=[]
    assert reference["features"]==list(MODES) and len(reference["folds"])==7
    for held,fold in enumerate(reference["folds"]):
        person=people[held];keep=np.arange(7)!=held;train=x[keep];ty=y[keep]
        assert fold["held_person"]==person and fold["target"]==truth[person]
        assert set(fold["training_people"])==set(people)-{person}
        means=np.array([statistics.mean(col) for col in train.T]);scales=np.array([statistics.pstdev(col) for col in train.T]);on=scales>1e-12
        for a,b in zip(fold["training_means"],means):equal(a,b,"reference mean")
        for a,b in zip(fold["training_scales"],scales):equal(a,b,"reference sd")
        assert fold["enabled_features"]==[m for m,e in zip(MODES,on) if e]
        z=(train[:,on]-means[on])/scales[on];heldz=(x[held,on]-means[on])/scales[on]
        model=LogisticRegression(C=1.,solver="lbfgs",tol=1e-12,max_iter=10000).fit(z,ty)
        sklearn_p=float(model.predict_proba(heldz[None,:])[0,1]);equal(sklearn_p,fold["probability"],"independent sklearn",1e-6)
        design=np.c_[z,np.ones(6)];penalty=np.diag([1.]*z.shape[1]+[0.])
        def objective(theta):
            v=design@theta
            return float(np.sum(np.logaddexp(0,v)-ty*v)+.5*(theta@penalty@theta)),design.T@(expit(v)-ty)+penalty@theta
        def hessian(theta):
            pp=expit(design@theta);return design.T@((pp*(1-pp))[:,None]*design)+penalty
        initial=np.zeros(z.shape[1]+1);initial[-1]=math.log(ty.mean()/(1-ty.mean()))
        opt=minimize(objective,initial,jac=True,hess=hessian,method="trust-exact",options={"gtol":1e-7,"maxiter":1000})
        assert opt.success and np.isfinite(opt.x).all()
        scipy_p=float(expit(heldz@opt.x[:-1]+opt.x[-1]));equal(scipy_p,fold["probability"],"independent SciPy",1e-6)
        assert fold["prediction"]==int(fold["probability"]>=.5)
        prob.append(fold["probability"])
        refit.append(dict(alias=aliases[person],sklearn_probability_absolute_error=abs(sklearn_p-fold["probability"]),scipy_probability_absolute_error=abs(scipy_p-fold["probability"]),scipy_converged=bool(opt.success)))
    pp=np.array(prob);hard=pp>=.5
    expected=dict(correct=int(sum(hard==y)),assisted_found=int(sum(hard&(y==1))),unassisted_correct=int(sum(~hard&(y==0))),
                  accuracy=float(np.mean(hard==y)),balanced_accuracy=float((np.mean(hard[y==1])+np.mean(~hard[y==0]))/2),
                  brier=float(np.mean((pp-y)**2)),cross_entropy=float(-np.mean(y*np.log(pp)+(1-y)*np.log1p(-pp))),
                  auc=float(np.mean((pp[y==1,None]>pp[y==0][None,:])+.5*(pp[y==1,None]==pp[y==0][None,:]))))
    for field,v in expected.items():equal(reference["metrics"][field],v,"reference metric "+field)
    results=json.loads((HERE/"results.json").read_text())
    assert results["code_sha256"]==hashlib.sha256((HERE/"analyze_reported_modes.py").read_bytes()).hexdigest()
    assert results["protocol_metadata_sha256"]==hashlib.sha256(evidence.read_bytes()).hexdigest()
    assert results["recordings_total"]==84 and results["recordings_with_positive_protocol_union"]==83 and results["clamped_annotation_intervals"]==clamped
    for field,key in [("protocol_union_s","protocol"),("custom_only_s","custom_only"),("uncertain_only_s","uncertain_only"),("unreported_s","unreported")]:equal(results[field],sum(r["seconds"][key] for r in recordings),"results "+field)
    with gzip.open(ROOT/".local-data/models/cohort-seven-person-2026-12-07/stage1/oof_probabilities.jsonl.gz","rt") as stream:
        mlkeys={(r["participant_id"],r["response_id"]) for line in stream if (r:=json.loads(line))}
    usable={(r["person"],r["response"]) for r in recordings if r["seconds"]["protocol"]>0}
    assert len(mlkeys)==len(usable)==83 and mlkeys!=usable
    def describe(keys):return [{"alias":aliases[r["person"]],"question":r["question"],"duration":r["duration"]} for r in recordings if (r["person"],r["response"]) in keys]
    audit=dict(status="passed",scope="Original intervals from all7ZIPsessions; independent boundary-segment integration, original six reported modes, existing effect/permutation corrections and fixed profile LOPO refits",
               source_session_hashes=source_hashes,source_sessions=7,source_interviews=84,positive_protocol_profiles=83,
               zero_protocol_recordings=describe({(r["person"],r["response"]) for r in recordings if r["seconds"]["protocol"]==0}),
               profile83_not_same_as_full_window_feature83=True,profile_only_recording=describe(usable-mlkeys),feature_only_recording=describe(mlkeys-usable),
               original_assignment_joins_verified=True,custom_uncertain_unreported_excluded_from_primary_denominator=True,
               per_mode_union_and_overlap_verified=True,null_zero_denominator_preserved=True,
               maximum_sum_mode_shares=max(sum(r["shares"].values()) for r in recordings if r["seconds"]["protocol"]>0),
               equal_recording_then_participant_means_verified=True,all6_effects_exact35assignments_and_BH_BY_Holm6_verified=True,
               exposure_weighted_and11common_question_sensitivities_verified=True,
               group_results=computed,reference_metrics_verified=expected,seven_independent_sklearn_and_SciPy_refits=refit,
               max_absolute_checked_error=maximum_error,
               interpretation="Retrospective reported-mode reference, not automatic/oracle/private cognition truth; source scope differs from stage1target denominator and full-window feature clips")
    (HERE/"independent_mode_audit.json").write_text(json.dumps(audit,indent=2)+"\n")
    print(json.dumps(audit,indent=2))

if __name__=="__main__":main()
