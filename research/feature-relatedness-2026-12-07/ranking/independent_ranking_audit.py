"""Independent original18 ranking audit; no fitting or additional searches."""
import csv,hashlib,json,math,statistics
from collections import Counter,defaultdict
from pathlib import Path
from scipy.stats import rankdata

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]

def read(path):
    with path.open(encoding="utf-8-sig",newline="") as stream:return list(csv.DictReader(stream))
def number(x):
    if x=="" or x is None:return None
    value=float(x);return value if math.isfinite(value) else None
def mean(xs):
    vals=[v for v in xs if v is not None];return statistics.mean(vals) if vals else None
def effect(values,truth):
    # Independent average-rank Mann-Whitney identity, including half-credit ties.
    a=[i for i,t in enumerate(truth) if t==1];u=[i for i,t in enumerate(truth) if t==0]
    ranks=rankdata(values,method="average")
    auc=(sum(float(ranks[i]) for i in a)-len(a)*(len(a)+1)/2)/(len(a)*len(u))
    higher=sum(values[i]>values[j] for i in a for j in u)
    lower=sum(values[i]<values[j] for i in a for j in u)
    ties=sum(values[i]==values[j] for i in a for j in u)
    return 2*auc-1,higher,lower,ties,len(a)*len(u)
def competition_rank(effects):
    groups=defaultdict(list)
    for feature,value in effects.items():groups[round(abs(value),12)].append(feature)
    result={};position=1
    for score in sorted(groups,reverse=True):
        for feature in groups[score]:result[feature]=position
        position+=len(groups[score])
    return result

def main():
    policy=json.loads((HERE/"ranking_policy.json").read_text())
    statsdir=ROOT/"deliverables/direct-feature-assistance-2026-12-07"
    raw=read(statsdir/"participant_feature_values.csv")
    oldstats={r["feature"]:r for r in read(statsdir/"feature_associations.csv")}
    names=json.loads((ROOT/".local-data/models/cohort-seven-person-2026-12-07/stage1_feature_policy.json").read_text())["names"]
    evidence=json.loads((ROOT/"research/pilot-report-readiness-2026-12-07/ia-design/protocol-evidence.json").read_text())
    people=sorted(p["participant_id"] for p in evidence["participants"])
    target={p["participant_id"]:int(p["assignment"]=="assisted") for p in evidence["participants"]}
    assert len(names)==18 and len(people)==7 and sum(target.values())==3
    lookup={(r["participant_id"],r["feature"]):number(r["value"]) for r in raw}
    assert all(int(r["target"])==target[r["participant_id"]] for r in raw)
    source=ROOT/".local-data/results/cohort-seven-person-features-2026-12-07/all_source_features.csv"
    source_rows=[r for r in read(source) if r["role"]=="interview" and r["analysis_selected"]=="True"]
    assert len(source_rows)==1410
    clips=defaultdict(list)
    for r in source_rows:clips[r["participant_id"],r["response_id"]].append(r)
    maxerror=0.;checks=Counter()
    def equal(a,b,where):
        nonlocal maxerror
        if a is None or b is None:assert a is b,(where,a,b)
        else:
            error=abs(float(a)-float(b));assert error<1e-10,(where,a,b,error)
            maxerror=max(maxerror,error)
    values={}
    for feature in names:
        values[feature]=[]
        for person in people:
            clipmeans=[mean([number(r[feature]) for r in rows]) for (p,c),rows in clips.items() if p==person]
            expected=mean(clipmeans);assert expected is not None
            equal(expected,lookup[person,feature],"original-source participant mean")
            values[feature].append(expected);checks["raw_to_selected_person_means"]+=1
    truth=[target[p] for p in people]
    effects={f:effect(values[f],truth)[0] for f in names};ranks=competition_rank(effects)
    fullpath=ROOT/".local-data/analysis/direct-feature-assistance-2026-12-07/direct_vs_two_stage/primary_full_matched_1487/participant_rows.json"
    full={r["participant_id"]:r for r in json.loads(fullpath.read_text())}
    full_effect={f:effect([full[p]["features"][f] for p in people],truth)[0] for f in names}
    loo={}
    for held,person in enumerate(people):
        yy=[t for i,t in enumerate(truth) if i!=held]
        ee={f:effect([v for i,v in enumerate(values[f]) if i!=held],yy)[0] for f in names};rr=competition_rank(ee)
        for feature in names:
            loo[person,feature]=dict(delta=ee[feature],rank=rr[feature],tie_count=sum(round(abs(v),12)==round(abs(ee[feature]),12) for v in ee.values()))
    saved_loo=read(HERE/"leave_one_person_ranks.csv")
    assert len(saved_loo)==126 and {(r["held_person"],r["feature"]) for r in saved_loo}==set(loo)
    for r in saved_loo:
        key=r["held_person"],r["feature"];expected=loo[key]
        assert set(r["training_people"].split("|"))==set(people)-{r["held_person"]}
        equal(r["delta"],expected["delta"],"LOO effect")
        assert int(r["rank"])==expected["rank"] and int(r["tie_count"])==expected["tie_count"]
        checks["leave_one_effect_rank_tie_rows"]+=1
    sparsepath=ROOT/"deliverables/sparse-direct-assistance-2026-12-07/selected_window_sensitivity/full_results.json"
    sparse=json.loads(sparsepath.read_text());frequencies={}
    for procedure,data in sparse.items():
        count=Counter()
        assert len(data["folds"])==7
        for fold in data["folds"]:
            person=fold["held_person"]
            ordered=sorted(names,key=lambda f:(-round(abs(loo[person,f]["delta"]),12),f))
            assert fold["features"]==ordered[:fold["k"]],(procedure,person,fold["features"],ordered[:fold["k"]])
            assert person not in fold["model"]["training_people"]
            assert set(fold["model"]["training_people"])==set(people)-{person}
            count.update(fold["features"]);checks["existing_sparse_training_only_selections"]+=1
        frequencies[procedure]=count
    uni=read(statsdir/"single_feature_lopo_predictions.csv")
    byfeature=defaultdict(list)
    for r in uni:
        if r["feature"] in names:byfeature[r["feature"]].append(r)
    saved=read(HERE/"feature_ranking.csv");jrows=json.loads((HERE/"feature_ranking.json").read_text())
    assert len(saved)==len(jrows)==18 and {r["feature"] for r in saved}==set(names)
    assert [r["feature"] for r in saved]==sorted(names,key=lambda f:(-round(abs(effects[f]),12),f))
    for row,jrow in zip(saved,jrows):
        feature=row["feature"];stats=oldstats[feature]
        delta,higher,lower,ties,pairs=effect(values[feature],truth)
        assert int(row["rank"])==ranks[feature]
        for field,expected in [("delta",delta),("observed_rank_separation_0_to_100",100*abs(delta)),("full1487_rank_separation_0_to_100",100*abs(full_effect[feature])),("full1487_signed_delta",full_effect[feature])]:equal(row[field],expected,feature+field)
        for field,expected in [("assisted_higher_pairs",higher),("assisted_lower_pairs",lower),("tied_pairs",ties),("pairs",pairs)]:assert int(row[field])==expected
        equal(delta,float(stats["rank_biserial"]),"old signed effect")
        own=[loo[p,feature] for p in people]
        for field,expected in [("loo_score_min",100*min(abs(r["delta"]) for r in own)),("loo_score_max",100*max(abs(r["delta"]) for r in own)),("loo_best_rank",min(r["rank"] for r in own)),("loo_worst_rank",max(r["rank"] for r in own))]:equal(row[field],expected,field)
        assert int(row["top3_selected_training_folds"])==frequencies["fixed_k3_C1"][feature]
        assert int(row["nested_selected_training_folds"])==frequencies["nested_k_C"][feature]
        predictions=byfeature[feature];assert len(predictions)==7 and {r["held_person"] for r in predictions}==set(people)
        yy=[int(r["target"]) for r in predictions];pp=[float(r["probability"]) for r in predictions]
        assert all(t==target[r["held_person"]] for t,r in zip(yy,predictions))
        correct=sum((p>=.5)==bool(t) for t,p in zip(yy,pp));tp=sum(p>=.5 and t==1 for t,p in zip(yy,pp));tn=sum(p<.5 and t==0 for t,p in zip(yy,pp))
        brier=statistics.mean((p-t)**2 for t,p in zip(yy,pp))
        a=[p for p,t in zip(pp,yy) if t==1];u=[p for p,t in zip(pp,yy) if t==0]
        auc=statistics.mean(1. if v>w else .5 if v==w else 0. for v in a for w in u)
        for field,expected in [("lopo_correct_people",correct),("lopo_n",7),("lopo_brier",brier),("lopo_auc",auc),("lopo_assisted_found",tp),("lopo_unassisted_correct",tn)]:equal(row[field],expected,field)
        for field,old in [("mean_difference_p","exact_p"),("original63_family_bh_q","bh_q"),("source_window_coverage","window_coverage"),("minimum_person_window_coverage","participant_min_coverage")]:equal(row[field],float(stats[old]),field)
        coverage=sum(number(r[feature]) is not None for r in source_rows)/1410
        minimum=min(sum(number(r[feature]) is not None for r in source_rows if r["participant_id"]==p)/sum(r["participant_id"]==p for r in source_rows) for p in people)
        equal(row["source_window_coverage"],coverage,"source coverage")
        equal(row["minimum_person_window_coverage"],minimum,"minimum person coverage")
        for key,value in jrow.items():
            if isinstance(value,(int,float)):equal(row[key],value,"JSON CSV agreement")
            else:assert row[key]==str(value)
        checks["complete_ranking_rows"]+=1
    assert len([r for r in oldstats.values() if r["status"]=="tested"])==63
    assert all(float(r["original63_family_bh_q"])==1. for r in saved)
    assert sorted(policy["not_entering_any_training_top3"])==sorted(f for f in names if frequencies["fixed_k3_C1"][f]==0)
    assert policy["code_sha256"]==hashlib.sha256((HERE/"rank_features.py").read_bytes()).hexdigest()
    for path,digest in policy["source_hashes"].items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest
    report=dict(status="passed",no_new_models_or_association_tests=True,independent_people=7,assisted=3,unassisted=4,
                checked_counts=dict(checks),all18_signed_effects_and100abs_scores_competition_ties_verified=True,
                source_selected1410_means_and_full1487_effects_verified=True,all126_leave_one_effects_ranks_ties_verified=True,
                existing_training_only_fixed123_and_nested_selection_lists_verified=True,
                existing_univariate126_predictions_metrics_verified=True,coverage_and_original63_family_p_fields_preserved=True,
                source_code_and_policy_hashes_current=True,maximum_absolute_error=maxerror,
                top3_frequencies=dict(frequencies["fixed_k3_C1"]),nested_frequencies=dict(frequencies["nested_k_C"]),
                original63_family_BH_all18_equal1=True,
                interpretation="Marginal raw-value rank ordering, not unique predictive importance;12A-U pairs reuse7people; tied ranks and lexical model tie-breaking are explicit; LOO is descriptive sensitivity, not confidence intervals")
    (HERE/"independent_ranking_audit.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))

if __name__=="__main__":main()
