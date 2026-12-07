"""Independent arithmetic audit, using stdlib ranks/correlations and raw CSV."""
import csv
import hashlib
import json
import math
import statistics
from collections import Counter,defaultdict
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
FEATURES=["research_visual.model_gaze_pitch_mean_deg","research_visual.head_pitch_mean_deg",
"research_visual.model_gaze_yaw_mean_deg","research_visual.head_yaw_mean_deg",
"research_visual.model_gaze_speed_mean_deg_s","research_visual.head_speed_mean_deg_s",
"research_visual.relative_gaze_excursion_occupancy","research_visual.relative_gaze_excursion_during_nonvad_fraction",
"research_visual.relative_gaze_excursion_during_vad_fraction","research_speech.silent_pause_fraction",
"research_speech.conditional_phrase_candidate_count","research_speech.recognized_tokens_per_speech_second"]

def read(path):
    with path.open(encoding="utf-8-sig",newline="") as stream:return list(csv.DictReader(stream))
def value(x):
    if x is None or x=="":return None
    y=float(x)
    return y if math.isfinite(y) else None
def mean(xs):
    xs=[x for x in xs if x is not None]
    return statistics.mean(xs) if xs else None
def pearson(x,y):
    if len(x)<3 or len(set(x))<2 or len(set(y))<2:return None
    a,b=statistics.mean(x),statistics.mean(y)
    return sum((u-a)*(v-b) for u,v in zip(x,y))/math.sqrt(sum((u-a)**2 for u in x)*sum((v-b)**2 for v in y))
def ranks(xs):
    ordered=sorted(range(len(xs)),key=lambda i:xs[i]);result=[None]*len(xs);start=0
    while start<len(xs):
        end=start+1
        while end<len(xs) and xs[ordered[end]]==xs[ordered[start]]:end+=1
        rank=(start+1+end)/2
        for j in range(start,end):result[ordered[j]]=rank
        start=end
    return result

def main():
    source=ROOT/".local-data/results/cohort-seven-person-features-2026-12-07/all_source_features.csv"
    meta=ROOT/".local-data/analysis/direct-feature-assistance-2026-12-07/run.json"
    metadata=json.loads(meta.read_text())["participants"]
    truth={r["participant_id"]:r["target"] for r in metadata}
    aliases={r["participant_id"]:r["alias"] for r in metadata}
    raw=read(source)
    rows=[r for r in raw if r["role"] in {"interview","reading","practice"} and
          (r["role"]!="interview" or r["analysis_selected"]=="True")]
    counts=Counter(r["role"] for r in rows)
    assert counts=={"interview":1410,"reading":87,"practice":34}
    clips=defaultdict(list)
    for r in rows:clips[r["participant_id"],r["response_id"],r["role"],r["question_id"]].append(r)
    recording={}
    for key,windows in clips.items():
        for f in FEATURES:
            xs=[value(w[f]) for w in windows]
            recording[*key,f]={"value":mean(xs),"observed_windows":sum(x is not None for x in xs),"total_windows":len(xs)}
    max_error=0.;checked=Counter()
    def equal(a,b,where):
        nonlocal max_error
        if a is None or b is None:
            assert a is b,(where,a,b)
        else:
            error=abs(a-b);assert error<1e-10,(where,a,b,error)
            max_error=max(max_error,error)
    saved_recording=read(HERE/"recording_values.csv")
    assert len(saved_recording)==len(recording)
    assert len({(r["participant_id"],r["response_id"],r["role"],r["question_id"],r["feature"]) for r in saved_recording})==len(recording)
    for r in saved_recording:
        key=(r["participant_id"],r["response_id"],r["role"],r["question_id"],r["feature"])
        expected=recording[key]
        equal(expected["value"],value(r["value"]),key)
        assert expected["observed_windows"]==int(r["observed_windows"])
        assert expected["total_windows"]==int(r["total_windows"])
        assert truth[key[0]]==int(r["target"])
        checked["recording_feature_rows"]+=1
    rolemeans={};taskmeans={}
    for person in truth:
        for f in FEATURES:
            for role in ("interview","reading","practice"):
                own=[v for (p,c,rr,q,ff),v in recording.items() if p==person and rr==role and ff==f]
                rolemeans[person,role,f]={"value":mean([v["value"] for v in own]),
                    "observed_recordings":sum(v["value"] is not None for v in own),
                    "observed_windows":sum(v["observed_windows"] for v in own),"total_windows":sum(v["total_windows"] for v in own)}
            for task in ("case","fermi","logic","behavioral"):
                own=[v for (p,c,rr,q,ff),v in recording.items() if p==person and rr=="interview" and q.split("-")[0]==task and ff==f]
                taskmeans[person,task,f]={"value":mean([v["value"] for v in own]),
                    "observed_recordings":sum(v["value"] is not None for v in own),"observed_windows":sum(v["observed_windows"] for v in own)}
    for filename,mapping,kind in [("role_participant_values.csv",rolemeans,"role"),("task_participant_values.csv",taskmeans,"task")]:
        actual=read(HERE/filename);assert len(actual)==len(mapping)
        assert {(r["participant_id"],r[kind],r["feature"]) for r in actual}==set(mapping)
        for r in actual:
            key=r["participant_id"],r[kind],r["feature"];expected=mapping[key]
            equal(expected["value"],value(r["value"]),key)
            for field in expected:
                if field!="value":assert int(r[field])==expected[field]
            checked[kind+"_participant_rows"]+=1
    def group(entries):
        a=[v for p,v in entries if truth[p]==1 and v is not None]
        u=[v for p,v in entries if truth[p]==0 and v is not None]
        am,um=mean(a),mean(u)
        return dict(n_assisted=len(a),n_unassisted=len(u),assisted_mean=am,unassisted_mean=um,difference=am-um if am is not None and um is not None else None)
    def check_group(actual,expected,where):
        for key,v in expected.items():
            if key.startswith("n_"):assert int(actual[key])==v,(where,key)
            else:equal(value(actual[key]),v,(where,key))
    for filename,mapping,kind in [("role_group_contrasts.csv",rolemeans,"role"),("task_group_contrasts.csv",taskmeans,"task")]:
        actual=read(HERE/filename)
        expected_keys={(context,f) for _,context,f in mapping}
        assert len(actual)==len(expected_keys) and {(r[kind],r["feature"]) for r in actual}==expected_keys
        for r in actual:
            expected=group([(p,mapping[p,r[kind],r["feature"]]["value"]) for p in truth])
            check_group(r,expected,(filename,r[kind],r["feature"]))
            checked[kind+"_group_rows"]+=1
    differences={}
    for person in truth:
        for f in FEATURES:
            a,b=rolemeans[person,"interview",f]["value"],rolemeans[person,"reading",f]["value"]
            differences[person,f]=a-b if a is not None and b is not None else None
    for r in read(HERE/"interview_minus_reading_participants.csv"):
        p,f=r["participant_id"],r["feature"]
        equal(value(r["interview"]),rolemeans[p,"interview",f]["value"],(p,f,"interview"))
        equal(value(r["reading"]),rolemeans[p,"reading",f]["value"],(p,f,"reading"))
        equal(value(r["value"]),differences[p,f],(p,f,"difference"));checked["paired_participant_rows"]+=1
    for r in read(HERE/"interview_minus_reading_group_contrasts.csv"):
        check_group(r,group([(p,differences[p,r["feature"]]) for p in truth]),r["feature"])
        checked["paired_group_rows"]+=1
    relationships=read(HERE/"feature_relationships.csv")
    assert len(relationships)==15
    correlation_support=[]
    for r in relationships:
        pairs=[(rolemeans[p,r["role"],r["left"]]["value"],rolemeans[p,r["role"],r["right"]]["value"]) for p in truth]
        pairs=[(a,b) for a,b in pairs if a is not None and b is not None]
        x,y=zip(*pairs) if pairs else ([],[])
        assert len(pairs)==int(r["n_people"])
        equal(value(r["pearson"]),pearson(x,y),(r["role"],r["left"],"Pearson"))
        equal(value(r["spearman"]),pearson(ranks(x),ranks(y)),(r["role"],r["left"],"Spearman"))
        correlation_support.append({"role":r["role"],"left":r["left"],"right":r["right"],"n_people":len(pairs)})
        checked["descriptive_relationships"]+=1
    gaze=FEATURES[0]
    gaze_role={role:group([(p,rolemeans[p,role,gaze]["value"]) for p in truth]) for role in ["interview","reading","practice"]}
    gaze_paired=group([(p,differences[p,gaze]) for p in truth])
    equal(gaze_role["interview"]["difference"]-gaze_role["reading"]["difference"],gaze_paired["difference"],"gaze identity")
    p05=next(p for p,a in aliases.items() if a=="P05")
    gaze_without_p05=group([(p,differences[p,gaze]) for p in truth if p!=p05])
    assert gaze_without_p05["difference"]<0 and gaze_paired["difference"]>0
    assert (gaze_role["practice"]["n_assisted"],gaze_role["practice"]["n_unassisted"])==(2,4)
    # Recompute task-normalized rates from counts/denominators, not saved rates.
    normalized=HERE/"task_token_normalized_participants.csv"
    rate_source=ROOT/"deliverables/direct-feature-assistance-2026-12-07/native_token_normalization/recording_rates.csv"
    rates=defaultdict(list);rate_clip_rows=0
    for r in read(rate_source):
        assert (r["assigned_condition"]=="assisted")==bool(truth[r["participant_id"]])
        n,d=value(r["candidate_count_sum"]),value(r["recognized_token_sum"])
        expected=100*n/d if n is not None and d is not None and d>0 else None
        equal(value(r["candidates_per_100_recognized_tokens"]),expected,(r["response_id"],r["feature"],"native rate"))
        if expected is not None:rates[r["feature"],r["participant_id"],r["assigned_condition"],r["question_id"].split("-")[0]].append(expected)
        rate_clip_rows+=1
    normalized_rows=read(normalized);assert len(normalized_rows)==len(rates)
    for r in normalized_rows:
        key=r["feature"],r["participant_id"],r["assigned_condition"],r["task"]
        assert len(rates[key])==int(r["recordings"])
        equal(mean(rates[key]),value(r["value_per100tokens"]),key)
        checked["task_token_normalized_rows"]+=1
    info=json.loads((HERE/"results.json").read_text())
    assert info["status"]=="complete" and info["exploratory"] is True and info["p_values_computed"] is False
    assert info["rows_by_role"]==dict(counts)
    assert info["code_sha256"]==hashlib.sha256((HERE/"diagnose_context.py").read_bytes()).hexdigest()
    for path,digest in info["source_hashes"].items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest
    for r in info["gaze_role_results"]:check_group(r,gaze_role[r["role"]],("results.json",r["role"]))
    check_group(info["gaze_task_contrast"],gaze_paired,"results.json paired gaze")
    assert len(info["relationships"])==len(relationships)
    for r,saved in zip(info["relationships"],relationships):
        assert (r["role"],r["left"],r["right"],r["n_people"])==(saved["role"],saved["left"],saved["right"],int(saved["n_people"]))
        for field in ("pearson","spearman"):equal(r[field],value(saved[field]),("results.json",field))
    result=dict(status="passed",scope="Independent stdlib recomputation from canonical selected source CSV and old native-token recording counts; no classifiers or p-values",
        source_hashes={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in [source,meta,rate_source]},
        rows_by_role=dict(counts),unique_recordings_by_role={role:len({(p,c) for p,c,rr,q in clips if rr==role}) for role in counts},
        checked_counts=dict(checked),all_12_role_and_task_features_checked=True,results_json_and_source_code_hashes_consistent=True,max_absolute_numeric_error=max_error,
        gaze_role_results=gaze_role,gaze_interview_minus_reading=gaze_paired,
        paired_gaze_change_by_person=[{"alias":aliases[p],"target":truth[p],"change":differences[p,gaze]} for p in truth],
        paired_gaze_change_P05=differences[p05,gaze],gaze_paired_difference_omitting_P05=gaze_without_p05,
        practice_gaze_support_note="Only2assisted+4unassisted finite participants; not all7",relationship_sample_sizes=correlation_support,
        native_token_recording_rows_recomputed=rate_clip_rows,
        interpretation_limits=["Pearson/Spearman are descriptive with n<=7, not significance tests or causal geometry evidence.","Reading occurs in a different task/time context and is not a randomized pretreatment baseline.","No subtraction of gaze and head angle to infer eye-in-head motion.","P05 leave-one-out sign reversal shows instability of the paired group shift; it does not justify removing P05."])
    (HERE/"independent_context_audit.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))

if __name__=="__main__":main()
