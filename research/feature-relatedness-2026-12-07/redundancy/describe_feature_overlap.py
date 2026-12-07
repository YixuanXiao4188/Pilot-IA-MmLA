"""Descriptive dependence of fixed18 features; no condition labels or models.

Reproduce: python3 describe_feature_overlap.py [--repo PATH]
Source: frozen selected1410-window equal-recording participant summaries.
"""
import argparse
import csv
import hashlib
import itertools
import json
import math
import statistics
from pathlib import Path


def read(path):
    with path.open(encoding="utf-8-sig",newline="") as stream:return list(csv.DictReader(stream))


def ranks(values):
    order=sorted(range(len(values)),key=lambda i:values[i]);out=[None]*len(values);a=0
    while a<len(values):
        b=a+1
        while b<len(values) and values[order[b]]==values[order[a]]:b+=1
        rank=(a+1+b)/2
        for j in range(a,b):out[order[j]]=rank
        a=b
    return out


def pearson(x,y):
    if len(x)<3 or len(set(x))<2 or len(set(y))<2:return None
    mx,my=statistics.mean(x),statistics.mean(y)
    return sum((a-mx)*(b-my) for a,b in zip(x,y))/math.sqrt(sum((a-mx)**2 for a in x)*sum((b-my)**2 for b in y))


def write_csv(path,rows):
    rows=list(rows)
    with path.open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)


def run(repo,out):
    source=repo/".local-data/analysis/direct-feature-assistance-2026-12-07/participant_feature_values.csv"
    policy=repo/".local-data/models/cohort-seven-person-2026-12-07/stage1_feature_policy.json"
    names=json.loads(policy.read_text())["names"]
    assert len(names)==18 and len(set(names))==18
    input_rows=[r for r in read(source) if r["feature"] in names]
    people=sorted({r["participant_id"] for r in input_rows})
    assert len(people)==7 and len(input_rows)==126
    mapping={(r["participant_id"],r["feature"]):float(r["value"]) if r["value"] else None for r in input_rows}
    assert len(mapping)==126 and all(v is not None and math.isfinite(v) for v in mapping.values())
    pairs=[]
    for left,right in itertools.combinations(names,2):
        x=[mapping[p,left] for p in people];y=[mapping[p,right] for p in people]
        rho=pearson(ranks(x),ranks(y));linear=pearson(x,y)
        leave_one=[]
        for held in range(7):
            xx=[v for i,v in enumerate(x) if i!=held];yy=[v for i,v in enumerate(y) if i!=held]
            leave_one.append(pearson(ranks(xx),ranks(yy)))
        available=[v for v in leave_one if v is not None]
        pairs.append(dict(left=left,right=right,n_people=7,spearman=rho,absolute_spearman=abs(rho) if rho is not None else None,
                          pearson=linear,leave_one_spearman_min=min(available) if available else None,
                          leave_one_spearman_max=max(available) if available else None,
                          unique_left=len(set(x)),unique_right=len(set(y)),
                          interpretation="Descriptive association of person summaries; not conditional importance or validated interchangeability"))
    pairs.sort(key=lambda r:(r["absolute_spearman"] is None,-round(r["absolute_spearman"] or 0.,12),r["left"],r["right"]))
    out.mkdir(parents=True,exist_ok=True)
    write_csv(out/"all_153_feature_pairs.csv",pairs)
    lookup={frozenset([r["left"],r["right"]]):r for r in pairs}
    write_csv(out/"spearman_matrix.csv",({"feature":left,**{right:1. if left==right else lookup[frozenset([left,right])]["spearman"] for right in names}} for left in names))
    write_csv(out/"selected_person_feature_matrix.csv",({"participant_id":p,**{f:mapping[p,f] for f in names}} for p in people))
    examples=[("research_speech.silent_pause_count","research_speech.silent_pause_rate_per_valid_minute"),
              ("research_visual.relative_gaze_excursion_count","research_visual.relative_gaze_return_count"),
              ("research_visual.head_speed_mean_deg_s","research_visual.model_gaze_speed_mean_deg_s")]
    summary=dict(status="complete_descriptive_only",source_scope="1410automatically selected interview response windows; equal observed windows per recording, then equal observed recordings per person",
                 independent_people=7,features=18,feature_pairs=153,all_126_participant_cells_observed=True,
                 condition_labels_used=False,p_values_computed=False,new_models_fitted=False,
                 method="Spearman using average ranks for ties; Pearson supplementary; seven leave-one-person-out correlations describe internal sensitivity only",
                 absolute_spearman_at_least_point9=sum(r["absolute_spearman"] is not None and r["absolute_spearman"]>=.9-1e-12 for r in pairs),
                 top_12_pairs=pairs[:12],prespecified_examples=[lookup[frozenset(pair)] for pair in examples],
                 source_hashes={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in [source,policy,Path(__file__)]},
                 limits=["153pairs are not153independent experiments; they reuse the same seven people and correlated features.",
                         "High marginal correlation is candidate redundancy, not proof that either field is dispensable in every task/model.",
                         "Low pairwise correlation does not prove independent information; nonlinear/conditional dependence can remain.",
                         "Person-level mean correlation need not equal within-person temporal dependence.",
                         "Feature-feature overlap is distinct from target association, conditional predictive importance and measurement validity.",
                         "No pair or feature was chosen using condition targets; no new predictor subset is validated here."])
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo",type=Path,default=Path(__file__).resolve().parents[3])
    args=parser.parse_args()
    run(args.repo.resolve(),Path(__file__).resolve().parent)
