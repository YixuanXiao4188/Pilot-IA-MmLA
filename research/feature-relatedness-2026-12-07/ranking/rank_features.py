"""Exploratory marginal feature ranking; no models are fitted or selected here."""
import csv,json,hashlib
from collections import Counter
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
OUT=Path(__file__).resolve().parent
import sys
sys.path.insert(0,str(ROOT))
from analysis.pilot_features.two_stage import FROZEN_STAGE1_FEATURES
from analysis.pilot_features.direct_feature_report import LABELS

def read(p):
 with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def pair_effect(values,targets):
 a=[x for x,y in zip(values,targets) if y==1];u=[x for x,y in zip(values,targets) if y==0]
 comparisons=[(x>z)-(x<z) for x in a for z in u]
 wins=comparisons.count(1);losses=comparisons.count(-1);ties=comparisons.count(0)
 return dict(delta=(wins-losses)/len(comparisons),assisted_higher_pairs=wins,
             assisted_lower_pairs=losses,tied_pairs=ties,pairs=len(comparisons))

def ranks(effects):
 return {name:1+sum(round(abs(v),12)>round(abs(score),12) for v in effects.values()) for name,score in effects.items()}

def main():
 old=ROOT/'deliverables/direct-feature-assistance-2026-12-07'
 source=old/'participant_feature_values.csv';associations=old/'feature_associations.csv'
 sparse=ROOT/'deliverables/sparse-direct-assistance-2026-12-07'
 full_source=ROOT/'.local-data/analysis/direct-feature-assistance-2026-12-07/direct_vs_two_stage/primary_full_matched_1487/participant_rows.json'
 raw=read(source); oldstats={r['feature']:r for r in read(associations)}
 names=list(FROZEN_STAGE1_FEATURES); people=sorted({r['participant_id'] for r in raw})
 targets={r['participant_id']:int(r['target']) for r in raw}
 target=[targets[p] for p in people]
 lookup={(r['participant_id'],r['feature']):float(r['value']) for r in raw if r['value']!=''}
 values={n:[lookup[p,n] for p in people] for n in names}
 effects={n:pair_effect(values[n],target)['delta'] for n in names}; ranking=ranks(effects)
 full_rows=json.loads(full_source.read_text());full_by_id={r['participant_id']:r for r in full_rows}
 full_effects={n:pair_effect([full_by_id[p]['features'][n] for p in people],target)['delta'] for n in names}
 loo=[]
 for held,p in enumerate(people):
  xx={n:[v for i,v in enumerate(values[n]) if i!=held] for n in names}; yy=[y for i,y in enumerate(target) if i!=held]
  ee={n:pair_effect(xx[n],yy)['delta'] for n in names}; rr=ranks(ee)
  for n in names:loo.append(dict(held_person=p,feature=n,training_people='|'.join(x for x in people if x!=p),
                               delta=ee[n],rank=rr[n],tie_count=sum(round(abs(ee[n]),12)==round(abs(v),12) for v in ee.values())))
 fits=json.loads((sparse/'selected_window_sensitivity/full_results.json').read_text())
 top3=Counter(n for f in fits['fixed_k3_C1']['folds'] for n in f['features'])
 nested=Counter(n for f in fits['nested_k_C']['folds'] for n in f['features'])
 # Rebuild the exact lexical tie-breaking selections independently from saved
 # model choices; these are training-only frequencies, not validation claims.
 for f in fits['fixed_k3_C1']['folds']:
  ee={r['feature']:r['delta'] for r in loo if r['held_person']==f['held_person']}
  ordered=sorted(names,key=lambda n:(-round(abs(ee[n]),12),n))
  assert ordered[:3]==f['features']
 rows=[]
 for n in sorted(names,key=lambda n:(-round(abs(effects[n]),12),n)):
  stats=oldstats[n];e=pair_effect(values[n],target)
  assert abs(e['delta']-float(stats['rank_biserial']))<1e-12
  own=[r for r in loo if r['feature']==n]
  correct=round(float(stats['lopo_accuracy'])*7)
  rows.append(dict(rank=ranking[n],feature=n,label=LABELS[n.split('.')[-1]],
                   observed_rank_separation_0_to_100=100*abs(e['delta']),**e,
                   scope='Selected1410responsewindows; equalrecordingparticipantmeans',
                   lopo_correct_people=correct,lopo_n=7,lopo_brier=float(stats['lopo_brier']),
                   lopo_auc=float(stats['lopo_auc']),lopo_assisted_found=int(stats['lopo_tp']),
                   lopo_unassisted_correct=int(stats['lopo_tn']),
                   top3_selected_training_folds=top3[n],nested_selected_training_folds=nested[n],
                   loo_score_min=100*min(abs(r['delta']) for r in own),
                   loo_score_max=100*max(abs(r['delta']) for r in own),
                   loo_best_rank=min(r['rank'] for r in own),loo_worst_rank=max(r['rank'] for r in own),
                   full1487_rank_separation_0_to_100=100*abs(full_effects[n]),
                   full1487_signed_delta=full_effects[n],
                   mean_difference_p=float(stats['exact_p']),original63_family_bh_q=float(stats['bh_q']),
                   source_window_coverage=float(stats['window_coverage']),
                   minimum_person_window_coverage=float(stats['participant_min_coverage'])))
 with (OUT/'feature_ranking.csv').open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 with (OUT/'leave_one_person_ranks.csv').open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,fieldnames=list(loo[0]));w.writeheader();w.writerows(loo)
 display=[{'排序_并列保留':r['rank'],'特征':r['label'],'当前7人排序分离度_非准确率':round(r['observed_rank_separation_0_to_100'],1),
           '单项模型留人答对':f"{r['lopo_correct_people']}/7",'训练6人前3入选次数':f"{r['top3_selected_training_folds']}/7",
           '全片分离度':round(r['full1487_rank_separation_0_to_100'],1),'字段':r['feature']} for r in rows]
 with (OUT/'18项特征相关性排序.csv').open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,fieldnames=list(display[0]));w.writeheader();w.writerows(display)
 (OUT/'feature_ranking.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False))
 summary=dict(exploratory=True,independent_people=7,assisted=3,unassisted=4,
              primary_statistic='100*abs(rank-biserial delta), measuring marginal rank separation in the observed cohort; NOT accuracy, confidence, unique importance or causality',
              pair_units='12crossgrouppairsreuse7people; never12independentparticipants',
              zero_score='No net directional rank ordering in this cohort; not proof of unrelatedness or no nonlinear/conditional utility',
              prediction_statistic='Saved independently trained one-feature person-LOPO C1 predictions, separate from raw feature ordering',
              original_p_values='Exact absolute group-MEAN difference tests, not delta tests; retain original63-feature BH family',
              top3_frequency_ties='Existingfoldsbreakabsdeltatiesbyfieldname; frequencyisinternaldescription,not7independentreplications',
              not_entering_any_training_top3=[n for n in names if top3[n]==0],
              source_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [source,associations,full_source,sparse/'selected_window_sensitivity/full_results.json']},
              code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
 (OUT/'ranking_policy.json').write_text(json.dumps(summary,indent=2))
 lines=['# Original18features: observed relatedness and predictive evidence','',
        'Primaryview: selected1410responsewindows, one equal-recording mean per participant (3assisted/4unassisted). Ranking is descriptive and does not fit a new combined model.','',
        'Separation=100×|rank-biserial delta|.100 means complete raw-value ordering of the two groups in these seven people;0 means equal net higher/lower ordering. This is not classification accuracy or the probability that a feature is real. The12pair comparisons reuse7people.','',
        'Tiedscores share rank. Leave-one-person rank ranges and saved training-only top3 frequencies are in the CSV; lexical tie-breaking affects frequency. All original63-family adjusted mean-difference p-values remain1; p-values are not silently redefined as tests of this ranking.','',
        '| Rank | Feature | Observed separation /100 | Single-feature LOPO correct | Training top3 /7 |','|---:|---|---:|---:|---:|']
 for r in rows:lines.append(f"| {r['rank']} | {r['label']} | {r['observed_rank_separation_0_to_100']:.1f} | {r['lopo_correct_people']}/7 | {r['top3_selected_training_folds']}/7 |")
 lines+=['','A low score does not establish irrelevance. A high score does not establish replicability or an independent contribution to a multivariate model. Some features are redundant; some depend on task/window policy; some may help only through interactions. Use the full-scope and leave-one-person columns to show sensitivity rather than selecting whichever result looks strongest.','']
 (OUT/'README.md').write_text('\n'.join(lines))
 print('\n'.join(lines))

if __name__=='__main__':main()
