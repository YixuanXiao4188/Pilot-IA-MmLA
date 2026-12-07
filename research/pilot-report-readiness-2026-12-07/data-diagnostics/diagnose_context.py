"""Predefined descriptive context checks; no hypothesis/model winner search."""
import csv
import hashlib
import json
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.stats import spearmanr

ROOT=Path(__file__).resolve().parents[3]
OUT=Path(__file__).resolve().parent
BASE=ROOT/'.local-data/results/cohort-seven-person-features-2026-12-07'
SOURCE=BASE/'all_source_features.csv'
META=ROOT/'.local-data/analysis/direct-feature-assistance-2026-12-07/run.json'
FEATURES=[
 'research_visual.model_gaze_pitch_mean_deg',
 'research_visual.head_pitch_mean_deg',
 'research_visual.model_gaze_yaw_mean_deg',
 'research_visual.head_yaw_mean_deg',
 'research_visual.model_gaze_speed_mean_deg_s',
 'research_visual.head_speed_mean_deg_s',
 'research_visual.relative_gaze_excursion_occupancy',
 'research_visual.relative_gaze_excursion_during_nonvad_fraction',
 'research_visual.relative_gaze_excursion_during_vad_fraction',
 'research_speech.silent_pause_fraction',
 'research_speech.conditional_phrase_candidate_count',
 'research_speech.recognized_tokens_per_speech_second',
]
POLICY='''Descriptive context diagnostics fixed before calculating these contrasts.
Use selected interview windows; preserve all reading and practice reference
windows. First average observed windows within each recording, then recordings
within participant/role or task. Only people are independent comparison units.
Check model gaze/head pitch/yaw, motion, gaze-VAD occupancy, pauses, conditional
candidates and token speed across roles and four fixed task families. Compute
same-person interview-minus-reading task contrasts and five prespecified
participant-level Spearman/Pearson relationships. No p-values, no winner
selection, no new classifiers, no causal adjustment. Reading is a final task,
not randomized or a pretreatment/no-assistance baseline; practice is condition-
specific. Camera stability and actual tool cessation remain unverified.
Never subtract head angles from gaze angles to invent eye-in-head geometry.
'''

def csvout(name,rows):
 with (OUT/name).open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
  w.writeheader();w.writerows(rows)

def number(v):
 if v=='':return None
 return float(v)

def mean(v):
 v=[x for x in v if x is not None and np.isfinite(x)]
 return float(np.mean(v)) if v else None

def group(rows,key='value'):
 a=[r[key] for r in rows if r['target']==1 and r[key] is not None]
 u=[r[key] for r in rows if r['target']==0 and r[key] is not None]
 aa,uu=mean(a),mean(u)
 return dict(n_assisted=len(a),n_unassisted=len(u),assisted_mean=aa,unassisted_mean=uu,
             difference=aa-uu if aa is not None and uu is not None else None)

def main():
 (OUT/'POLICY.md').write_text(POLICY)
 meta=json.loads(META.read_text()); people=meta['participants']
 targets={p['participant_id']:p['target'] for p in people};aliases={p['participant_id']:p['alias'] for p in people}
 with SOURCE.open() as f:raw=list(csv.DictReader(f))
 rows=[r for r in raw if r['role'] in {'interview','practice','reading'} and
       (r['role']!='interview' or r['analysis_selected']=='True')]
 clips=defaultdict(list)
 for r in rows:clips[(r['participant_id'],r['response_id'],r['role'],r['question_id'])].append(r)
 recording=[]
 for (p,c,role,q),rs in sorted(clips.items()):
  for feature in FEATURES:
   v=[number(r[feature]) for r in rs];obs=[x for x in v if x is not None]
   recording.append(dict(participant_id=p,alias=aliases[p],target=targets[p],response_id=c,
                         role=role,question_id=q,task=q.split('-')[0] if role=='interview' else role,
                         feature=feature,value=mean(obs),observed_windows=len(obs),total_windows=len(rs)))
 role_rows=[];task_rows=[]
 for p in targets:
  for role in ('interview','reading','practice'):
   for feature in FEATURES:
    own=[r for r in recording if r['participant_id']==p and r['role']==role and r['feature']==feature]
    role_rows.append(dict(participant_id=p,alias=aliases[p],target=targets[p],role=role,feature=feature,
                          value=mean([r['value'] for r in own]),observed_recordings=sum(r['value'] is not None for r in own),
                          observed_windows=sum(r['observed_windows'] for r in own),total_windows=sum(r['total_windows'] for r in own)))
  for task in ('case','fermi','logic','behavioral'):
   for feature in FEATURES:
    own=[r for r in recording if r['participant_id']==p and r['task']==task and r['feature']==feature]
    task_rows.append(dict(participant_id=p,alias=aliases[p],target=targets[p],task=task,feature=feature,
                          value=mean([r['value'] for r in own]),observed_recordings=sum(r['value'] is not None for r in own),
                          observed_windows=sum(r['observed_windows'] for r in own)))
 groups=[]
 for role in ('interview','reading','practice'):
  for feature in FEATURES:groups.append(dict(role=role,feature=feature,**group([r for r in role_rows if r['role']==role and r['feature']==feature])))
 taskgroups=[]
 for task in ('case','fermi','logic','behavioral'):
  for feature in FEATURES:taskgroups.append(dict(task=task,feature=feature,**group([r for r in task_rows if r['task']==task and r['feature']==feature])))
 lookup={(r['participant_id'],r['role'],r['feature']):r['value'] for r in role_rows}
 contrast=[]
 for p in targets:
  for feature in FEATURES:
   x,y=lookup[p,'interview',feature],lookup[p,'reading',feature]
   contrast.append(dict(participant_id=p,alias=aliases[p],target=targets[p],feature=feature,
                        interview=x,reading=y,value=x-y if x is not None and y is not None else None))
 contrastgroups=[dict(feature=f,**group([r for r in contrast if r['feature']==f])) for f in FEATURES]
 pairs=[(FEATURES[0],FEATURES[1]),(FEATURES[4],FEATURES[5]),(FEATURES[0],FEATURES[6]),
        (FEATURES[7],FEATURES[9]),(FEATURES[9],FEATURES[11])]
 relationships=[]
 for role in ('interview','reading','practice'):
  for left,right in pairs:
   vv=[(lookup[p,role,left],lookup[p,role,right]) for p in targets]
   vv=[(a,b) for a,b in vv if a is not None and b is not None]
   x,y=zip(*vv) if vv else ([],[])
   can=len(x)>=3 and np.ptp(x)>0 and np.ptp(y)>0
   relationships.append(dict(role=role,left=left,right=right,n_people=len(vv),
                             pearson=float(np.corrcoef(x,y)[0,1]) if can else None,
                             spearman=float(spearmanr(x,y).statistic) if can else None,
                             interpretation='Descriptive only; repeated tasks do not add independent participants'))
 # Independent consistency check against the already-sealed seven-person means.
 with (ROOT/'deliverables/direct-feature-assistance-2026-12-07/feature_associations.csv').open(encoding='utf-8-sig') as f:
  old={r['feature']:r for r in csv.DictReader(f)}
 for r in groups:
  if r['role']=='interview':
   assert abs(r['assisted_mean']-float(old[r['feature']]['assisted_mean']))<1e-10
   assert abs(r['unassisted_mean']-float(old[r['feature']]['unassisted_mean']))<1e-10
 for name,rr in [('recording_values.csv',recording),('role_participant_values.csv',role_rows),
                 ('role_group_contrasts.csv',groups),('task_participant_values.csv',task_rows),
                 ('task_group_contrasts.csv',taskgroups),('interview_minus_reading_participants.csv',contrast),
                 ('interview_minus_reading_group_contrasts.csv',contrastgroups),('feature_relationships.csv',relationships)]:csvout(name,rr)
 info=dict(status='complete',exploratory=True,p_values_computed=False,
           source_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [SOURCE,META]},
           code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
           rows_by_role={role:sum(r['role']==role for r in rows) for role in ('interview','reading','practice')},
           consistency_with_original_interview_means='all12featuresbothgroupsmatchedwithin1e-10',
           gaze_role_results=[r for r in groups if r['feature']==FEATURES[0]],
           gaze_task_contrast=contrastgroups[0],relationships=relationships)
 (OUT/'results.json').write_text(json.dumps(info,indent=2,allow_nan=False))
 print(json.dumps(info,indent=2))

if __name__=='__main__':main()
