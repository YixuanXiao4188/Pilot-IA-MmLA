"""Bounded, exploratory original-report profiles; no production/model imports."""
import csv,hashlib,itertools,json,math,statistics,zipfile
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import false_discovery_control
from sklearn.linear_model import LogisticRegression

ROOT=Path('/Users/yixuanxiao/Downloads/Pilot-IA-MmLA-main');OUT=Path(__file__).resolve().parent
MODES=('taking-in','remembering','working-out','wording','following','mixed')
PROTOCOL=ROOT/'research/pilot-report-readiness-2026-12-07/ia-design/protocol-evidence.json'

def union(intervals):
 ans=[]
 for lo,hi in sorted(intervals):
  if hi<=lo:continue
  if ans and lo<=ans[-1][1]:ans[-1][1]=max(ans[-1][1],hi)
  else:ans.append([lo,hi])
 return ans

def duration(intervals):return math.fsum(b-a for a,b in union(intervals))
def writecsv(name,rows):
 cols=list(dict.fromkeys(k for r in rows for k in r))
 with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(rows)

def effect(vals,y):
 a=[v for v,t in zip(vals,y) if t];u=[v for v,t in zip(vals,y) if not t]
 delta=statistics.mean(a)-statistics.mean(u);rbc=statistics.mean((aa>uu)-(aa<uu) for aa in a for uu in u)
 null=[]
 for inds in itertools.combinations(range(len(vals)),len(a)):
  s=set(inds);null.append(abs(statistics.mean(v for i,v in enumerate(vals) if i in s)-statistics.mean(v for i,v in enumerate(vals) if i not in s)))
 extreme=sum(v>=abs(delta)-1e-12*max(1,abs(delta)) for v in null)
 return {'assisted_mean':statistics.mean(a),'unassisted_mean':statistics.mean(u),'mean_difference':delta,'rank_biserial':rbc,'exact_absmean_p':extreme/len(null),'extreme_assignments':extreme,'permutations':len(null),'n_assisted':len(a),'n_unassisted':len(u),'assisted_median':statistics.median(a),'unassisted_median':statistics.median(u)}

def metrics(y,p):
 y=np.array(y);p=np.array(p);h=p>=.5;pa=p[y==1];pu=p[y==0];q=np.clip(p,1e-15,1-1e-15)
 return {'people':len(y),'correct':int(sum(h==y)),'accuracy':float(np.mean(h==y)),'assisted_found':int(sum(h&(y==1))),'assisted_total':int(sum(y==1)),'unassisted_correct':int(sum(~h&(y==0))),'unassisted_total':int(sum(y==0)),'balanced_accuracy':float((np.mean(h[y==1])+np.mean(~h[y==0]))/2),'brier':float(np.mean((p-y)**2)),'cross_entropy':float(-np.mean(y*np.log(q)+(1-y)*np.log(1-q))),'auc':float(np.mean((pa[:,None]>pu[None,:])+.5*(pa[:,None]==pu[None,:])))}

metadata=json.loads(PROTOCOL.read_text());people=[p['participant_id'] for p in metadata['participants']];aliases={p['participant_id']:p['alias'] for p in metadata['participants']};targets={p['participant_id']:int(p['assignment']=='assisted') for p in metadata['participants']}
recordings=[];source_checks=[];clamped=0
for p in metadata['participants']:
 with zipfile.ZipFile(p['archive']) as z:
  raw=z.read(p['session_member']);assert hashlib.sha256(raw).hexdigest()==p['session_sha256'];session=json.loads(raw)
  source_checks.append({k:p[k] for k in ['alias','archive','session_member','session_sha256']})
  assert session['assignment']['source']=='researcherAssigned'
  for r in session['responses']:
   if r['role']!='interview':continue
   assert r['duration']>0
   mode_iv={m:[] for m in MODES};custom=[];uncertain=[]
   for a in r['annotations']:
    assert all(isinstance(a[k],(int,float)) and math.isfinite(a[k]) for k in ['start','end'])
    lo=max(0.,a['start']);hi=min(r['duration'],a['end']);clamped+=int(lo!=a['start'] or hi!=a['end'])
    if hi<=lo:continue
    if a['isUncertain']:uncertain.append((lo,hi))
    elif a['labelID'] in MODES:mode_iv[a['labelID']].append((lo,hi))
    else:custom.append((lo,hi))
   core=[v for ii in mode_iv.values() for v in ii];core_s=duration(core);sub_s=duration(core+custom);any_s=duration(core+custom+uncertain)
   numer={m:duration(ii) for m,ii in mode_iv.items()}
   rec={'participant_id':p['participant_id'],'alias':p['alias'],'response_id':r['id'],'question_id':r['questionID'],'assigned_condition':p['assignment'],'session_duration_s':r['duration'],'protocol_union_s':core_s,'custom_only_s':sub_s-core_s,'uncertain_only_s':any_s-sub_s,'unreported_s':max(0.,r['duration']-any_s),'all_substantive_union_s':sub_s,'protocol_coverage':core_s/r['duration'],'usable_protocol_profile':core_s>0,'mode_union_seconds':numer,'mode_shares':{m:numer[m]/core_s if core_s>0 else None for m in MODES},'overlap_excess_s':sum(numer.values())-core_s}
   recordings.append(rec)
assert len(recordings)==84
participant=[];long=[];sens={};usableq={}
for p in people:
 own=[r for r in recordings if r['participant_id']==p];used=[r for r in own if r['usable_protocol_profile']];usableq[p]={r['question_id'] for r in used};tot=sum(r['session_duration_s'] for r in own);core=sum(r['protocol_union_s'] for r in own)
 row={'participant_id':p,'alias':aliases[p],'target':targets[p],'recordings_total':len(own),'recordings_with_protocol_exposure':len(used),'session_duration_s':tot,'protocol_union_s':core,'protocol_coverage':core/tot,'custom_only_s':sum(r['custom_only_s'] for r in own),'uncertain_only_s':sum(r['uncertain_only_s'] for r in own),'unreported_s':sum(r['unreported_s'] for r in own)}
 for m in MODES:
  row[m]=statistics.mean(r['mode_shares'][m] for r in used)
  long.append({'alias':aliases[p],'participant_id':p,'mode':m,'target':targets[p],'equal_recording_mean_share':row[m],'known_exposure_weighted_share':sum(r['mode_union_seconds'][m] for r in used)/core,'recordings_with_positive_mode_report':sum(r['mode_union_seconds'][m]>0 for r in used),'recordings_with_protocol_exposure':len(used)})
 participant.append(row)
common=sorted(set.intersection(*(usableq[p] for p in people)));y=[targets[p] for p in people]
assoc=[]
for m in MODES:
 vals=[r[m] for r in participant];s=effect(vals,y)
 weighted=[next(r['known_exposure_weighted_share'] for r in long if r['participant_id']==p and r['mode']==m) for p in people]
 cv=[statistics.mean(r['mode_shares'][m] for r in recordings if r['participant_id']==p and r['question_id'] in common) for p in people]
 s.update(mode=m,weighted_exposure_mean_difference=statistics.mean(v for v,t in zip(weighted,y) if t)-statistics.mean(v for v,t in zip(weighted,y) if not t),common_question_mean_difference=statistics.mean(v for v,t in zip(cv,y) if t)-statistics.mean(v for v,t in zip(cv,y) if not t),participants_with_positive_report=sum(v>0 for v in vals),assisted_with_positive_report=sum(v>0 for v,t in zip(vals,y) if t),unassisted_with_positive_report=sum(v>0 for v,t in zip(vals,y) if not t))
 assoc.append(s)
p=[r['exact_absmean_p'] for r in assoc];bh=false_discovery_control(p,method='bh');by=false_discovery_control(p,method='by')
order=sorted(range(6),key=lambda i:p[i]);h=[None]*6;largest=0
for j,i in enumerate(order):largest=max(largest,(6-j)*p[i]);h[i]=min(1.,largest)
for i,r in enumerate(assoc):r.update(bh_q=float(bh[i]),by_q=float(by[i]),holm_adjusted_p=h[i])
# Fixed six-feature retrospective-report reference: no custom/uncertain feature or denominator, no feature selection.
x=np.array([[r[m] for m in MODES] for r in participant]);yy=np.array(y);folds=[]
for held in range(7):
 keep=np.arange(7)!=held;train=x[keep];ty=yy[keep];mean=train.mean(axis=0);scale=train.std(axis=0);enabled=scale>1e-12;z=(train[:,enabled]-mean[enabled])/scale[enabled]
 model=LogisticRegression(C=1.,penalty='l2',solver='lbfgs',tol=1e-12,max_iter=10000).fit(z,ty)
 prob=float(model.predict_proba(((x[held,enabled]-mean[enabled])/scale[enabled]).reshape(1,-1))[0,1])
 folds.append({'held_alias':aliases[people[held]],'held_person':people[held],'training_people':[p for i,p in enumerate(people) if i!=held],'training_means':mean.tolist(),'training_scales':scale.tolist(),'enabled_features':[m for m,e in zip(MODES,enabled) if e],'coefficients':model.coef_[0].tolist(),'intercept':float(model.intercept_[0]),'target':int(yy[held]),'probability':prob,'prediction':int(prob>=.5),'training_prior':float(ty.mean())})
reference={'role':'Retrospective participant-report reference, not an oracle, automatic pipeline or private-cognition target','features':list(MODES),'method':'Fixed L2 logistic C=1, train-only standardization; one row/person; 7person LOPO; no tuning/selection/custom-label input','metrics':metrics(y,[f['probability'] for f in folds]),'fixed_half_metrics':metrics(y,[.5]*7),'training_prior_metrics':metrics(y,[f['training_prior'] for f in folds]),'folds':folds}
writecsv('recording_mode_profiles.csv',[{**{k:v for k,v in r.items() if k not in ['mode_union_seconds','mode_shares']},**{m+'_seconds':r['mode_union_seconds'][m] for m in MODES},**{m+'_share':r['mode_shares'][m] for m in MODES}} for r in recordings])
writecsv('participant_mode_profiles.csv',participant);writecsv('participant_mode_values_long.csv',long);writecsv('mode_associations.csv',assoc)
writecsv('retrospective_report_reference_predictions.csv',[{k:v for k,v in f.items() if k not in ['training_means','training_scales','coefficients','training_people','enabled_features']} for f in folds])
(OUT/'retrospective_report_reference.json').write_text(json.dumps(reference,indent=2,allow_nan=False))
results={'analysis':'Six conditional participant-REPORTED mode profiles versus assigned condition','exploratory':True,'mode_ids':list(MODES),'people':7,'assisted':3,'unassisted':4,'recordings_total':84,'recordings_with_positive_protocol_union':sum(r['usable_protocol_profile'] for r in recordings),'zero_protocol_recordings':[{k:r[k] for k in ['alias','question_id','session_duration_s']} for r in recordings if not r['usable_protocol_profile']],
 'original_session_clock':True,'clamped_annotation_intervals':clamped,'protocol_union_s':sum(r['protocol_union_s'] for r in recordings),'custom_only_s':sum(r['custom_only_s'] for r in recordings),'uncertain_only_s':sum(r['uncertain_only_s'] for r in recordings),'unreported_s':sum(r['unreported_s'] for r in recordings),'maximum_within_recording_sum_mode_share':max(sum(r['mode_shares'].values()) for r in recordings if r['usable_protocol_profile']),'common_protocol_observed_questions':common,'associations':assoc,'retrospective_report_reference_metrics':reference['metrics'],
 'source_sessions':source_checks,'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'protocol_metadata_sha256':hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
 'rules':['Primary denominator = union of six protocol nonuncertain labels in original recording; custom-only, uncertain-only and wholly unreported times do not enter','Zero denominator recording retained with six nulls; a zero mode share on known protocol time means not reported, not psychological absence','Within recording duration per-mode union / six-mode union; equal usable recording means within person; equal people in groups; sum shares can exceed1 due cross-label overlap','mixed is a separately reported category, not automatically derived simultaneous labels','Primary six exact absolute mean-difference participant permutations share one BH/BY/Holm family; sensitivities descriptive only','All84 raw interview responses considered, including short source; 83 protocol-profile clips are not identical to83 full-5second feature clips','No mode-prediction scores enter this analysis; reference profile denominator differs from old Stage1 all-substantive target denominator'],
 'limitations':['Only7independent people; all comparisons after earlier analyses are exploratory','Original labels are unblinded retrospective participant reports, not independent cognition or actual-use truth','Excluding custom-only exposure prevents explicit custom AI wording entering predictors but changes the conditional population; custom label style can still affect remaining six-mode composition','P05/P07 initially skipped reviews then added reports later; most intervals near10second UI cap; category use heterogeneous','Equal-recording primary weights short recordings like long ones; exposure-weighted and common-question sensitivity provided','No actual tool availability/viewing/uptake timeline; assigned condition is not verified use']}
(OUT/'results.json').write_text(json.dumps(results,indent=2,allow_nan=False))
print(json.dumps({k:v for k,v in results.items() if k in ['people','recordings_total','recordings_with_positive_protocol_union','protocol_union_s','custom_only_s','associations','retrospective_report_reference_metrics']},indent=2))
