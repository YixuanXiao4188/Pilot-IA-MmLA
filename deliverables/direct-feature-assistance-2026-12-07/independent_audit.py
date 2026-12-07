"""Independent verification; never imports the analysis implementation."""
import csv,gzip,hashlib,itertools,json,math,statistics
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import false_discovery_control
from sklearn.linear_model import LogisticRegression

OUT=Path(__file__).resolve().parent
ROOT=Path('/Users/yixuanxiao/Downloads/Pilot-IA-MmLA-main')
run=json.loads((OUT/'run.json').read_text());details=json.loads((OUT/'details.json').read_text())
checks=0;bad=[];maxdiff=defaultdict(float)
def check(ok,context):
 global checks
 checks+=1
 if not ok:bad.append(context)
def compare(a,b,context,group='numeric',tol=1e-9):
 if a is None or b in (None,''):
  check(a is None and b in (None,''),context+': missingness');return
 a,b=float(a),float(b);d=abs(a-b);maxdiff[group]=max(maxdiff[group],d)
 check(d <= tol*max(1.,abs(a),abs(b)),context+f': {a} != {b}')
def finite(v):return type(v) in (int,float) and math.isfinite(v)
def readcsv(name):
 with (OUT/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
files={Path(p).name:Path(p) for p in run['source_files']}
for p,h in run['source_files'].items():check(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,'source SHA '+p)
assign=[x for x in json.loads(files['sources_recordings.json'].read_text()) if x['role']=='interview']
conditions=defaultdict(set)
for a in assign:conditions[a['participant_id']].add(a['assigned_condition'])
check(all(len(v)==1 for v in conditions.values()),'consistent participant assignments')
people=sorted(conditions);y={p:int(conditions[p]=={'assisted'}) for p in people}
check(len(people)==7 and sum(y.values())==3,'7 people with 3 positive')
identity={(x['participant_id'],x['response_id'],x['source_sha256']):x for x in assign}
with gzip.open(files['all_source_windows.jsonl.gz'],'rt') as f:full=[json.loads(t) for t in f]
full=[r for r in full if r['role']=='interview'];selected=[r for r in full if r['analysis_selected']]
check(len(full)==1487 and len(selected)==1410,'correct canonical windows')
features=sorted(json.loads(files['feature_dictionary.json'].read_text())['feature_definitions'])
check(len(features)==79,'79 feature inventory')
seen=set()
for r in full:
 key=(r['participant_id'],r['response_id'],r['source_sha256']);check(key in identity,'canonical source identity')
 check(identity[key]['question_id']==r['question_id'],'canonical source question')
 rk=key+(r['start'],r['end']);check(rk not in seen,'duplicate source window');seen.add(rk)
 check(abs(r['end']-r['start']-5)<1e-6,'5 second grid')
 check(set(r['features'])==set(features),'source feature schema')
 for n,v in r['features'].items():
  if finite(v):check(r['qualification'].get(n) is True,'qualified finite value '+n)

def aggregates(rows,n):
 clips=defaultdict(list)
 for r in rows:clips[(r['participant_id'],r['response_id'],r['question_id'])].append(r)
 clip={};pers={};meta={}
 for k,v in clips.items():
  xs=[z['features'][n] for z in v if finite(z['features'].get(n))]
  clip[k]=math.fsum(xs)/len(xs) if xs else None
  meta[k]=(len(xs),len(v))
 for p in people:
  ks=[k for k in clip if k[0]==p];xs=[clip[k] for k in ks if clip[k] is not None]
  obs=sum(meta[k][0] for k in ks);total=sum(meta[k][1] for k in ks)
  pers[p]={'value':math.fsum(xs)/len(xs) if xs else None,'recording_median':statistics.median(xs) if xs else None,
   'observed_recordings':len(xs),'eligible_recordings':len(ks),'observed_windows':obs,'eligible_windows':total,'coverage':obs/total if total else None}
 return clip,pers,meta

def stats(vals):
 obs=[(p,vals[p]) for p in people if vals[p] is not None];a=[v for p,v in obs if y[p]];u=[v for p,v in obs if not y[p]]
 s={'n_assisted':len(a),'n_unassisted':len(u)}
 if not a or not u:s['status']='group_missing';return s
 delta=statistics.mean(a)-statistics.mean(u)
 s.update(assisted_mean=statistics.mean(a),unassisted_mean=statistics.mean(u),assisted_median=statistics.median(a),unassisted_median=statistics.median(u),mean_difference=delta,
  rank_biserial=sum((aa>uu)-(aa<uu) for aa in a for uu in u)/(len(a)*len(u)),status='descriptive_only')
 if min(len(a),len(u))<2:return s
 x=[v for p,v in obs]
 if max(x)-min(x)<=1e-12:s.update(status='constant',exact_p=None);return s
 null=[]
 for combo in itertools.combinations(range(len(x)),len(a)):
  aa=[x[i] for i in combo];uu=[v for i,v in enumerate(x) if i not in combo]
  null.append(abs(statistics.mean(aa)-statistics.mean(uu)))
 exceed=sum(t>=abs(delta)-1e-12*max(1,abs(delta)) for t in null)
 drops=[]
 for p,_ in obs:
  aa=[v for pp,v in obs if pp!=p and y[pp]];uu=[v for pp,v in obs if pp!=p and not y[pp]]
  if aa and uu:drops.append(statistics.mean(aa)-statistics.mean(uu))
 s.update(status='tested',exact_p=exceed/len(null),extreme_assignments=exceed,permutations=len(null),leave_one_difference_min=min(drops),leave_one_difference_max=max(drops),
  leave_one_same_direction_fraction=sum((d>0)-(d<0)==(delta>0)-(delta<0) for d in drops)/len(drops))
 return s

ar={r['feature']:r for r in readcsv('feature_associations.csv')}
pr={(r['feature'],r['participant_id']):r for r in readcsv('participant_feature_values.csv')}
cr={(r['feature'],r['participant_id'],r['response_id'],r['question_id']):r for r in readcsv('recording_feature_values.csv')}
check(len(ar)==79 and len(pr)==79*7,'all feature and participant output rows')
allvalues={};ourstats={};qualities={'research_visual.head_gaze_joint_valid_seconds','research_visual.valid_bilateral_eye_seconds'}
for n in features:
 clips,ps,cm=aggregates(selected,n);_,fps,_=aggregates(full,n);vals={p:ps[p]['value'] for p in people};allvalues[n]=vals
 for p in people:
  r=pr[n,p];check(int(r['target'])==y[p],'participant target '+n)
  for k,v in ps[p].items():compare(v,r[k],n+' '+p+' '+k,'aggregation')
 for key,value in clips.items():
  r=cr[(n,)+key];compare(value,r['value'],n+' clip value','aggregation')
  obs,total=cm[key];compare(obs,r['observed_windows'],n+' clip observed');compare(total,r['eligible_windows'],n+' clip eligible');compare(obs/total,r['coverage'],n+' clip coverage')
 st=stats(vals);ourstats[n]=st;r=ar[n]
 for k,v in st.items():
  if k=='status':continue
  if k in r and k not in ('exact_p','permutations','extreme_assignments') or n not in qualities and k in r:compare(v,r[k],n+' primary '+k,'association')
 for k,v in st.items():
  if k=='status':check(v==details[n]['association'][k],n+' detailed association status')
  else:compare(v,details[n]['association'].get(k),n+' detailed '+k,'association')
 for label,pvals in [('median_sensitivity',{p:ps[p]['recording_median'] for p in people}),('full_interview_sensitivity',{p:fps[p]['value'] for p in people})]:
  ss=stats(pvals)
  for k,v in ss.items():
   if k=='status':check(v==details[n][label][k],n+' '+label+' status')
   else:compare(v,details[n][label].get(k),n+' '+label+' '+k,'sensitivity')
 qmap={p:{k[2]:v for k,v in clips.items() if k[0]==p and v is not None} for p in people}
 common=set.intersection(*(set(qmap[p]) for p in people))
 check(sorted(common)==details[n]['common_questions'],n+' common questions')
 compare(len(common),r['common_observed_questions'],n+' common question count')
 ss=stats({p:statistics.mean([qmap[p][q] for q in common]) if common else None for p in people})
 for k,v in ss.items():
  if k=='status':check(v==details[n]['common_question_sensitivity'][k],n+' common status')
  else:compare(v,details[n]['common_question_sensitivity'].get(k),n+' common '+k,'sensitivity')
 expected='quality_only_not_behavior' if n in qualities else ('unavailable_no_qualified_measurements' if not any(v is not None for v in vals.values()) else st['status'])
 check(r['status']==expected,n+' final status')
 obs=sum(1 for rr in selected if finite(rr['features'][n]));compare(obs,r['observed_windows'],n+' selected observed')
 compare(obs/len(selected),r['window_coverage'],n+' selected coverage')
 compare(min(ps[p]['coverage'] for p in people),r['participant_min_coverage'],n+' min participant coverage')

tested=[n for n in features if ar[n]['status']=='tested'];pvals=[ourstats[n]['exact_p'] for n in tested]
check(len(tested)==63,'family contains all 63 tested features')
bh=false_discovery_control(pvals,method='bh');by=false_discovery_control(pvals,method='by')
order=sorted(range(len(pvals)),key=lambda i:pvals[i]);holm=[None]*len(pvals);largest=0
for k,i in enumerate(order):largest=max(largest,(len(pvals)-k)*pvals[i]);holm[i]=min(1,largest)
for i,n in enumerate(tested):
 for label,vals in [('bh_q',bh),('by_q',by),('holm_adjusted_p',holm)]:compare(vals[i],ar[n][label],n+' '+label,'multiplicity')
check(sum(x<.05 for x in bh)==0 and sum(x<.05 for x in by)==0,'no corrected significance')

pred=readcsv('single_feature_lopo_predictions.csv');npred=0;prediction_max=0;coefmax=0
for n in features:
 d=details[n]['prediction'];vs=allvalues[n]
 complete=all(v is not None for v in vs.values());vary=complete and max(vs.values())-min(vs.values())>1e-12
 if n in qualities or not complete or not vary:continue
 check(d['status']=='complete_lopo',n+' all participant prediction coverage')
 folds={f['held_person']:f for f in d['folds']};check(set(folds)==set(people),n+' one holdout per person')
 yy=np.array([y[p] for p in people]);probs=[]
 for hp in people:
  f=folds[hp];trainpeople=[p for p in people if p!=hp];x=np.array([vs[p] for p in trainpeople]);target=np.array([y[p] for p in trainpeople]);mean=statistics.mean(x);scale=math.sqrt(statistics.mean((v-mean)**2 for v in x));prior=sum(int(v) for v in target)/len(target)
  check(set(f['training_people'])==set(trainpeople) and hp not in f['training_people'],n+' holdout exclusion')
  compare(mean,f['training_mean'],n+' train mean','training_moments');compare(scale,f['training_scale'],n+' train SD','training_moments');compare(prior,f['training_prior'],n+' train prior')
  fallback=scale<=1e-12;check(fallback==f['constant_training_fallback'],n+' constant-fold behavior')
  if fallback:prob=prior;coef=0.;intercept=math.log(prior/(1-prior))
  else:
   z=(x-mean)/scale
   model=LogisticRegression(C=1.,penalty='l2',solver='lbfgs',tol=1e-12,max_iter=10000).fit(z.reshape(-1,1),target)
   prob=float(model.predict_proba(np.array([[(vs[hp]-mean)/scale]]))[0,1]);coef=float(model.coef_[0,0]);intercept=float(model.intercept_[0])
  compare(prob,f['probability'],n+' sklearn probability '+hp,'predictions',tol=2e-6)
  compare(coef,f['coefficient'],n+' sklearn slope '+hp,'coefficients',tol=2e-6);compare(intercept,f['intercept'],n+' sklearn intercept '+hp,'coefficients',tol=2e-6)
  check(int(prob>=.5)==f['prediction'],n+' hard prediction '+hp);probs.append(prob);npred+=1
 pp=np.array(probs);h=pp>=.5
 expectedmetrics={'n':7,'accuracy':float(np.mean(h==yy)),'balanced_accuracy':float((np.mean(h[yy==1])+np.mean(~h[yy==0]))/2),
  'assisted_recall':float(np.mean(h[yy==1])),'unassisted_recall':float(np.mean(~h[yy==0])),
  'brier':float(np.mean((pp-yy)**2)),'cross_entropy':float(-np.mean(yy*np.log(pp)+(1-yy)*np.log(1-pp))),
  'tp':int(sum(h&(yy==1))),'fp':int(sum(h&(yy==0))),'tn':int(sum(~h&(yy==0))),'fn':int(sum(~h&(yy==1)))}
 pa=pp[yy==1];pu=pp[yy==0];expectedmetrics['auc']=sum((a>u)+.5*(a==u) for a in pa for u in pu)/12
 for k,v in expectedmetrics.items():compare(v,d['metrics'][k],n+' recomputed '+k,'prediction_metrics',tol=2e-6);compare(v,ar[n]['lopo_'+k],n+' CSV '+k,'prediction_metrics',tol=2e-6)
check(npred==350 and len(pred)==350,'all 50 features x7 refits/CSV rows')
for r in pred:
 f={z['held_person']:z for z in details[r['feature']]['prediction']['folds']}[r['held_person']]
 compare(f['probability'],r['probability'],'prediction CSV export','csv');check(r['training_people'].split('|')==f['training_people'],'CSV training-person export')

check(hashlib.sha256((ROOT/'analysis/pilot_features/direct_feature_assistance.py').read_bytes()).hexdigest()==run['analysis_code_sha256'],'analysis code unchanged since output')
result={'audit':'independent direct raw-feature association and univariate LOPO audit','independent_implementation':True,'production_imports':False,
 'checks':checks,'failures':len(bad),'failure_details':bad,'max_absolute_differences':dict(maxdiff),'refit_engine':'sklearn1.6.1 LogisticRegression lbfgs tol1e-12 C1; independent preprocessing',
 'independent_refits':npred,'features':len(features),'tested_family':len(tested),'people':len(people),'primary_windows':len(selected),'full_interview_windows':len(full),
 'source_hashes_checked':run['source_files'],'source_code_sha256':run['analysis_code_sha256'],'disclaimer':'Verifies calculations and person exclusion; does not validate exchangeability, causal interpretation or external accuracy.'}
(OUT/'independent_statistical_audit.json').write_text(json.dumps(result,indent=2,allow_nan=False))
print(json.dumps(result,indent=2))
