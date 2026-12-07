"""Independent replay from separately reconstructed original-ZIP support audit."""
import csv,hashlib,itertools,json,math,statistics
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
ROOT=Path('/Users/yixuanxiao/Downloads/Pilot-IA-MmLA-main');OUT=Path(__file__).resolve().parent
source=ROOT/'research/pilot-report-readiness-2026-12-07/ia-design/six-mode-support-audit.json'
a=json.loads(source.read_text());r=json.loads((OUT/'results.json').read_text());ref=json.loads((OUT/'retrospective_report_reference.json').read_text())
MODES=a['modes'];checkcount=0;errors=[];diffs=defaultdict(float)
def ck(c,s):
 global checkcount
 checkcount+=1
 if not c:errors.append(s)
def eq(x,y,s,group='numeric',tol=1e-9):
 if x is None or y in (None,''):ck(x is None and y in (None,''),s+' missing');return
 delta=abs(float(x)-float(y));diffs[group]=max(diffs[group],delta);ck(delta<=tol*max(1,abs(float(x)),abs(float(y))),s)
def csvrows(name):
 with (OUT/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
meta=json.loads((ROOT/'research/pilot-report-readiness-2026-12-07/ia-design/protocol-evidence.json').read_text());people=[p['participant_id'] for p in meta['participants']];aliases=[p['alias'] for p in meta['participants']];y=[int(p['assignment']=='assisted') for p in meta['participants']];targets=dict(zip(aliases,y));ids=dict(zip(aliases,people))
byclip={(x['alias'],x['response_id']):x for x in a['recordings']};clipcsv=csvrows('recording_mode_profiles.csv');ck(len(clipcsv)==84,'all84 retained')
for row in clipcsv:
 old=byclip[row['alias'],row['response_id']];eq(old['six_mode_union_s'],row['protocol_union_s'],'recording union','recordings');eq(old['duration'],row['session_duration_s'],'duration')
 eq(old['all_substantive_union_s']-old['six_mode_union_s'],row['custom_only_s'],'customonly')
 for m in MODES:eq(old['mode_seconds'][m],row[m+'_seconds'],'permode recording seconds','recordings');eq(old['mode_shares'][m],row[m+'_share'],'permode recording shares','recordings')
zero=[x for x in a['recordings'] if x['six_mode_union_s']==0];ck(len(zero)==1 and zero[0]['alias']=='P07' and zero[0]['question_id']=='behavioral-03','correctzero and null')
profiles={};weighted={};commons={};byalias={p:[x for x in a['recordings'] if x['alias']==p] for p in aliases}
qs=set.intersection(*({x['question_id'] for x in byalias[p] if x['six_mode_union_s']>0} for p in aliases));ck(sorted(qs)==r['common_protocol_observed_questions'],'commonquestions')
for p in aliases:
 usable=[x for x in byalias[p] if x['six_mode_union_s']>0];den=math.fsum(x['six_mode_union_s'] for x in usable)
 profiles[p]={m:statistics.mean(x['mode_shares'][m] for x in usable) for m in MODES}
 weighted[p]={m:math.fsum(x['mode_seconds'][m] for x in usable)/den for m in MODES}
 commons[p]={m:statistics.mean(x['mode_shares'][m] for x in usable if x['question_id'] in qs) for m in MODES}
rows=csvrows('participant_mode_profiles.csv');ck(len(rows)==7,'7 profiles')
for row in rows:
 p=row['alias'];ck(int(row['target'])==targets[p],'target')
 for m in MODES:eq(profiles[p][m],row[m],p+' '+m,'participants')
 expected=sum(x['six_mode_union_s']>0 for x in byalias[p]);eq(expected,row['recordings_with_protocol_exposure'],'eligiblecount')
 eq(math.fsum(x['six_mode_union_s'] for x in byalias[p]),row['protocol_union_s'],'person protocol duration')
primary={s['mode']:s for s in r['associations']};pvals=[]
for m in MODES:
 x=[profiles[p][m] for p in aliases];aa=[v for v,t in zip(x,y) if t];uu=[v for v,t in zip(x,y) if not t];delta=statistics.mean(aa)-statistics.mean(uu)
 null=[]
 for ix in itertools.combinations(range(7),3):null.append(abs(statistics.mean(x[i] for i in ix)-statistics.mean(x[i] for i in range(7) if i not in ix)))
 extreme=sum(t>=abs(delta)-1e-12*max(1,abs(delta)) for t in null);p=extreme/35;pvals.append(p);s=primary[m]
 eq(delta,s['mean_difference'],m+' delta','effects');eq(p,s['exact_absmean_p'],m+' exactp','permutations');eq(extreme,s['extreme_assignments'],'extremecount');eq(35,s['permutations'],'35 assignments')
 eq(statistics.mean(aa),s['assisted_mean'],m+' mean1');eq(statistics.mean(uu),s['unassisted_mean'],m+' mean0');eq(statistics.median(aa),s['assisted_median'],m+' median1');eq(statistics.median(uu),s['unassisted_median'],m+' median0')
 eq(sum((v>w)-(v<w) for v in aa for w in uu)/12,s['rank_biserial'],m+' rankeffect')
 for field,values in [('weighted_exposure_mean_difference',weighted),('common_question_mean_difference',commons)]:
  delta2=statistics.mean(values[p][m] for p in aliases if targets[p])-statistics.mean(values[p][m] for p in aliases if not targets[p]);eq(delta2,s[field],m+' '+field,'sensitivity')
 ck(s['participants_with_positive_report']==sum(profiles[p][m]>0 for p in aliases),'positive support')
order=sorted(range(6),key=lambda i:pvals[i]);bh=[None]*6;holm=[None]*6;last=1
for j in reversed(range(6)):
 i=order[j];last=min(last,pvals[i]*6/(j+1));bh[i]=last
last=0
for j,i in enumerate(order):last=max(last,pvals[i]*(6-j));holm[i]=min(1,last)
harm=math.fsum(1/i for i in range(1,7))
for i,m in enumerate(MODES):
 for k,v in [('bh_q',bh[i]),('by_q',min(1,bh[i]*harm)),('holm_adjusted_p',holm[i])]:eq(v,primary[m][k],m+' '+k,'multiplicity')
ck(all(p>.05 for p in bh),'no corrected result')
# Independent SciPy exact Hessian optimizer; no sklearn training code reused.
x=np.array([[profiles[p][m] for m in MODES] for p in aliases]);yy=np.array(y,dtype=float);pred=[]
for i,f in enumerate(ref['folds']):
 ck(f['held_person']==people[i] and set(f['training_people'])==set(people)-{people[i]},'heldpersonexcluded')
 keep=[j for j in range(7) if j!=i];train=x[keep];ty=yy[keep];mu=np.array([statistics.mean(float(v) for v in train[:,j]) for j in range(6)]);sd=np.array([math.sqrt(statistics.mean((float(v)-mu[j])**2 for v in train[:,j])) for j in range(6)]);en=sd>1e-12
 for v,w in zip(mu,f['training_means']):eq(v,w,'trainmeans','moments')
 for v,w in zip(sd,f['training_scales']):eq(v,w,'trainscales','moments')
 ck([m for m,b in zip(MODES,en) if b]==f['enabled_features'],'enabled trainingfeatures')
 z=(train[:,en]-mu[en])/sd[en];z=np.column_stack([z,np.ones(6)]);reg=np.ones(z.shape[1]);reg[-1]=0
 def fun(beta):
  logits=z@beta;loss=np.logaddexp(0,logits).sum()-ty@logits+.5*np.dot(beta*reg,beta)
  return loss,z.T@(expit(logits)-ty)+reg*beta
 def hess(beta):
  p=expit(z@beta);return z.T@((p*(1-p))[:,None]*z)+np.diag(reg)
 init=np.zeros(z.shape[1]);prior=sum(y[j] for j in keep)/6;init[-1]=math.log(prior/(1-prior))
 fit=minimize(fun,init,method='trust-exact',jac=True,hess=hess,options={'gtol':1e-9,'maxiter':1000})
 ck(np.max(abs(fit.jac))<1e-7,'independent optimizer stationarity')
 test=np.r_[(x[i,en]-mu[en])/sd[en],1.];prob=float(expit(test@fit.x));pred.append(prob);eq(prob,f['probability'],'independent probability','predictions',tol=2e-6);ck(int(prob>=.5)==f['prediction'],'harddecision')
 for v,w in zip(fit.x[:-1],f['coefficients']):eq(v,w,'coefficients','coefficients',tol=2e-6)
 eq(fit.x[-1],f['intercept'],'intercept','coefficients',tol=2e-6)
pp=np.array(pred);h=pp>=.5;mm=ref['metrics']
for key,value in [('correct',int(sum(h==yy))),('accuracy',float(np.mean(h==yy))),('assisted_found',int(sum(h&(yy==1)))),('unassisted_correct',int(sum(~h&(yy==0)))),('balanced_accuracy',float((np.mean(h[yy==1])+np.mean(~h[yy==0]))/2)),('brier',float(np.mean((pp-yy)**2))),('cross_entropy',float(-np.mean(yy*np.log(pp)+(1-yy)*np.log(1-pp)))),('auc',sum((p>q)+.5*(p==q) for p in pp[yy==1] for q in pp[yy==0])/12)]:eq(value,mm[key],key,'metrics',tol=2e-6)
ck(hashlib.sha256((OUT/'analyze_reported_modes.py').read_bytes()).hexdigest()==r['code_sha256'],'analysis code provenance')
ck(hashlib.sha256((ROOT/'research/pilot-report-readiness-2026-12-07/ia-design/protocol-evidence.json').read_bytes()).hexdigest()==r['protocol_metadata_sha256'],'protocol metadata provenance')
result=dict(checks=checkcount,failures=len(errors),failure_details=errors,max_absolute_differences=dict(diffs),independent_source='Separate original-ZIP six-mode support reconstruction; no production imports',independent_support_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),refit_engine='SciPy trust-exact analytic Hessian, C1 sum BCE +0.5 beta^2, unpenalized intercept',independent_refits=7,recordings=84,people=7,permutations_per_mode=35,multiple_test_family=6,code_sha256=r['code_sha256'])
(OUT/'independent_report_modes_audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
