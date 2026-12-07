#!/usr/bin/env python3
"""Independent saved-run audit; does not import the sparse learner.

Run with system python3 (sklearn), --output RUN --source-rows SOURCE.
Every saved fit is independently reconstructed with sklearn; no production
result or model is modified. Audits and per-fit errors are new artifacts.
"""
from __future__ import annotations
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import platform
import statistics
import sys

import numpy as np
import scipy
from scipy.special import expit
import sklearn
from sklearn.linear_model import LogisticRegression

KS=(1,2,3)
CS=(.01,.1,1.)
PROCEDURES=('fixed_k1_C1','fixed_k2_C1','fixed_k3_C1','nested_k_C')


def load(path):
    return json.loads(Path(path).read_text(),parse_constant=lambda v: (_ for _ in ()).throw(ValueError(v)))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite(value):
    return type(value) in (int,float) and math.isfinite(value)


def close(actual, expected, message, atol=1e-10):
    require(type(actual) in (int,float) and math.isfinite(actual),message+': nonfinite')
    require(abs(actual-expected)<=atol,message+f': {actual} != {expected}')


class Audit:
    def __init__(self, rows, names):
        self.rows=rows
        self.names=names
        self.people=[r['participant_id'] for r in rows]
        self.by_person={r['participant_id']:r for r in rows}
        require(len(self.people)==len(set(self.people))==7,'Seven unique independent participant rows')
        require(Counter(r['target'] for r in rows)=={0:4,1:3},'Assigned-condition support')
        require(len(names)==len(set(names))==18,'Exact18-candidate universe')
        require(all(all(finite(r['features'].get(n)) for n in names) for r in rows),'Actual cohort18 candidates must all be finite')
        self.counts=Counter()
        self.errors=Counter()
        self.refits=[]

    def train(self, people):
        return [self.by_person[p] for p in people]

    def ranking(self, saved, training_people, excluded=()):
        require(saved['training_people']==training_people,'Ranking membership/order differs from exact training split')
        require(not set(excluded)&set(saved['training_people']),'Held person leaked into ranking')
        rows=self.train(training_people)
        expected=[]
        for name in self.names:
            assisted=[float(r['features'][name]) for r in rows if r['target']==1 and finite(r['features'].get(name))]
            unassisted=[float(r['features'][name]) for r in rows if r['target']==0 and finite(r['features'].get(name))]
            values=assisted+unassisted
            enabled=bool(assisted and unassisted and max(values)-min(values)>1e-12)
            # Exact pair-count U contrast, including tied pairs with contribution0.
            score=Fraction(sum((a>u)-(a<u) for a in assisted for u in unassisted),len(assisted)*len(unassisted)) if assisted and unassisted else None
            expected.append({'feature':name,'score':score,'enabled':enabled,'a':len(assisted),'u':len(unassisted)})
        expected.sort(key=lambda r:(not r['enabled'],-abs(r['score'] or Fraction(0)),r['feature']))
        ties=Counter(abs(r['score']) for r in expected if r['enabled'])
        require(len(saved['ranks'])==18,'Ranked candidate count')
        for i,(actual,wanted) in enumerate(zip(saved['ranks'],expected),1):
            require(actual['feature']==wanted['feature'] and actual['position']==i,'Exact pair-count rank or lexical tie order differs')
            require(actual['enabled']==wanted['enabled'],'Ranking enabled flag')
            require(actual['observed_assisted']==wanted['a'] and actual['observed_unassisted']==wanted['u'],'Ranking class observation counts')
            if wanted['score'] is None:
                require(actual['rank_biserial'] is None and actual['absolute_score'] is None,'Unavailable rank score')
            else:
                close(actual['rank_biserial'],float(wanted['score']),'Signed rank-biserial score')
                close(actual['absolute_score'],float(abs(wanted['score'])),'Absolute rank-biserial score')
            require(actual['tie_group_size']==(ties[abs(wanted['score'])] if wanted['enabled'] else None),'Exact rank tie group size')
            self.counts['ranked_feature_rows']+=1
        self.counts['ranking_objects']+=1
        return [r['feature'] for r in expected if r['enabled']]

    def model(self, saved, training_people, selected, c, prediction_person, probability, tag, excluded=()):
        require(saved['training_people']==training_people,'Model membership/order differs from exact training split')
        require(not set(excluded)&set(saved['training_people']),'Held person leaked into model fit/preprocessing')
        require(saved['features']==selected and saved['C']==c,'Selected model features/C')
        require(saved['probability_calibrated'] is False,'Uncalibrated score declaration')
        rows=self.train(training_people)
        y=np.asarray([r['target'] for r in rows],dtype=float)
        require(set(y)=={0.,1.},'Both classes in actual fit')
        raw=np.asarray([[r['features'].get(n,np.nan) for n in selected] for r in rows],dtype=float)
        means=[];scales=[];enabled=[]
        for col in raw.T:
            observed=[float(x) for x in col if math.isfinite(x)]
            mean=statistics.mean(observed) if observed else 0.
            sd=statistics.pstdev(observed) if observed else 0.
            on=bool(observed and sd>1e-12)
            means.append(mean);scales.append(sd if on else 1.);enabled.append(on)
        require(enabled==saved['enabled'],'Training-only enabled mask')
        for a,b in zip(saved['means'],means):
            close(a,b,'Training-only observed mean');self.errors['training_mean']=max(self.errors['training_mean'],abs(a-b))
        for a,b in zip(saved['scales'],scales):
            close(a,b,'Training-only population SD');self.errors['training_sd']=max(self.errors['training_sd'],abs(a-b))
        require(len(saved['means'])==len(saved['scales'])==len(saved['enabled'])==len(selected),'Preprocessing lengths')
        close(saved['training_prevalence'],float(y.mean()),'Training prevalence')
        require(saved['constant_fallback']==(not any(enabled)),'Fallback flag')
        require(saved['optimizer']['success'] is True,'Saved optimizer success')
        if any(enabled):
            x=((np.where(np.isfinite(raw),raw,means)-means)/scales)[:,enabled]
            fit=LogisticRegression(C=c,solver='lbfgs',tol=1e-12,max_iter=10000,fit_intercept=True)
            fit.fit(x,y)
            coef=fit.coef_[0];intercept=float(fit.intercept_[0])
            coefficient_error=float(np.max(np.abs(coef-np.asarray(saved['coefficients']))))
            intercept_error=abs(intercept-saved['intercept'])
            require(coefficient_error<2e-6 and intercept_error<2e-6,'Independent sklearn parameters differ')
            zs=x@np.asarray(saved['coefficients'])+saved['intercept']
            residual=expit(zs)-y
            gradient=np.r_[x.T@residual+np.asarray(saved['coefficients'])/c,residual.sum()]
            require(float(np.max(np.abs(gradient)))<=1.0001e-7,'Independent penalized-score gradient not converged')
            loss=float(np.sum(np.logaddexp(0.,zs)-y*zs)+np.dot(saved['coefficients'],saved['coefficients'])/(2*c))
            close(saved['optimizer']['loss'],loss,'Independent penalized objective',atol=1e-9)
        else:
            coef=np.asarray([]);intercept=math.log(float(y.mean())/(1-float(y.mean())))
            coefficient_error=0.;intercept_error=abs(intercept-saved['intercept'])
        independent=[];replay=[]
        # Compare all7 rows per fit, not only the held row; this validates replay
        # of actual saved parameter objects without calling production predict.
        for row in self.rows:
            z=np.asarray([(row['features'][n]-means[j])/scales[j] if finite(row['features'].get(n)) else 0.
                          for j,n in enumerate(selected) if enabled[j]])
            independent.append(float(expit(z@coef+intercept)))
            replay.append(float(expit(z@np.asarray(saved['coefficients'])+saved['intercept'])))
        probability_error=max(abs(a-b) for a,b in zip(independent,replay))
        require(probability_error<5e-7,'Independent sklearn probability differs')
        if prediction_person is not None:
            require(prediction_person not in training_people,'Prediction person overlaps model training')
            p=replay[self.people.index(prediction_person)]
            close(probability,p,'Saved held-person probability',atol=1e-12)
            independent_p=independent[self.people.index(prediction_person)]
        else:
            p=independent_p=None
        self.errors['sklearn_coefficient']=max(self.errors['sklearn_coefficient'],coefficient_error)
        self.errors['sklearn_intercept']=max(self.errors['sklearn_intercept'],intercept_error)
        self.errors['sklearn_probability_all_rows']=max(self.errors['sklearn_probability_all_rows'],probability_error)
        self.refits.append(dict(fit_id=tag,n_training=len(training_people),training_people='|'.join(training_people),
                               prediction_person=prediction_person,C=c,k=len(selected),features='|'.join(selected),
                               coefficient_max_abs_error=coefficient_error,intercept_abs_error=intercept_error,
                               probability_max_abs_error_all7=probability_error,saved_held_probability=p,
                               sklearn_held_probability=independent_p))
        self.counts['sklearn_models_refitted']+=1
        return independent_p

    def tuning(self, saved, training_people, excluded, tag):
        require(saved['training_people']==training_people,'Tuning membership/order')
        require(not set(excluded)&set(training_people),'Outer-held person leaked into tuning')
        require([f['held_person'] for f in saved['inner_folds']]==training_people,'Every inner participant held once')
        losses={(k,c):[] for k in KS for c in CS}
        external_losses={(k,c):[] for k in KS for c in CS}
        for inner in saved['inner_folds']:
            held=inner['held_person'];train=[p for p in training_people if p!=held]
            require(inner['target']==self.by_person[held]['target'],'Inner target binding')
            order=self.ranking(inner['ranking'],train,(*excluded,held))
            configs=[(v['k'],v['C']) for v in inner['candidates']]
            require(len(configs)==9 and set(configs)==set(losses),'Exactly9 unique inner configurations')
            for cand in inner['candidates']:
                k,c=cand['k'],cand['C'];selected=order[:k]
                require(cand['features']==selected,'Inner selected ranks differ')
                external_p=self.model(cand['model'],train,selected,c,held,cand['probability'],f'{tag}/{held}/k{k}/C{c}',(*excluded,held))
                brier=(cand['probability']-inner['target'])**2
                close(cand['brier'],brier,'Inner Brier from probability/target',atol=1e-12)
                losses[k,c].append(brier)
                external_losses[k,c].append((external_p-inner['target'])**2)
        require(len(saved['scores'])==9 and {(s['k'],s['C']) for s in saved['scores']}==set(losses),'Tuning score grid')
        own={(k,c):statistics.mean(v) for (k,c),v in losses.items()}
        for score in saved['scores']:
            close(score['mean_brier'],own[score['k'],score['C']],'Mean inner Brier',atol=1e-12)
        minimum=min(own.values())
        chosen=min((key for key,value in own.items() if value<=minimum+1e-12),key=lambda t:(t[0],t[1]))
        require((saved['chosen']['k'],saved['chosen']['C'])==chosen,'Brier-minimizing k/C or declared tie rule')
        close(saved['chosen']['mean_brier'],own[chosen],'Chosen inner Brier',atol=1e-12)
        external_means={key:statistics.mean(value) for key,value in external_losses.items()}
        external_min=min(external_means.values())
        external_choice=min((key for key,value in external_means.items() if value<=external_min+1e-12),key=lambda t:(t[0],t[1]))
        require(external_choice==chosen,'Independent sklearn probabilities choose a different k/C')
        self.errors['inner_mean_brier_sklearn']=max(self.errors['inner_mean_brier_sklearn'],max(abs(own[key]-external_means[key]) for key in own))
        self.counts['sklearn_probability_based_tuning_choices']+=1
        self.counts['tuning_objects']+=1
        self.counts['inner_folds']+=len(training_people)
        return chosen


def metrics(ys, ps):
    pred=[int(p>=.5) for p in ps]
    tp=sum(y==1 and p==1 for y,p in zip(ys,pred));tn=sum(y==0 and p==0 for y,p in zip(ys,pred))
    fp=sum(y==0 and p==1 for y,p in zip(ys,pred));fn=sum(y==1 and p==0 for y,p in zip(ys,pred))
    a=[p for y,p in zip(ys,ps) if y==1];u=[p for y,p in zip(ys,ps) if y==0]
    auc=sum((p>q)+.5*(p==q) for p in a for q in u)/(len(a)*len(u))
    return dict(n=len(ys),accuracy=(tp+tn)/len(ys),balanced_accuracy=(tp/(tp+fn)+tn/(tn+fp))/2,
                assisted_recall=tp/(tp+fn),unassisted_recall=tn/(tn+fp),auc=auc,
                brier=statistics.mean((p-y)**2 for y,p in zip(ys,ps)),
                cross_entropy=statistics.mean(-y*math.log(p)-(1-y)*math.log1p(-p) for y,p in zip(ys,ps)),
                tp=tp,fp=fp,tn=tn,fn=fn)


def compare_metrics(actual, expected):
    require(set(actual)==set(expected),'Metric schema')
    for key,value in expected.items(): close(actual[key],value,'Independent metric '+key,atol=1e-12)


def run(output, source, repo):
    summary=load(output/'summary.json'); results=load(output/'full_results.json');rows=load(output/'participant_rows.json')
    parent=repo/'.local-data/analysis/direct-feature-assistance-2026-12-07/direct_vs_two_stage/summary.json'
    names=load(parent)['fixed_features']
    require(rows==load(source),'Participant rows/source identity')
    require(sha(source)==summary.get('source_participant_rows_sha256',summary.get('source_sha256')),'Source-row hash')
    primary='candidate_features' in summary
    if primary: require(summary['candidate_features']==names,'Fixed18 candidate names/order')
    code=repo/'analysis/pilot_features/sparse_direct_assistance.py'
    expected_code=summary.get('code_sha256',summary.get('parent_implementation_sha256'))
    require(sha(code)==expected_code,'Exact unchanged sparse implementation SHA')
    require(sha(output/'POLICY.md')==summary['policy_sha256'],'Saved policy hash')
    bound=[output/'summary.json',output/'full_results.json',output/'participant_rows.json',output/'POLICY.md',source,parent,code]
    if primary: bound.extend(output/n for n in ('final_model.json','final_tuning.json','final_ranking.json'))
    before={str(p):sha(p) for p in bound}
    audit=Audit(rows,names)
    require(set(results)==set(PROCEDURES),'All four procedures retained')
    for procedure in PROCEDURES:
        saved=results[procedure]
        require([f['held_person'] for f in saved['folds']]==audit.people,'Every outer person held once, exact partition')
        for fold in saved['folds']:
            held=fold['held_person'];train=[p for p in audit.people if p!=held]
            require(fold['target']==audit.by_person[held]['target'],'Outer target binding')
            if procedure=='nested_k_C':
                k,c=audit.tuning(fold['tuning'],train,(held,),f'outer/{held}/inner')
            else:
                require(fold['tuning'] is None,'Fixed procedure must not tune')
                k,c=int(procedure[7]),1.
            require((fold['k'],fold['C'])==(k,c),'Chosen outer k/C')
            order=audit.ranking(fold['ranking'],train,(held,)); selected=order[:k]
            require(fold['features']==selected,'Outer selected feature order')
            audit.model(fold['model'],train,selected,c,held,fold['probability'],f'{procedure}/outer/{held}',(held,))
            require(fold['prediction']==int(fold['probability']>=.5),'Fixed .5 decision threshold')
            audit.counts['outer_folds']+=1
        calculated=metrics([f['target'] for f in saved['folds']],[f['probability'] for f in saved['folds']])
        compare_metrics(saved['metrics'],calculated);compare_metrics(summary['results'][procedure]['metrics'],calculated)
        frequency=dict(Counter(n for f in saved['folds'] for n in f['features']))
        require(frequency==saved['selected_feature_frequency']==summary['results'][procedure]['selected_feature_frequency'],'Selected feature frequency')
        require([f['k'] for f in saved['folds']]==summary['results'][procedure]['chosen_k_by_outer_fold'],'Summary chosen k')
        require([f['C'] for f in saved['folds']]==summary['results'][procedure]['chosen_C_by_outer_fold'],'Summary chosen C')
    if primary:
        k,c=audit.tuning(load(output/'final_tuning.json'),audit.people,(),'final/inner')
        final_order=audit.ranking(load(output/'final_ranking.json'),audit.people)
        audit.model(load(output/'final_model.json'),audit.people,final_order[:k],c,None,None,'final/all7')
        require(summary['final_selected_features']==final_order[:k],'Final feature-list binding')
        require(summary['final_chosen_k_C']==load(output/'final_tuning.json')['chosen'],'Final tuning summary binding')
        ys=[r['target'] for r in rows]
        compare_metrics(summary['references']['fixed_half'],metrics(ys,[.5]*7))
        compare_metrics(summary['references']['training_prior'],metrics(ys,[(sum(ys)-y)/6 for y in ys]))
    expected_models=470 if primary else 406
    require(audit.counts['sklearn_models_refitted']==expected_models,'Exact number of independently refitted model objects')
    # Negative controls: corrupting held memberships/rank scores must fail.
    import copy
    first=results['fixed_k1_C1']['folds'][0];train=[p for p in audit.people if p!=first['held_person']]
    controls=0
    for mutation in ('membership','rank_score'):
        bad=copy.deepcopy(first['ranking'])
        if mutation=='membership': bad['training_people'].append(first['held_person'])
        else: bad['ranks'][0]['rank_biserial']+=.1
        try: audit.ranking(bad,train,(first['held_person'],))
        except ValueError: controls+=1
        else: raise ValueError('Negative control was not detected: '+mutation)
    require(all(sha(Path(p))==digest for p,digest in before.items()),'Bound inputs changed during audit')
    with (output/'independent_sklearn_refits.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(audit.refits[0]));writer.writeheader();writer.writerows(audit.refits)
    proof=dict(schema='independent-sparse-direct-audit-v1',status='pass',completed_utc=datetime.now(timezone.utc).isoformat(),
               source_scope='primary_full1487' if primary else 'posthoc_selected1410',
               independent_people=7,assigned_assisted=3,assigned_unassisted=4,candidate_features=names,
               implementation='Independent exact Fraction pair-count ranks, stdlib preprocessing/metrics, sklearn1.6.1 lbfgs fits; no production learner imports.',
               exact_training_partitions_and_no_held_person_leakage=True,
               all_inner_rankings_recomputed_within_inner_training=True,
               all_k_C_choices_recomputed_from_inner_Brier=True,
               checks=dict(audit.counts),negative_controls_detected=controls,
               max_absolute_errors=dict(audit.errors),all_actual_model_objects_sklearn_refitted=True,
               model_refits_csv='independent_sklearn_refits.csv',bound_source_hashes=before,
               audit_script_sha256=sha(__file__),python=sys.executable,
               software=dict(python=platform.python_version(),sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__),
               results={name:results[name]['metrics'] for name in PROCEDURES},
               limitations=['These seven people were previously inspected; this is exploratory internal validation, not independent confirmation.',
                            'Response-window scope was added after primary results and must remain a separately labeled posthoc sensitivity.',
                            'No audit success establishes calibrated probabilities, causality, actual assistance use, or stable out-of-sample effects.',
                            'All actual18 input features are finite; this cohort does not exercise missing-data/fallback branches.'])
    (output/'independent_sparse_audit.json').write_text(json.dumps(proof,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:proof[k] for k in ('status','source_scope','checks','negative_controls_detected','max_absolute_errors')},indent=2))
    return proof


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',type=Path,default=Path.cwd())
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--source-rows',type=Path,required=True)
    args=parser.parse_args()
    run(args.output.resolve(),args.source_rows.resolve(),args.repo.resolve())
