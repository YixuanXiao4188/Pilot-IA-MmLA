#!/usr/bin/env python3
"""Independent saved-artifact audit. Stdlib only; no production imports/refits."""
import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import statistics

MODES=['taking-in','remembering','working-out','wording','following','mixed']
FEATURES=[mode+'.'+suffix for mode in MODES for suffix in ['probability_mean','probability_std','consecutive_absolute_change_mean']]

def finite(x):return type(x) in (int,float) and math.isfinite(x)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text(),parse_constant=lambda x:(_ for _ in ()).throw(ValueError('Nonfinite JSON '+x)))
def lines(p):
    with gzip.open(p,'rt') as f:return [json.loads(x) for x in f if x.strip()]
def identity(r):return r['participant_id'],r['response_id'],r['source_sha256']
def close(a,b,tol=1e-9):return a is None and b is None or finite(a) and finite(b) and abs(a-b)<=tol
def sigmoid(z):return 1/(1+math.exp(-z)) if z>=0 else math.exp(z)/(1+math.exp(z))

def descriptors(recording):
    values={}
    windows=recording['windows'];duration=recording['source_duration_seconds']
    expected=[(i*5.,(i+1)*5.) for i in range(math.floor((duration+1e-7)/5))]
    complete=[(round(w['start'],7),round(w['end'],7)) for w in windows]==expected
    for mode in MODES:
        observed=[(w['probabilities'].get(mode),w['end']-w['start']) for w in windows if finite(w['probabilities'].get(mode))]
        total=sum(w for _,w in observed)
        mean=sum(p*w for p,w in observed)/total if total else None
        sd=math.sqrt(max(0.,sum(w*(p-mean)**2 for p,w in observed)/total)) if total else None
        pairs=[abs(b['probabilities'][mode]-a['probabilities'][mode]) for a,b in zip(windows,windows[1:])
               if abs(a['end']-b['start'])<=1e-6 and a.get('region_id')==b.get('region_id')
               and finite(a['probabilities'].get(mode)) and finite(b['probabilities'].get(mode))]
        for suffix,value in [('probability_mean',mean),('probability_std',sd),('consecutive_absolute_change_mean',statistics.mean(pairs) if pairs else None)]:
            values[mode+'.'+suffix]=value if complete else None
    return {'identity':identity(recording),'person':recording['participant_id'],'target':int(recording['assigned_condition']=='assisted'),
            'eligible':duration>=5-1e-7,'features':values,'grid_complete':complete}

def replay(model,row):
    if not row['eligible']:return None
    vals=[row['features'][name] for name in FEATURES]
    if not any(on and finite(x) for x,on in zip(vals,model['enabled'])):return None
    transformed=[((x if finite(x) else model['means'][j])-model['means'][j])/model['scales'][j] for j,x in enumerate(vals) if model['enabled'][j]]
    return sigmoid(sum(a*b for a,b in zip(transformed,model['coefficients']))+model['intercept'])

def metrics(predictions,field='probability',balanced=True):
    if not predictions or any(not finite(p.get(field)) for p in predictions):return None
    counts=Counter(p['participant_id'] for p in predictions);ce=bs=tp=fp=tn=fn=weight=0.
    for row in predictions:
        w=1/counts[row['participant_id']] if balanced else 1.;y=row['target'];p=row[field]
        safe=min(1-1e-15,max(1e-15,p));hard=p>=.5
        ce+=w*(-y*math.log(safe)-(1-y)*math.log1p(-safe));bs+=w*(p-y)**2;weight+=w
        tp+=w*(y==1 and hard);fp+=w*(y==0 and hard);tn+=w*(y==0 and not hard);fn+=w*(y==1 and not hard)
    recall=tp/(tp+fn) if tp+fn else None;specificity=tn/(tn+fp) if tn+fp else None
    return {'soft_cross_entropy':ce/weight,'brier_score':bs/weight,'accuracy':(tp+tn)/weight,
            'precision':tp/(tp+fp) if tp+fp else None,'recall':recall,'specificity':specificity,
            'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
            'balanced_accuracy':(recall+specificity)/2 if recall is not None and specificity is not None else None,
            'independent_people':len(counts)}

def audit(root):
    required=['run.json','stage2_result.json','stage2_evaluation.json','recording_probability_sequences.jsonl.gz',
              'stage2_nested_stage1_inputs.json','labels/sources_recordings.json','stage2_recording_unit/final_fit.json',
              'stage2_recording_unit/evaluation.json','nested_stage1_models/index.json']
    missing=[str(root/name) for name in required if not(root/name).is_file()]
    if missing:raise FileNotFoundError('Model run not ready: '+', '.join(missing))
    run=load(root/'run.json');fit=load(root/'stage2_recording_unit/final_fit.json');ev=load(root/'stage2_recording_unit/evaluation.json')
    global_sequences=lines(root/'recording_probability_sequences.jsonl.gz');nested=load(root/'stage2_nested_stage1_inputs.json')
    sources=load(root/'labels/sources_recordings.json');primary=load(root/'stage2_evaluation.json');primary_fit=load(root/'stage2_result.json')
    sources=[s for s in sources if s['eligible_interview_training']];people=sorted({s['participant_id'] for s in sources})
    failures=[];checks={};max_moment_error=max_replay_error=max_gradient=0.;bindings={}
    def check(name,passed):
        checks[name]=bool(passed)
        if not passed:failures.append(name)
    def sealed(parent,manifest,name):
        p=parent/name;record=manifest['files'][name]
        check('sealed_'+str(p),sha(p)==record['sha256'] and p.stat().st_size==record['size'])
        return load(p)
    for source in sources:
        proof=source['provenance'];path=Path(proof['parent_receipt']);parent=path.parent
        check('parent_receipt_digest_'+source['source_sha256'],sha(path)==proof['parent_receipt_sha256'])
        receipt=load(path);manifest=load(parent/'derived_manifest.json');qa=sealed(parent,manifest,'qa/quality_report.json')
        media=sealed(parent,manifest,'media.json');context=sealed(parent,manifest,'expanded/quality.json')['source_metadata']
        ref=qa['export_reference']
        check('sealed_reference_'+source['source_sha256'],qa['source']==receipt['source'] and ref==receipt['export_reference']
              and receipt['source']['sha256']==source['source_sha256'] and source['assigned_condition']==context['assigned_condition']
              and all(ref[k]==source[k]==context[k] for k in ['participant_id','response_id','role']))
        bindings[identity(source)]={'target':int(context['assigned_condition']=='assisted'),'duration':media['container_duration_seconds']}
    check('seven_people_84_sources',len(people)==7 and len(sources)==len(bindings)==84)
    check('secondary_fixed_six_18',ev['modes']==MODES and ev['features']==fit['features']==FEATURES)
    check('old_person_baseline_retained',bool(primary_fit) and bool(primary) and run['stage2_recording_unit']['existing_person_aggregate_baseline_unchanged'] is True)
    check('policy_bound_to_run',sha(Path(run['stage2_recording_unit']['policy_file']))==run['stage2_recording_unit']['policy_sha256'])
    check('nested_model_manifest_bound',sha(root/'nested_stage1_models/index.json')==run['stage2']['nested_stage1_models']['index_sha256'])
    check('seven_outer_people',sorted(nested)==people and sorted(f['held_out_participant'] for f in ev['folds'])==people)
    def validate_sequences(sequences,label):
        check('source_set_'+label,{identity(r) for r in sequences}==set(bindings))
        rows=[]
        for recording in sequences:
            key=identity(recording);bound=bindings[key]
            check('target_duration_'+label+'_'+key[2],int(recording['assigned_condition']=='assisted')==bound['target'] and close(recording['source_duration_seconds'],bound['duration']) and recording['target_source']=='assigned_condition')
            rows.append(descriptors(recording))
        return rows
    global_rows=validate_sequences(global_sequences,'global')
    feature_rows={identity(r):r for r in fit['recordings']}
    for row in global_rows:
        saved=feature_rows[row['identity']]
        check('independent_final_features_'+row['identity'][2],saved['eligible']==row['eligible'] and all(close(saved['features'][name],row['features'][name]) for name in FEATURES))
    def model_check(model,rows,name):
        nonlocal max_moment_error,max_gradient
        check('fixed_model_schema_'+name,model['features']==FEATURES and model['modes']==MODES and model['probability_calibrated'] is False and 'C=1' in model['method'])
        usable=[r for r in rows if r['eligible'] and any(finite(v) for v in r['features'].values())]
        counts=Counter(r['person'] for r in usable)
        check('ordered_training_rows_'+name,model['training_recordings']==[list(r['identity']) for r in usable] and model['training_participants']==sorted(counts))
        weights=[1/counts[r['person']] for r in usable]
        check('equal_person_training_weights_'+name,len(weights)==len(model['training_recording_weights']) and all(close(a,b) for a,b in zip(weights,model['training_recording_weights'])))
        means=[];scales=[];enabled=[]
        for feature in FEATURES:
            groups=[[r['features'][feature] for r in usable if r['person']==person and finite(r['features'][feature])] for person in sorted(counts)]
            groups=[g for g in groups if g];mean=statistics.mean(statistics.mean(g) for g in groups) if groups else 0.
            var=statistics.mean(statistics.mean((x-mean)**2 for x in g) for g in groups) if groups else 0.
            means.append(mean);enabled.append(bool(groups) and var>1e-12);scales.append(math.sqrt(var) if enabled[-1] else 1.)
        error=max([abs(a-b) for a,b in zip(means,model['means'])]+[abs(a-b) for a,b in zip(scales,model['scales'])]);max_moment_error=max(max_moment_error,error)
        check('train_only_equal_person_moments_'+name,error<1e-9 and enabled==model['enabled'])
        person_targets={r['person']:r['target'] for r in usable};prior=statistics.mean(person_targets.values())
        check('train_only_prior_'+name,close(prior,model['training_prevalence']))
        gradient=list(model['coefficients'])+[0.];loss=.5*sum(x*x for x in model['coefficients'])
        for row,w in zip(usable,weights):
            x=[((row['features'][feature] if finite(row['features'][feature]) else means[j])-means[j])/scales[j] for j,feature in enumerate(FEATURES) if enabled[j]]
            z=sum(a*b for a,b in zip(x,model['coefficients']))+model['intercept'];residual=w*(sigmoid(z)-row['target'])
            loss+=w*(max(0.,z)+math.log1p(math.exp(-abs(z)))-row['target']*z)
            for j,value in enumerate(x):gradient[j]+=residual*value
            gradient[-1]+=residual
        max_gradient=max(max_gradient,max(abs(x) for x in gradient))
        check('C1_objective_'+name,close(loss,model['optimization_loss'],1e-8))
        check('C1_first_order_stationarity_'+name,max(abs(x) for x in gradient)<1e-4)
    model_check(fit['model'],global_rows,'final')
    final_replays=[{'identity':r['identity'],'probability':replay(fit['model'],r)} for r in global_rows]
    check('final_serialized_model_probability_range',all(p['probability'] is None or finite(p['probability']) and 0<=p['probability']<=1 for p in final_replays))
    prediction_map={identity(r):r for r in ev['recording_predictions']}
    for fold in ev['folds']:
        held=fold['held_out_participant'];sequences=nested[held];rows=validate_sequences(sequences,held)
        train=[r for r in rows if r['person']!=held];test=[r for r in rows if r['person']==held]
        model=fold['model'];check('held_person_absent_'+held,held not in model['training_participants'])
        forbidden={r['source_sha256'] for r in sequences if r['participant_id']==held}
        for recording in sequences:
            for index,window in enumerate(recording['windows']):
                if not any(p is not None for p in window['probabilities'].values()):continue
                provenance=window['prediction_provenance']
                check('nested_stage1_exclusion_'+held+'_'+recording['response_id']+'_'+str(index),held not in provenance['training_participants'] and recording['participant_id'] not in provenance['training_participants'] and not set(provenance['training_recordings'])&(forbidden|{recording['source_sha256']}))
        model_check(model,train,held)
        usable=[r for r in train if r['eligible'] and any(finite(v) for v in r['features'].values())]
        prior=statistics.mean({r['person']:r['target'] for r in usable}.values())
        for row in test:
            saved=prediction_map[row['identity']];value=replay(model,row)
            check('recording_prediction_'+row['identity'][2],close(value,saved['probability'],1e-10) and saved['fold']==held and saved['target']==row['target'] and saved['eligible']==row['eligible'] and close(saved['training_prior_probability'],prior))
            if value is not None:max_replay_error=max(max_replay_error,abs(value-saved['probability']))
    eligible=[r for r in ev['recording_predictions'] if r['eligible']]
    check('84_retained_83_eligible_n7',len(prediction_map)==84 and len(eligible)==83 and ev['coverage']['independent_people']==7)
    short=[r for r in ev['recording_predictions'] if not r['eligible']]
    check('C8CF_null_predeclared',len(short)==1 and short[0]['response_id']=='C8CF761F-6F2A-4421-8A05-1C92B686C057' and short[0]['probability'] is None and short[0]['eligibility_reason']=='no_full_window')
    all_complete=all(finite(r['probability']) for r in eligible)
    check('no_success_only_headline',all_complete or ev['recording_metrics'] is None)
    for field,saved in [('probability',ev['recording_metrics']),('training_prior_probability',ev['recording_training_prior_baseline'])]:
        recomputed=metrics(eligible,field)
        check('independent_recording_metrics_'+field,(saved is None and recomputed is None) or isinstance(saved,dict) and recomputed is not None and all(close(saved[key],value) for key,value in recomputed.items()))
    for person in people:
        records=[r for r in eligible if r['participant_id']==person];saved=next(r for r in ev['person_aggregate_predictions'] if r['participant_id']==person)
        value=statistics.mean(r['probability'] for r in records) if all(finite(r['probability']) for r in records) else None
        check('complete_person_mean_'+person,close(value,saved['probability']) and saved['eligible_recordings']==len(records))
    for field,saved in [('probability',ev['person_aggregate_metrics']),('training_prior_probability',ev['person_training_prior_baseline'])]:
        recomputed=metrics(ev['person_aggregate_predictions'],field,False)
        check('independent_person_metrics_'+field,(saved is None and recomputed is None) or isinstance(saved,dict) and recomputed is not None and all(close(saved[key],value) for key,value in recomputed.items()))
    with (root/'stage2_recording_unit/recording_predictions.csv').open() as stream:csv_rows=list(csv.DictReader(stream))
    check('recording_CSV84_rows',len(csv_rows)==84)
    for row in csv_rows:
        saved=prediction_map[(row['participant_id'],row['response_id'],row['source_sha256'])]
        value=float(row['probability']) if row['probability'] else None
        check('CSV_prediction_'+row['source_sha256'],close(value,saved['probability']))
    return {'status':'pass' if not failures else 'FAIL','checks_total':len(checks),'checks_passed':sum(checks.values()),'failures':failures,
        'model_root':str(root),'model_run_sha256':sha(root/'run.json'),'independent_people':7,'recordings_retained':84,'eligible_recordings':83,
        'max_train_moment_difference':max_moment_error,'max_probability_replay_difference':max_replay_error,'max_C1_gradient_residual':max_gradient,
        'recording_metrics':ev['recording_metrics'],'recording_prior_baseline':ev['recording_training_prior_baseline'],
        'person_aggregate_metrics':ev['person_aggregate_metrics'],'person_prior_baseline':ev['person_training_prior_baseline'],
        'final_model_descriptive_probability_replays':final_replays,'existing_person_model_status':primary['status'],
        'limits':['No fitting, tuning, neural inference, production imports or model-tree mutations.',
                  'Final-model replays are descriptive training-input probabilities, verified against the saved C1 objective/gradient; they are not held-out performance.',
                  'Seven independent people, not83 independent experimental units; probabilities uncalibrated.',
                  'Targets are sealed recorded assignment, not verified actual assistance use.',
                  'The fixed >=.5 positive threshold can create a hard-prior tie artifact; CE/Brier retain their probability interpretation.']}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model_root',nargs='?',type=Path,default=Path('.local-data/models/cohort-seven-person-2026-12-07'))
    parser.add_argument('--output',type=Path,default=Path(__file__).with_name('recording_ml_independent_audit.json'))
    args=parser.parse_args();root=args.model_root.resolve();destination=args.output.resolve()
    if root==destination or root in destination.parents:parser.error('Audit output must remain outside model tree')
    try:result=audit(root)
    except FileNotFoundError as exc:parser.exit(2,str(exc)+'\n')
    destination.parent.mkdir(parents=True,exist_ok=True);destination.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({key:result[key] for key in ['status','checks_total','checks_passed','failures','max_train_moment_difference','max_probability_replay_difference','max_C1_gradient_residual']},indent=2))
    print('Audit: '+str(destination));raise SystemExit(0 if result['status']=='pass' else 1)

if __name__=='__main__':main()
