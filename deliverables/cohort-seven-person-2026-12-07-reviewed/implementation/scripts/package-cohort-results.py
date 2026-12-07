#!/usr/bin/env python3
"""Package completed cohort features/models from their actual saved artifacts.

No extraction or model fitting is performed. Recordings, raw landmark/track data,
source-frame images and pretrained neural weights are never included. Small
fitted logistic models/fold parameters are included as reproducible results.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import csv
import gzip
import hashlib
from itertools import combinations, permutations
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import tempfile
import zipfile


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DEVELOPMENT = "P07"
FORBIDDEN_SUFFIXES = {".mov", ".mp4", ".m4v", ".mkv", ".avi", ".webm", ".wav", ".mp3", ".m4a", ".pth", ".pt", ".onnx", ".task", ".safetensors", ".bin"}
RAW_KEYS = {"face_landmarks", "face_blendshapes", "pose_landmarks", "pose_world_landmarks", "hand_landmarks", "hand_world_landmarks"}
PROTOCOL_MODES = ("taking-in", "remembering", "working-out", "wording", "following", "mixed")
STAGE2_SUFFIXES = ("probability_mean", "probability_std", "consecutive_absolute_change_mean")


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(1024*1024),b""):h.update(block)
    return h.hexdigest()


def strict_json(path):
    return json.loads(Path(path).read_text(),parse_constant=lambda x:(_ for _ in ()).throw(ValueError("Nonfinite JSON constant: "+x)))


def jsonl(path):
    path=Path(path);opener=gzip.open if path.suffix==".gz" else open
    with opener(path,"rt",encoding="utf-8") as stream:
        return [json.loads(line,parse_constant=lambda x:(_ for _ in ()).throw(ValueError("Nonfinite JSON constant: "+x))) for line in stream if line.strip()]


def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+"\n")


def write_csv(path,rows,fields=None):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fields=fields or (list(rows[0]) if rows else [])
    with path.open("w",newline="",encoding="utf-8-sig") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for row in rows:
            writer.writerow({k:json.dumps(v,ensure_ascii=False,sort_keys=True) if isinstance(v,(dict,list)) else v for k,v in row.items()})


def check(condition,message):
    if not condition:raise ValueError(message)


def identity(row):
    return row["source_sha256"],row["start"],row["end"]


def seal_inputs(features,models):
    paths=[features/name for name in ('run.json','feature_dictionary.json','all_source_windows.jsonl.gz','ml/feature_selection.json')]
    paths += model_package_files(models,strict_json(models/'run.json'))
    return {str(p):sha(p) for p in paths if p.is_file()}


def verify_input_seals(seals):
    check(all(Path(path).is_file() and sha(path)==digest for path,digest in seals.items()),'An input artifact changed after the initial validation snapshot')


def model_package_files(models,run):
    """Only declared program outputs; unknown JSON/GZ files fail closed."""
    names=('run.json','stage1_feature_policy.json','stage2_mode_policy.json','recording_probability_sequences.jsonl.gz',
           'recording_sequence_features.jsonl.gz','recording_sequence_features.csv','stage2_result.json',
           'stage2_evaluation.json','stage2_nested_stage1_inputs.json',
           'stage1/model.json','stage1/evaluation.json','stage1/oof_probabilities.jsonl.gz','stage1/oof_probabilities.csv',
           'stage1/final_model_probabilities.jsonl.gz','stage1/final_model_probabilities.csv',
           'recording-unit-policy.md','stage2_recording_unit/final_fit.json','stage2_recording_unit/evaluation.json',
           'stage2_recording_unit/recording_predictions.csv','stage2_recording_unit/person_aggregate_predictions.csv',
           'labels/temporal_label_schema.json','labels/sources_recordings.json','labels/temporal_all_source_windows.jsonl.gz',
           'labels/temporal_training_windows.jsonl.gz','labels/temporal_label_support.json','labels/temporal_labels_result.json')
    paths={models/name for name in names if (models/name).is_file()}
    index_path=models/'nested_stage1_models/index.json'
    if index_path.is_file():
        paths.add(index_path);index=strict_json(index_path)
        relative_names=[index['row_mapping_file']]
        relative_names += [g['model_file'] for fold in index['outer_folds'].values() for g in fold['generators']]
        for name in relative_names:
            relative=Path(name);check(not relative.is_absolute() and '..' not in relative.parts,'Unsafe persisted nested-model path')
            path=index_path.parent/relative;check(path.is_file() and not path.is_symlink(),'Persisted nested-model file missing/linked')
            paths.add(path)
    declared=run.get('figure');declared=declared.get('path') if isinstance(declared,dict) else declared
    if isinstance(declared,str):
        path=Path(declared).resolve();check(models in path.parents and path.suffix.lower()=='.png','Declared timeline must be an official PNG inside the model output')
        for p in (path,path.with_suffix('.pdf')):
            if p.is_file():paths.add(p)
    return sorted(paths)


def package_code_fingerprint(directory):
    digest=hashlib.sha256()
    for p in sorted(directory.glob("*.py")):
        digest.update(p.name.encode());digest.update(p.read_bytes())
    return digest.hexdigest()


def contains_raw_keys(value):
    if isinstance(value,dict):return bool(set(value)&RAW_KEYS) or any(contains_raw_keys(v) for v in value.values())
    if isinstance(value,list):return any(contains_raw_keys(v) for v in value)
    return False


def score(rows,label,prior=False):
    """Equal recording total weight, retaining every eligible row or no score."""
    eligible=[r for r in rows if finite(r.get("targets",{}).get(label))]
    if not eligible:return None
    key="training_prior_probabilities" if prior else "probabilities"
    if any(not finite(r.get(key,{}).get(label)) for r in eligible):return None
    counts=Counter(r["source_sha256"] for r in eligible)
    ce=brier=tp=fp=tn=fn=total=0.
    for row in eligible:
        y=row["targets"][label];p=row[key][label];weight=1/counts[row["source_sha256"]]
        check(0<=y<=1 and 0<=p<=1,"Targets/probabilities must be in[0,1]")
        safe=min(1-1e-15,max(1e-15,p))
        ce+=weight*(-y*math.log(safe)-(1-y)*math.log1p(-safe))
        brier+=weight*(y*(1-p)**2+(1-y)*p**2);total+=weight
        if y>=.5 and p>=.5:tp+=weight
        elif y<.5 and p>=.5:fp+=weight
        elif y<.5 and p<.5:tn+=weight
        else:fn+=weight
    sensitivity=tp/(tp+fn) if tp+fn else None;specificity=tn/(tn+fp) if tn+fp else None
    return {"soft_cross_entropy":ce/total,"expected_brier":brier/total,
            "f1_at_half":2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
            "balanced_accuracy_at_half":(sensitivity+specificity)/2 if sensitivity is not None and specificity is not None else None,
            "eligible_windows":len(eligible),"eligible_recordings":len(counts)}


def strict_macro(values):
    if not values or any(value is None for value in values):return None
    keys=("soft_cross_entropy","expected_brier","f1_at_half","balanced_accuracy_at_half")
    return {key:statistics.mean(v[key] for v in values) if all(v[key] is not None for v in values) else None for key in keys}


def close(actual,expected,message):
    check(finite(actual) and finite(expected) and abs(actual-expected)<1e-9,message)


def value_sha256(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def nested_path(root,name):
    path=Path(name);check(not path.is_absolute() and '..' not in path.parts,'Unsafe nested model path')
    path=root/path;check(path.is_file() and not path.is_symlink(),'Nested model file is missing or linked')
    return path


def stage1_label_prediction(model,features,label):
    trained=model['models'][label];names=model['feature_names']
    if trained['status']!='supported':
        return None,trained['status'],{'reason':trained['reason'],'all_informative_inputs_missing':None,'missing_features':None}
    pre=trained['preprocessing'];enabled=pre['enabled']
    check(len(names)==len(pre['means'])==len(pre['scales'])==len(enabled) and sum(enabled)==len(trained['coefficients']),'Persisted Stage1 parameter dimensions differ')
    check(all(type(v) is bool for v in enabled) and all(finite(v) for v in pre['means']+pre['scales']+trained['coefficients']+[trained['intercept']]) and all(s>0 for s in pre['scales']),'Invalid persisted Stage1 transform')
    missing=[name for name in names if not finite(features.get(name))]
    no_input=not any(on and finite(features.get(name)) for name,on in zip(names,enabled))
    values=[((features[name] if finite(features.get(name)) else pre['means'][i])-pre['means'][i])/pre['scales'][i] for i,name in enumerate(names) if enabled[i]]
    z=trained['intercept']+sum(a*b for a,b in zip(values,trained['coefficients']))
    probability=None if no_input else 1/(1+math.exp(-z)) if z>=0 else math.exp(z)/(1+math.exp(z))
    return probability,'abstained_missing_inputs' if no_input else 'supported',{
        'all_informative_inputs_missing':no_input,'missing_features':missing,
        'imputed_feature_count':sum(on and name in missing for name,on in zip(names,enabled)),
        'used_training_prior_as_prediction':False}


def validate_nested_generators(models,run,stage1_model,nested):
    """Replay saved Stage1 generators; never fit a new model or select labels."""
    declaration=run.get('stage2',{}).get('nested_stage1_models')
    if declaration is None:
        return {'status':'not_available','all_nested_generator_replay_established':False,
                'limitation':'No generating-model artifact was declared; nested provenance assertions and Stage2 replay alone do not replay Stage1.'}
    root=models/'nested_stage1_models';index_path=root/'index.json';index=strict_json(index_path)
    check(sha(index_path)==declaration['index_sha256'],'Nested generator index differs from model run binding')
    check(index['schema_version']=='nested-stage1-generators-v1' and index['persistence_only'] is True and index['additional_fits']==0,'Unexpected nested generator schema/fit declaration')
    check(index['feature_names']==stage1_model['feature_names'] and index['labels']==stage1_model['labels'],'Nested generator feature/label schema differs from Stage1')
    check(index['features_sha256']==declaration['features_sha256']==value_sha256(index['feature_names']),'Nested feature-list hash differs')
    prepared=jsonl(models/'labels/temporal_training_windows.jsonl.gz')
    rows=[{**r,'targets':r['target_fractions'],'assessable':r['target_masks']} for r in prepared]
    check(index['input_rows_sha256']==declaration['input_rows_sha256']==value_sha256(rows),'Nested model input-row hash differs')
    mapping_path=nested_path(root,index['row_mapping_file']);check(sha(mapping_path)==index['row_mapping_sha256'],'Nested input mapping hash differs')
    mapping=jsonl(mapping_path);check(len(mapping)==len(rows),'Nested input mapping length differs')
    keys=('row_id','participant_id','response_id','source_sha256','start','end')
    for i,(mapped,row) in enumerate(zip(mapping,rows)):
        check(mapped['input_row']==i and all(mapped.get(k)==row.get(k) for k in keys),'Nested input mapping reordered source rows')
        for key in ('features','targets','assessable'):check(mapped[key+'_sha256']==value_sha256(row[key]),'Nested mapped '+key+' hash differs')
    people={r['participant_id'] for r in rows};check(set(index['outer_folds'])==set(nested)==people,'Nested generator outer people differ')
    checked_models=checked_probabilities=checked_missing=0
    for held,outer in index['outer_folds'].items():
        check(outer['outer_heldout_participant']==held,'Nested outer person declaration differs')
        generators=outer['generators'];by_id={g['generator_id']:g for g in generators}
        check(len(by_id)==len(generators) and set(outer['prediction_generator_by_participant'])==people,'Nested generator IDs/person assignment are incomplete or duplicate')
        projected={r['source_sha256']:r for r in nested[held]};source_windows={
            (r['source_sha256'],w['start'],w['end']):w for r in nested[held] for w in r['windows']}
        visited=[]
        for g in generators:
            train_indices=g['training_input_rows'];test_indices=g['prediction_input_rows']
            check(all(type(i) is int and 0<=i<len(rows) for i in train_indices+test_indices) and len(set(train_indices))==len(train_indices) and len(set(test_indices))==len(test_indices),'Invalid nested generator row indices')
            train=[rows[i] for i in train_indices];testing=[rows[i] for i in test_indices]
            train_people={r['participant_id'] for r in train};test_people={r['participant_id'] for r in testing}
            train_sources={r['source_sha256'] for r in train};test_sources={r['source_sha256'] for r in testing}
            outer_sources={r['source_sha256'] for r in rows if r['participant_id']==held}
            check(outer_sources==set(outer['outer_heldout_recordings']) and held not in train_people and not train_people&test_people and not train_sources&(test_sources|outer_sources),'Nested generating model leaked outer/self person or source')
            for key,value in [('training_participants',train_people),('held_out_participants',test_people),('training_recordings',train_sources),('held_out_recordings',test_sources)]:check(set(g[key])==value,'Nested generator row/identity declaration differs: '+key)
            expected_train=[i for i,r in enumerate(rows) if r['participant_id']!=held and r['participant_id'] not in test_people]
            check(train_indices==expected_train,'Nested generator fit population/order differs from declared person exclusion')
            check(all(outer['prediction_generator_by_participant'][p]==g['generator_id'] for p in test_people),'Nested person-to-generator mapping differs')
            path=nested_path(root,g['model_file']);check(sha(path)==g['model_sha256'],'Persisted nested model hash differs')
            model=strict_json(path);check(model['feature_names']==index['feature_names'] and model['labels']==index['labels'] and model['training_row_count']==len(train) and set(model['training_recordings'])==train_sources,'Persisted nested model schema/training population differs')
            check(set(model['models'])==set(index['labels']),'Persisted nested model silently omitted a label channel')
            for label,trained in model['models'].items():
                eligible=[i for i,r in enumerate(train) if r.get('assessable',{}).get(label) is True and finite(r['targets'].get(label))]
                check(trained['training_rows']==eligible,'Nested per-label fit indices differ from exact assessable training rows')
            for row in testing:
                window=source_windows.get(identity(row));check(window is not None,'Persisted generator prediction row has no nested sequence window')
                check(row['source_sha256'] in projected,'Nested generator prediction source is missing')
                for label in PROTOCOL_MODES:
                    probability,status,input_status=stage1_label_prediction(model,row['features'],label)
                    actual=window['probabilities'][label]
                    if probability is None:check(actual is None,'Unsupported/all-missing nested Stage1 output acquired a probability');checked_missing+=1
                    else:close(actual,probability,'Nested Stage1 probability differs from persisted generating model');checked_probabilities+=1
                    check(window['label_status'].get(label)==status and window['input_status'].get(label)==input_status,'Nested Stage1 support/input status differs from persisted model replay')
            visited+=test_indices;checked_models+=1
        check(len(visited)==len(rows) and set(visited)==set(range(len(rows))),'Nested generators do not predict every source row exactly once')
    return {'status':'passed','all_nested_generator_replay_established':True,'generating_models':checked_models,
            'numeric_probability_cells_replayed':checked_probabilities,'missing_probability_cells_checked':checked_missing,
            'outer_people':len(people),'source_input_rows':len(rows),'generator_label_channels':len(stage1_model['labels']),
            'compared_probability_channels':list(PROTOCOL_MODES),'scope':'Saved full-schema nested Stage1 models replayed against the six-mode projected nested trajectories; global raw sequences retain all source labels. No refitting.'}


def validate_assignment_bindings(feature_run,run,models,sequences,rows):
    """Bind even zero-window sources to sealed assignment/source metadata."""
    sources=strict_json(models/'labels/sources_recordings.json')
    check(sources==run['label_preparation']['sources_recordings'],'Saved assignment sources differ from model-run preparation')
    by_source={r['source_sha256']:r for r in sources};entries={r['source_sha256']:r for r in feature_run['recordings']}
    check(len(by_source)==len(sources) and len(entries)==len(feature_run['recordings']) and set(by_source)==set(entries),'Prepared assignment source population differs from feature sources')
    seals={};files=[];recovered=[];audio_recovered=[]
    for digest,source in by_source.items():
        entry=entries[digest];parent=Path(entry['parent_receipt']);check(parent.is_file() and not parent.is_symlink() and sha(parent)==entry['parent_receipt_sha256'],'Assignment parent receipt changed')
        receipt=strict_json(parent);manifest_path=parent.parent/'derived_manifest.json'
        check(manifest_path.is_file() and not manifest_path.is_symlink(),'Assignment artifact seal is missing or linked')
        manifest=strict_json(manifest_path)
        check(manifest.get('format')=='interview-derived-artifacts-v1','Assignment parent lacks artifact seal')
        values={}
        names=['qa/quality_report.json','expanded/quality.json','media.json']
        if receipt.get('source_timing_recovery') is not None:names.append('source_timing_recovery.json')
        if receipt.get('audio_timestamp_recovery') is not None:names+=['audio_timestamp_recovery.json','raw_visual_reuse.json','reused_visual_parent_receipt.json']
        for name in names:
            path=parent.parent/name;record=manifest.get('files',{}).get(name)
            check(isinstance(record,dict) and path.is_file() and not path.is_symlink() and path.stat().st_size==record.get('size') and sha(path)==record.get('sha256'),'Sealed assignment metadata changed: '+name)
            values[name]=strict_json(path);seals[str(path)]=sha(path)
            files.append({'source':str(path),'destination':digest+'/'+name})
        qa=values['qa/quality_report.json'];context=values['expanded/quality.json'].get('source_metadata');reference=qa.get('export_reference')
        if receipt.get('source_timing_recovery') is not None:
            recovery=receipt['source_timing_recovery'];media=values['media.json']
            check(recovery==values['source_timing_recovery.json']==qa.get('source_timing_recovery')==media.get('source_timing_recovery'),'Sealed recovery proof copies differ')
            check(recovery.get('source_sha256')==digest and recovery.get('no_source_bytes_changed') is True and recovery.get('no_clock_shift') is True and media['status']==recovery['original_media_status']=='fail' and media['issues']==recovery['original_media_issues'] and media.get('processing_admissible') is True,'Timing recovery must preserve the original source failure/clock')
            recovered.append(digest)
        if receipt.get('audio_timestamp_recovery') is not None:
            audio=receipt['audio'];block=receipt['audio_timestamp_recovery'];reuse=receipt.get('raw_visual_reuse')
            check(block==values['audio_timestamp_recovery.json']==qa.get('audio_timestamp_recovery')==audio.get('metadata',{}).get('audio_timestamp_recovery'),'Sealed audio timestamp recovery proof copies differ')
            check(block['source_sha256']==digest and block['valid_intervals']==audio['valid_intervals'] and block['no_clock_shift'] is True and block['no_source_bytes_changed'] is True and block['zero_padding_is_known_missing_not_observed_silence'] is True,'Audio padding/exposure proof differs from actual source audio')
            for a,b in block['invalid_source_intervals']:
                check(all(y<=a+1e-10 or x>=b-1e-10 for x,y in audio['valid_intervals']),'Known missing audio padding entered valid exposure')
            check(reuse==values['raw_visual_reuse.json']==qa.get('raw_visual_reuse') and reuse['visual_and_openface_nn_rerun'] is False,'Visual inference reuse is not consistently sealed')
            parent_copy=parent.parent/'reused_visual_parent_receipt.json'
            check(sha(parent_copy)==reuse['parent_receipt_sha256'] and values['reused_visual_parent_receipt.json']['audio']['status']==reuse['parent_original_audio_status']=='unavailable','Failed parent flags/proof were not preserved')
            for file in reuse['copied_raw_files']:
                relative=Path(file['relative_file'])
                check(not relative.is_absolute() and '..' not in relative.parts and relative.parts[0] in {'visual','openface'},'Unsafe visual reuse proof path')
                path=parent.parent/relative;record=manifest['files'].get(file['relative_file'])
                check(isinstance(record,dict) and record['sha256']==file['source_sha256']==file['copied_sha256']==sha(path),'Reused visual/OpenFace file bytes differ from sealed parent proof')
            audio_recovered.append(digest)
        check(isinstance(reference,dict) and isinstance(context,dict),'Assignment source lacks sealed response context')
        check(qa.get('source')==receipt.get('source') and reference==receipt.get('export_reference') and receipt['source']['sha256']==digest,'Sealed assignment source identity differs from parent')
        for key in ('participant_id','response_id','question_id','role','archive','relative_file'):
            check(context.get(key)==reference.get(key),'Sealed assignment context differs from source identity: '+key)
        for key in ('participant_id','response_id','question_id','role'):
            check(source.get(key)==reference.get(key),'Prepared assignment source differs from sealed parent: '+key)
        for key in ('assigned_condition','assignment_source'):
            check(source.get(key)==context.get(key),'Prepared assignment differs from sealed parent context: '+key)
        check(source['eligible_interview_training']==(reference['role']=='interview'),'Interview eligibility differs from sealed source role')
        reports=receipt.get('participant_reports');check(isinstance(reports,list) and context.get('participant_reports_sha256')==value_sha256(reports),'Participant reference reports differ from sealed source context')
        expected_proof={'parent_receipt':str(parent.resolve()),'parent_receipt_sha256':sha(parent),
                        'source_qa_sha256':sha(parent.parent/'qa/quality_report.json'),'sealed_context_sha256':sha(parent.parent/'expanded/quality.json'),
                        'participant_reports_sha256':value_sha256(reports)}
        check(source.get('provenance')==expected_proof,'Prepared assignment source proof differs from the sealed source')
        close(entry['duration_seconds'],values['media.json']['container_duration_seconds'],'Feature source duration differs from sealed media metadata')
        seals[str(parent)]=sha(parent);seals[str(manifest_path)]=sha(manifest_path)
        files.append({'source':str(manifest_path),'destination':digest+'/derived_manifest.json'})
    interview={h:r for h,r in by_source.items() if r['eligible_interview_training']}
    check(len(sequences)==len(interview) and {r['source_sha256'] for r in sequences}==set(interview),'Sequences must retain all interview sources, including empty short recordings')
    empty=[]
    for sequence in sequences:
        digest=sequence['source_sha256'];source=interview[digest]
        for key in ('participant_id','response_id','question_id','role','assigned_condition','assignment_source'):
            check(sequence.get(key)==source.get(key),'Sequence identity/assignment differs from sealed prepared source: '+key)
        check(sequence.get('provenance')==source.get('provenance'),'Sequence source proof differs from sealed prepared source')
        check(sequence.get('target_source')=='assigned_condition' and source['assigned_condition'] in {'assisted','unassisted'},'Stage2 target must be the sealed recorded assignment')
        if sequence.get('target') is not None:check(sequence['target']==int(source['assigned_condition']=='assisted'),'Sequence target conflicts with sealed assignment')
        expected=[(r['start'],r['end']) for r in rows if r['source_sha256']==digest]
        check([(w['start'],w['end']) for w in sequence['windows']]==expected,'Interview sequence windows differ from source feature grid')
        end=max((b for _,b in expected),default=0.);duration=entries[digest]['duration_seconds']
        if 'source_duration_seconds' in sequence or run.get('stage2_recording_unit') is not None:
            close(sequence.get('source_duration_seconds'),duration,'Recording eligibility duration differs from sealed source metadata')
        expected_tail=[[end,duration]] if duration>end+1e-6 else []
        check(sequence.get('unmodeled_source_intervals',[])==expected_tail,'Unmodeled source tail differs from complete five-second grid')
        if not expected:
            check(0<duration<5+1e-6 and entries[digest]['full_five_second_windows']==0,'An empty sequence must be a retained short source, not silently discarded model data')
            empty.append(digest)
    return {'status':'passed','source_count':len(sources),'interview_sources':len(interview),'interview_sources_with_full_windows':len(interview)-len(empty),'empty_interview_sources':empty,'timing_recovered_sources':recovered,'audio_timestamp_recovered_sources':audio_recovered,
            'assignment_boundary':'Recorded assigned condition/source bound to sealed parent metadata, not verified actual use.',
            '_seals':seals,'_files':files}


def sequence_predictors(recording,modes):
    """Independently replay the three predeclared probability descriptors."""
    result={}
    for label in modes:
        observed=[(w['probabilities'].get(label),w['end']-w['start']) for w in recording['windows'] if finite(w['probabilities'].get(label))]
        seconds=sum(d for _,d in observed)
        mean=sum(p*d for p,d in observed)/seconds if seconds else None
        sd=math.sqrt(max(0.,sum(d*(p-mean)**2 for p,d in observed)/seconds)) if seconds else None
        changes=[abs(b['probabilities'][label]-a['probabilities'][label])
                 for a,b in zip(recording['windows'],recording['windows'][1:])
                 if abs(a['end']-b['start'])<=1e-6 and a.get('region_id')==b.get('region_id')
                 and finite(a['probabilities'].get(label)) and finite(b['probabilities'].get(label))]
        for suffix,value in zip(STAGE2_SUFFIXES,(mean,sd,statistics.mean(changes) if changes else None)):
            result[label+'.'+suffix]=value
    return result


def person_predictors(recordings,modes):
    groups=defaultdict(list)
    for recording in recordings:groups[recording['participant_id']].append(sequence_predictors(recording,modes))
    return {person:{name:statistics.mean(values) if (values:=[r[name] for r in rows if finite(r[name])]) else None
                    for name in rows[0]} for person,rows in groups.items()}


def replay_logistic(model,person_values,training_values,expected_features,expected_modes):
    """Check serialized transformations and replay without refitting any model."""
    names=model['features'];enabled=model['enabled']
    check(names==expected_features and model['labels']==list(expected_modes),'Stage2 model changed the fixed predictor/mode policy')
    check(len(names)==len(model['means'])==len(model['scales'])==len(enabled),'Stage2 transform dimensions differ')
    check(all(type(v) is bool for v in enabled) and sum(enabled)==len(model['coefficients']),'Stage2 coefficient dimensions differ')
    check(all(finite(v) for v in model['means']+model['scales']+model['coefficients']+[model['intercept']]),'Nonfinite Stage2 parameters')
    check(set(model['training_participants'])==set(training_values),'Stage2 training participant declaration differs')
    for i,name in enumerate(names):
        observed=[row[name] for row in training_values.values() if finite(row[name])]
        mean=statistics.mean(observed) if observed else 0.
        sd=math.sqrt(statistics.mean((v-mean)**2 for v in observed)) if observed else 0.
        close(model['means'][i],mean,'Stage2 training-only imputation mean differs')
        close(model['scales'][i],sd if sd>1e-12 else 1.,'Stage2 training-only scale differs')
        check(enabled[i]==bool(observed and sd>1e-12),'Stage2 enabled mask differs from training variation')
    if not any(active and finite(person_values[name]) for active,name in zip(enabled,names)):return None
    z=[((person_values[name] if finite(person_values[name]) else model['means'][i])-model['means'][i])/model['scales'][i]
       for i,name in enumerate(names) if enabled[i]]
    logit=model['intercept']+sum(a*b for a,b in zip(z,model['coefficients']))
    return 1/(1+math.exp(-logit)) if logit>=0 else math.exp(logit)/(1+math.exp(logit))


def binary_person_metrics(predictions,key='probability'):
    """Every declared person or no headline; equal weight per person."""
    if not predictions or any(not finite(r.get(key)) for r in predictions):return None
    for row in predictions:check(row['target'] in (0,1) and 0<=row[key]<=1,'Invalid person-level target/probability')
    tp=sum(r['target']==1 and r[key]>=.5 for r in predictions);tn=sum(r['target']==0 and r[key]<.5 for r in predictions)
    fp=sum(r['target']==0 and r[key]>=.5 for r in predictions);fn=sum(r['target']==1 and r[key]<.5 for r in predictions)
    sens=tp/(tp+fn) if tp+fn else None;spec=tn/(tn+fp) if tn+fp else None
    return {'people_scored':len(predictions),'people_total':len(predictions),'confusion':dict(tp=tp,tn=tn,fp=fp,fn=fn),
            'accuracy':(tp+tn)/len(predictions),'sensitivity':sens,'specificity':spec,
            'balanced_accuracy':(sens+spec)/2 if sens is not None and spec is not None else None,
            'brier_score':statistics.mean((r[key]-r['target'])**2 for r in predictions),
            'cross_entropy':statistics.mean(-r['target']*math.log(min(1-1e-15,max(1e-15,r[key])))-(1-r['target'])*math.log1p(-min(1-1e-15,max(1e-15,r[key]))) for r in predictions)}


def recording_predictors(recordings):
    rows=[]
    for source in recordings:
        duration=source['source_duration_seconds'];check(finite(duration) and duration>0,'Recording-unit source duration must be explicit')
        expected=[(i*5.,(i+1)*5.) for i in range(math.floor((duration+1e-7)/5))]
        complete=[(round(w['start'],7),round(w['end'],7)) for w in source['windows']]==expected
        values=sequence_predictors(source,PROTOCOL_MODES) if complete else {m+'.'+s:None for m in PROTOCOL_MODES for s in STAGE2_SUFFIXES}
        rows.append({'participant_id':source['participant_id'],'response_id':source['response_id'],'source_sha256':source['source_sha256'],
                     'source_duration_seconds':duration,'target':int(source['assigned_condition']=='assisted'),'target_source':'assigned_condition',
                     'eligible':duration>=5-1e-7,'eligibility_reason':None if duration>=5-1e-7 else 'no_full_window',
                     'features':values,'input_status':{'source_grid_complete':complete,'observed_full_windows':len(source['windows']),
                         'expected_full_windows':len(expected),'available_sequence_features':sum(finite(v) for v in values.values()),'quality_is_predictor':False}})
    return rows


def recording_model_replay(model,rows,train):
    names=[m+'.'+s for m in PROTOCOL_MODES for s in STAGE2_SUFFIXES]
    usable=[r for r in train if r['eligible'] and any(finite(v) for v in r['features'].values())]
    counts=Counter(r['participant_id'] for r in usable)
    check(model['features']==names and model['modes']==list(PROTOCOL_MODES),'Recording model changed the fixed six/18 input policy')
    check(model['training_recordings']==[[r[k] for k in ('participant_id','response_id','source_sha256')] for r in usable] and set(model['training_participants'])==set(counts),'Recording model training identities/order differ')
    check(len(model['training_recording_weights'])==len(usable),'Recording training-weight dimensions differ')
    for row,weight in zip(usable,model['training_recording_weights']):close(weight,1/counts[row['participant_id']],'Recording model must give each training person total weight1')
    targets={r['participant_id']:r['target'] for r in usable};prior=statistics.mean(targets.values())
    close(model['training_prevalence'],prior,'Recording model training-person prior differs')
    enabled=model['enabled'];check(len(names)==len(enabled)==len(model['means'])==len(model['scales']) and sum(enabled)==len(model['coefficients']),'Recording model parameter dimensions differ')
    check(all(type(v) is bool for v in enabled) and all(finite(v) for v in model['means']+model['scales']+model['coefficients']+[model['intercept']]),'Nonfinite/invalid recording model parameters')
    for i,name in enumerate(names):
        groups=[[r['features'][name] for r in usable if r['participant_id']==p and finite(r['features'][name])] for p in sorted(counts)]
        groups=[g for g in groups if g];mean=statistics.mean(statistics.mean(g) for g in groups) if groups else 0.
        var=statistics.mean(statistics.mean((v-mean)**2 for v in g) for g in groups) if groups else 0.
        close(model['means'][i],mean,'Recording model used different training-only equal-person observed means')
        close(model['scales'][i],math.sqrt(var) if var>1e-12 else 1.,'Recording model used different training-only equal-person observed scales')
        check(enabled[i]==bool(groups and var>1e-12),'Recording enabled-feature mask differs')
    predictions=[]
    for row in rows:
        missing=[n for n,on in zip(names,enabled) if on and not finite(row['features'][n])]
        available=any(on and finite(row['features'][n]) for n,on in zip(names,enabled))
        probability=None
        if row['eligible'] and available:
            values=[((row['features'][n] if finite(row['features'][n]) else model['means'][i])-model['means'][i])/model['scales'][i] for i,n in enumerate(names) if enabled[i]]
            z=model['intercept']+sum(a*b for a,b in zip(values,model['coefficients']))
            probability=1/(1+math.exp(-z)) if z>=0 else math.exp(z)/(1+math.exp(z))
        predictions.append({'probability':probability,'imputed_features':missing if row['eligible'] else []})
    return predictions


def weighted_assignment_metrics(rows,field='probability',*,person_balanced=True):
    if not rows or any(not finite(r.get(field)) for r in rows):return None
    counts=Counter(r['participant_id'] for r in rows);total=ce=bs=tp=tn=fp=fn=0.
    for row in rows:
        y=row['target'];p=row[field];check(y in (0,1) and 0<=p<=1,'Invalid assignment score')
        weight=1/counts[row['participant_id']] if person_balanced else 1.;total+=weight
        safe=min(1-1e-15,max(1e-15,p));ce+=weight*(-y*math.log(safe)-(1-y)*math.log1p(-safe));bs+=weight*(p-y)**2
        if y and p>=.5:tp+=weight
        elif not y and p<.5:tn+=weight
        elif y:fn+=weight
        else:fp+=weight
    recall=tp/(tp+fn) if tp+fn else None;specificity=tn/(tn+fp) if tn+fp else None
    return {'soft_cross_entropy':ce/total,'brier_score':bs/total,'accuracy':(tp+tn)/total,
            'precision':tp/(tp+fp) if tp+fp else None,'recall':recall,'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
            'specificity':specificity,'balanced_accuracy':(recall+specificity)/2 if recall is not None and specificity is not None else None,
            'confusion':{'tp':tp,'tn':tn,'fp':fp,'fn':fn},'recordings_or_people_scored':len(rows),'independent_people':len(counts)}


def check_assignment_metrics(actual,expected):
    if expected is None:check(actual is None,'Incomplete recording/person predictions acquired a headline');return
    check(actual is not None,'Complete recording/person scores lost their metric report')
    for key,value in expected.items():
        if isinstance(value,dict):
            for k,v in value.items():close(actual[key][k],v,'Recording/person confusion arithmetic differs')
        elif value is None:check(actual[key] is None,'Undefined recording/person metric became numeric')
        else:close(actual[key],value,'Recording/person metric arithmetic differs: '+key)


def validate_recording_stage2(models,run,sequences,development):
    declaration=run.get('stage2_recording_unit')
    if declaration is None:return {'status':'not_declared','recording_predictions':[],'person_predictions':[]}
    fit=strict_json(models/'stage2_recording_unit/final_fit.json');evaluation=strict_json(models/'stage2_recording_unit/evaluation.json')
    check(sha(models/'recording-unit-policy.md')==declaration['policy_sha256'],'Recording-unit pre-fit policy hash differs')
    check(evaluation['status']==declaration['status'] and fit['status']==declaration['final_fit_status'],'Recording-unit status differs from model run')
    check(evaluation['coverage']==declaration['coverage'] and evaluation['recording_metrics']==declaration['recording_metrics'] and evaluation['person_aggregate_metrics']==declaration['person_aggregate_metrics'],'Recording-unit run/evaluation summaries differ')
    expected_features=[m+'.'+s for m in PROTOCOL_MODES for s in STAGE2_SUFFIXES]
    check(fit['features']==evaluation['features']==expected_features and evaluation['modes']==list(PROTOCOL_MODES),'Recording-unit schema differs from fixed six/18 policy')
    rows=recording_predictors(sequences);check(fit['recordings']==rows,'Final recording-unit feature inputs/eligibility differ from source trajectories')
    if fit.get('model'):recording_model_replay(fit['model'],rows,rows)
    predictions=evaluation['recording_predictions'];ids=lambda row:(row['participant_id'],row['response_id'],row['source_sha256'])
    check([ids(r) for r in predictions]==[ids(r) for r in rows],'Recording evaluation reordered/dropped original sources')
    by_id={ids(r):r for r in predictions}
    for row,predicted in zip(rows,predictions):
        check(all(predicted.get(k)==v for k,v in row.items() if k!='features'),'Recording prediction source/target/eligibility differs')
        check(predicted['prediction']==(int(predicted['probability']>=.5) if finite(predicted['probability']) else None),'Recording prediction threshold differs')
        if not row['eligible']:check(predicted['probability'] is None and predicted['abstention_reason']=='no_full_window','Short recording acquired an assistance probability')
    nested_path=models/'stage2_nested_stage1_inputs.json';folds=evaluation['folds'];people={r['participant_id'] for r in rows}
    if folds:
        nested=strict_json(nested_path);check(len(folds)==len(people) and {f['held_out_participant'] for f in folds}==people,'Recording-unit outer folds are incomplete or duplicate')
        for fold in folds:
            held=fold['held_out_participant'];native=recording_predictors(nested[held]);train=[r for r in native if r['participant_id']!=held];test=[r for r in native if r['participant_id']==held]
            usable=[r for r in train if r['eligible'] and any(finite(v) for v in r['features'].values())]
            train_targets={r['participant_id']:r['target'] for r in usable};prior=statistics.mean(train_targets.values()) if train_targets else None
            replay=recording_model_replay(fold['model'],test,train) if fold.get('model') else [{'probability':None,'imputed_features':[]} for _ in test]
            for row,expected in zip(test,replay):
                actual=by_id[ids(row)];check(actual['fold']==held,'Recording prediction attributed to wrong held-out person')
                if expected['probability'] is None:check(actual['probability'] is None,'Missing/unsupported recording acquired a probability')
                else:close(actual['probability'],expected['probability'],'Recording probability differs from saved nested fold model')
                if prior is None:check(actual['training_prior_probability'] is None,'Recording fold acquired an undefined prior')
                else:close(actual['training_prior_probability'],prior,'Recording fold-matched person prior differs')
                check(actual['imputed_features']==expected['imputed_features'] and actual['imputed_feature_count']==len(expected['imputed_features']),'Recording missing-input transform audit differs')
    person_predictions=[]
    for person in sorted(people):
        items=[r for r in predictions if r['participant_id']==person];eligible=[r for r in items if r['eligible']]
        ready=bool(eligible) and all(finite(r['probability']) for r in eligible);prior_ready=bool(eligible) and all(finite(r['training_prior_probability']) for r in eligible)
        value=statistics.mean(r['probability'] for r in eligible) if ready else None
        person_predictions.append({'participant_id':person,'target':items[0]['target'],'eligible':bool(eligible),'recordings_total':len(items),'eligible_recordings':len(eligible),'predicted_eligible_recordings':sum(finite(r['probability']) for r in eligible),'probability':value,'prediction':int(value>=.5) if value is not None else None,'training_prior_probability':statistics.mean(r['training_prior_probability'] for r in eligible) if prior_ready else None,'abstention_reason':None if ready else 'no_full_window_recordings' if not eligible else 'incomplete_eligible_recording_predictions','probability_calibrated':False})
    check(evaluation['person_aggregate_predictions']==person_predictions,'Recording-model person aggregation differs')
    eligible=[r for r in predictions if r['eligible']];eligible_people=[r for r in person_predictions if r['eligible']]
    complete=bool(folds) and bool(eligible) and all(finite(r['probability']) for r in eligible)
    reports={'all_people':{'recording_metrics':weighted_assignment_metrics(eligible) if complete else None,
                         'recording_fold_prior':weighted_assignment_metrics(eligible,'training_prior_probability') if folds else None,
                         'person_metrics':weighted_assignment_metrics(eligible_people,person_balanced=False) if complete else None,
                         'person_fold_prior':weighted_assignment_metrics(eligible_people,'training_prior_probability',person_balanced=False) if folds else None}}
    for saved,key in [('recording_metrics','recording_metrics'),('recording_training_prior_baseline','recording_fold_prior'),('person_aggregate_metrics','person_metrics'),('person_training_prior_baseline','person_fold_prior')]:check_assignment_metrics(evaluation.get(saved),reports['all_people'][key])
    subset=[r for r in eligible if r['participant_id'] not in development];subset_people=[r for r in eligible_people if r['participant_id'] not in development]
    reports['new_people_only']={'recording_metrics':weighted_assignment_metrics(subset),'recording_fold_prior':weighted_assignment_metrics(subset,'training_prior_probability'),'person_metrics':weighted_assignment_metrics(subset_people,person_balanced=False),'person_fold_prior':weighted_assignment_metrics(subset_people,'training_prior_probability',person_balanced=False),'participants':sorted({r['participant_id'] for r in subset}), 'fold_policy':'Original nested person-held-out folds retained; development people may remain in training.'}
    for population,record_rows,person_rows in [('all_people',eligible,eligible_people),('new_people_only',subset,subset_people)]:
        reports[population]['recording_fixed_half_reference']=weighted_assignment_metrics([{**r,'probability':.5} for r in record_rows])
        reports[population]['person_fixed_half_reference']=weighted_assignment_metrics([{**r,'probability':.5} for r in person_rows],person_balanced=False)
    coverage=evaluation['coverage'];check(coverage['recordings_total']==len(rows) and coverage['eligible_recordings']==len(eligible) and coverage['ineligible_recordings']==len(rows)-len(eligible) and coverage['predicted_eligible_recordings']==sum(finite(r['probability']) for r in eligible) and coverage['independent_people']==len(people) and coverage['all_eligible_predicted']==complete and coverage['successful_fold_only_metrics'] is False,'Recording-unit coverage arithmetic differs')
    return {'status':evaluation['status'],'coverage':coverage,'reports':reports,'recording_predictions':predictions,'person_predictions':person_predictions,'fold_models_replayed':sum(f.get('model') is not None for f in folds),'independent_people':len(people),'scope':'Secondary recording-unit model, equal-person training/metrics, nested person exclusion; separate from the original person-aggregate baseline. No refit.'}


def validate_stage2(models,sequences,stage2,stage1_labels,development=()):
    policy=strict_json(models/'stage2_mode_policy.json')
    modes=list(PROTOCOL_MODES);names=[label+'.'+suffix for label in modes for suffix in STAGE2_SUFFIXES]
    check(policy['modes']==modes and policy['features']==names and policy['feature_count']==len(names),'Stage2 fixed six-mode/18-feature policy changed')
    check(policy['excluded_custom_labels']==[label for label in stage1_labels if label not in modes],'Stage2 custom-label exclusions differ from Stage1 schema')
    check(policy['configured_modes_present']==[m for m in modes if m in stage1_labels] and policy['configured_modes_absent']==[m for m in modes if m not in stage1_labels],'Stage2 present/absent protocol declaration differs')
    check(stage2['metadata']['labels']==modes,'Stage2 fit mode schema differs')
    summaries=jsonl(models/'recording_sequence_features.jsonl.gz')
    expected_suffixes=('probability_mean','probability_std','consecutive_absolute_change_mean','consecutive_absolute_change_per_second_mean','lag1_autocorrelation','above_half_exposure_fraction','observed_positive_run_count','observed_dwell_mean_s','longest_observed_dwell_s','complete_dwell_mean_s','threshold_crossing_rate_per_valid_minute')
    summary_names={m+'.'+s for m in modes for s in expected_suffixes}
    summary_names|={f'pair[{a}|{b}].{s}' for a,b in combinations(modes,2) for s in ('probability_product_mean','above_half_coactivation_fraction')}
    summary_names|={f'lag[{a}->{b}].{s}' for a,b in permutations(modes,2) for s in ('probability_product_mean','exclusive_handoff_count')}
    original={r['source_sha256']:r for r in sequences};check(len(original)==len(sequences),'Duplicate sequence source')
    check(len(summaries)==len(sequences) and {r['source_sha256'] for r in summaries}==set(original),'Stage2 summary identities differ')
    for row in summaries:
        check(set(row['features'])==summary_names and row['metadata']['labels']==modes,'Stage2 must summarize fixed six modes, while raw sequences retain the full Stage1 schema')
        for name,value in sequence_predictors(original[row['source_sha256']],modes).items():
            actual=row['features'][name]
            check(actual is None if value is None else finite(actual) and abs(actual-value)<1e-9,'Stage2 sequence descriptor replay differs: '+name)
    people=person_predictors(sequences,modes);targets={}
    for recording in sequences:
        condition=recording.get('assigned_condition');check(condition in {'assisted','unassisted'},'Unknown assignment must not become negative')
        target=int(condition=='assisted');person=recording['participant_id']
        check(person not in targets or targets[person]==target,'Inconsistent within-person assignments')
        targets[person]=target
    support=stage2['metadata']['support'];check(support['people']==len(people) and support['positive_people']==sum(targets.values()) and support['negative_people']==len(people)-sum(targets.values()),'Stage2 person/class support differs')
    final=stage2.get('model')
    if final:
        usable={p:v for p,v in people.items() if any(finite(x) for x in v.values())}
        replay_logistic(final,next(iter(usable.values())),usable,names,modes)
        close(final['training_prevalence'],statistics.mean(targets[p] for p in usable),'Final Stage2 training prior differs')
    check(not stage2.get('probabilities') and not stage2.get('held_out_predictions'),'Final-fit Stage2 must not be presented as held-out performance')
    path=models/'stage2_evaluation.json'
    report={'status':'not_evaluated','policy':policy,'support':support,'person_predictions':[], 'model_metrics':None,'fold_training_prior_metrics':None,'fold_splits':[],
            'audit_scope':'Independent descriptor/transform/prediction/metric replay and declared source/person exclusion; no model refit or independent calibration/construct validation.'}
    if not path.is_file():
        check(not final,'Fitted Stage2 needs an explicit nested evaluation artifact in this package')
        return report
    evaluation=strict_json(path);predictions=evaluation.get('held_out_predictions',[])
    check(evaluation['metadata']['support']==support,'Nested evaluation person/class/recording support differs from fit cohort')
    check(len(predictions)==len(people) and {r['participant_id'] for r in predictions}==set(people),'Nested evaluation must retain every person')
    folds=evaluation['folds'];check(len(folds)==len(people) and {f['held_out_participant'] for f in folds}==set(people),'Nested fold identities differ')
    nested=strict_json(models/'stage2_nested_stage1_inputs.json');check(set(nested)==set(people),'Outer-fold Stage1 inputs missing')
    prediction_map={r['participant_id']:r for r in predictions};split_rows=[]
    expected_identity={(r['participant_id'],r['response_id']):(r['source_sha256'],r['assigned_condition']) for r in sequences}
    for fold in folds:
        held=fold['held_out_participant'];inputs=nested[held]
        check({(r['participant_id'],r['response_id']):(r['source_sha256'],r['assigned_condition']) for r in inputs}==expected_identity and len(inputs)==len(sequences),'Nested inputs changed sources or assignments')
        forbidden={r['source_sha256'] for r in inputs if r['participant_id']==held}|{r['response_id'] for r in inputs if r['participant_id']==held}
        for recording in inputs:
            source=original[recording['source_sha256']]
            for key in ('participant_id','response_id','question_id','role','assigned_condition','assignment_source','source_duration_seconds','target_source','provenance'):
                check(recording.get(key)==source.get(key),'Nested source metadata differs from source-bound global sequence: '+key)
            check([(w['start'],w['end']) for w in recording['windows']]==[(w['start'],w['end']) for w in original[recording['source_sha256']]['windows']],'Nested Stage1 source clock changed')
            for window in recording['windows']:
                check(set(window['probabilities'])==set(modes),'Nested Stage2 view must contain only six fixed modes')
                if not any(finite(p) for p in window['probabilities'].values()):continue
                p=window['prediction_provenance'];check(p.get('out_of_fold') is True,'Nested Stage1 input is in sample')
                check(p['training_participants'] and held not in p['training_participants'] and recording['participant_id'] not in p['training_participants'],'Outer or own person leaked into Stage1 generating model')
                own={recording['source_sha256'],recording['response_id']}
                check(p['training_recordings'] and not (forbidden|own)&set(p['training_recordings']),'Outer or own recording leaked into Stage1 generating model')
        values=person_predictors(inputs,modes);train={p:v for p,v in values.items() if p!=held and any(finite(x) for x in v.values())}
        check(set(fold['training_participants'])==set(train) and held not in train,'Nested Stage2 training split differs')
        prediction=prediction_map[held];check(prediction['target']==targets[held],'Nested prediction assignment differs')
        prior=statistics.mean(targets[p] for p in train) if train else None
        if prior is None:check(prediction.get('training_prior_probability') is None,'Empty training fold acquired a prior')
        else:close(prediction['training_prior_probability'],prior,'Fold-matched person-level prior differs')
        if fold.get('model'):
            replay=replay_logistic(fold['model'],values[held],train,names,modes)
            close(fold['model']['training_prevalence'],prior,'Fold model training prevalence differs')
            if replay is None:check(prediction['probability'] is None,'All-missing held-out person acquired probability')
            else:close(prediction['probability'],replay,'Nested held-out probability differs from serialized fold model')
        else:check(prediction['probability'] is None,'Missing fold model acquired probability')
        check(prediction['prediction']==(int(prediction['probability']>=.5) if finite(prediction['probability']) else None),'Stage2 prediction threshold differs')
        split_rows.append({'held_out_participant':held,'training_participants':fold['training_participants'],'status':fold['status'],'training_prior_probability':prior,'model_present':fold.get('model') is not None})
    metrics=binary_person_metrics(predictions);prior_metrics=binary_person_metrics(predictions,'training_prior_probability')
    if metrics:
        saved=evaluation['metrics'];check(saved is not None and saved['confusion']==metrics['confusion'],'Nested confusion matrix differs')
        check(saved['people_scored']==len(people) and saved['people_total']==len(people),'Nested metric counts must use people, not recordings/windows')
        for key in ('accuracy','balanced_accuracy','sensitivity','specificity','brier_score'):close(saved[key],metrics[key],'Nested person metric differs: '+key)
    else:check(evaluation.get('metrics') is None,'Partial nested predictions acquired a headline')
    scored=sum(finite(r.get('probability')) for r in predictions);coverage=evaluation['coverage']
    check(coverage['people_total']==len(people) and coverage['people_scored']==scored and coverage['all_people_scored']==(scored==len(people)) and coverage['successful_fold_only_metrics'] is False,'Nested coverage declaration differs')
    close(coverage['fraction'],scored/len(people),'Nested coverage fraction differs')
    new_predictions=[p for p in predictions if p['participant_id'] not in development]
    new_scored=sum(finite(p.get('probability')) for p in new_predictions)
    report.update(status=evaluation['status'],person_predictions=predictions,model_metrics=metrics,fold_training_prior_metrics=prior_metrics,coverage=coverage,fold_splits=split_rows,
                  development_participants=sorted(development),
                  new_people_only={'participants':[p['participant_id'] for p in new_predictions],
                                   'people_total':len(new_predictions),'people_scored':new_scored,
                                   'model_metrics':binary_person_metrics(new_predictions),
                                   'fold_training_prior_metrics':binary_person_metrics(new_predictions,'training_prior_probability'),
                                   'fold_policy':'Original outer person-held-out folds retained, including development people in training when declared; this is not an isolated external test set.'})
    return report


def validate_inputs(features,models,code_root):
    feature_run=strict_json(features/"run.json");run=strict_json(models/"run.json")
    check(feature_run.get("status")=="complete","Feature run is missing or incomplete; do not package a running extraction")
    check(run.get("status")=="completed_with_declared_support_limits","Model run is missing/incomplete or has an unexpected status")
    check(run.get("source_research_run_sha256")==sha(features/"run.json"),"Model's bound feature-run hash differs")
    check(run.get("source_feature_windows_sha256")==sha(features/"all_source_windows.jsonl.gz"),"Model's bound feature-window hash differs")
    selection_file=features/'ml/feature_selection.json'
    check(run.get('source_feature_selection_sha256')==(sha(selection_file) if selection_file.is_file() else None),'Model source feature-selection inventory hash differs')
    check(package_code_fingerprint(code_root)==run["code_fingerprint"],"Packaged code does not match model-run fingerprint; provide --code-root for the exact implementation")
    model=strict_json(models/"stage1/model.json");evaluation=strict_json(models/"stage1/evaluation.json")
    check(model['feature_names']==run['feature_policy']['names'] and len(model['feature_names'])==run['counts']['features'],'Stage1 model differs from the declared fixed feature policy')
    check(hashlib.sha256(json.dumps(model['feature_names'],separators=(',',':')).encode()).hexdigest()==run['feature_list_sha256']==run['feature_policy']['sha256'],'Stage1 fixed feature-list hash differs')
    stage2=strict_json(models/"stage2_result.json")
    rows=jsonl(features/"all_source_windows.jsonl.gz");oof=jsonl(models/"stage1/oof_probabilities.jsonl.gz")
    sequences=jsonl(models/"recording_probability_sequences.jsonl.gz")
    labels=list(model["labels"])
    check(labels and len(labels)==len(set(labels)),"Invalid label schema")
    check(set(evaluation["metrics"])==set(labels),"Evaluation silently omitted a label")
    check(len(rows)==feature_run["counts"]["all_source_windows"],"Feature window count differs from receipt")
    check(len({identity(r) for r in rows})==len(rows),"Duplicate feature window identities")
    check(len(oof)==run["counts"]["interview_windows"],"OOF row count differs from model receipt")
    check(len({identity(r) for r in oof})==len(oof),"Duplicate OOF window identities")
    feature_keys={identity(r) for r in rows};check(all(identity(r) in feature_keys for r in oof),"OOF predictions no longer join original source windows")
    feature_map={identity(r):r for r in rows}
    prepared_rows=jsonl(models/'labels/temporal_all_source_windows.jsonl.gz')
    training_rows=jsonl(models/'labels/temporal_training_windows.jsonl.gz')
    check(len(prepared_rows)==len(rows) and {identity(r) for r in prepared_rows}==feature_keys,'Prepared label/feature source clocks differ')
    prepared_map={identity(r):r for r in prepared_rows}
    check(len(training_rows)==len(oof) and {identity(r) for r in training_rows}=={identity(r) for r in oof},'OOF rows differ from the prepared training population')
    check(training_rows==[r for r in prepared_rows if r['role']=='interview'],'Training rows silently reorder or filter the prepared interview population')
    for index,prepared in enumerate(prepared_rows):
        source=feature_map[identity(prepared)]
        for key in ('participant_id','response_id','question_id','role'):
            check(prepared.get(key)==source.get(key),'Prepared label metadata differs from source-bound feature row: '+key)
        check(prepared['row_id']==index and prepared['features']==source['features'],'Prepared labels changed source feature values/order')
    for row in rows:
        check(finite(row["start"]) and finite(row["end"]) and row["end"]>row["start"],"Invalid source window")
        for name,value in row["features"].items():
            check(value is None or finite(value),"Nonfinite/nonnumeric feature")
            check(value is None or row.get("qualification",{}).get(name) is True,"Unqualified numeric feature")
    folds={f["fold"]:f for f in evaluation["folds"]}
    check(len(folds)==len(evaluation['folds']),'Duplicate Stage1 fold IDs')
    if evaluation['group_key']=='participant_id':
        people={r['participant_id'] for r in oof}
        check(len(folds)==len(people) and all(len(f['held_out_participants'])==1 for f in folds.values()),'LOPO must contain exactly one outer fold per person')
        held_people=[f['held_out_participants'][0] for f in folds.values()]
        check(len(held_people)==len(set(held_people)) and set(held_people)==people,'LOPO held-out people do not form an exact once-only partition')
        check(all('training_rows' in f and 'held_out_rows' in f for f in folds.values()),'LOPO fold omitted exact row partitions')
    if evaluation.get("oof_predictions") is not None:
        check(evaluation['oof_predictions']==oof,"Saved evaluation/OOF values or row order differ")
    split_rows=[]
    for fold in folds.values():
        train=set(fold["training_recordings"]);test=set(fold["held_out_recordings"])
        check(not train&test,"Source recording leaked across fold")
        if evaluation["group_key"]=="participant_id":
            check(not set(fold["training_participants"])&set(fold["held_out_participants"]),"Participant leaked across participant-held-out fold")
        if "training_rows" in fold and "held_out_rows" in fold:
            train_indices=fold["training_rows"];test_indices=fold["held_out_rows"]
            check(all(type(i) is int and 0<=i<len(oof) for i in train_indices+test_indices),"Invalid fold row index")
            check(not set(train_indices)&set(test_indices) and set(train_indices)|set(test_indices)==set(range(len(oof))),"Fold row indices are not an exact nonoverlapping partition")
            check({oof[i]["source_sha256"] for i in train_indices}==train and {oof[i]["source_sha256"] for i in test_indices}==test,"Fold row/source declarations differ")
            check({oof[i]["participant_id"] for i in train_indices}==set(fold["training_participants"]) and {oof[i]["participant_id"] for i in test_indices}==set(fold["held_out_participants"]),"Fold row/person declarations differ")
        split_rows.append({"fold":fold["fold"],"group_key":fold.get("group_key"),"held_out_group":fold.get("held_out_group"),
                           "training_participants":fold["training_participants"],"held_out_participants":fold["held_out_participants"],
                           "training_recordings":fold["training_recordings"],"held_out_recordings":fold["held_out_recordings"],
                           "status":fold.get("status"),
                           "label_statuses":{k:v.get("status") for k,v in fold.get("model",{}).get("models",{}).items()}})
    for row in oof:
        prepared=prepared_map[identity(row)]
        for key in ('row_id','participant_id','response_id'):
            check(row.get(key)==prepared.get(key),'OOF identity/metadata differs from prepared source-time row: '+key)
        check(prepared['role']=='interview','OOF row is not bound to an interview source')
        for key in ('role','report_coverage'):
            if key in row:check(row[key]==prepared[key],'OOF optional reference metadata differs from prepared row: '+key)
        expected_targets={label:prepared['target_fractions'].get(label) if prepared['target_masks'].get(label) is True else None for label in labels}
        check(row['targets']==expected_targets,'OOF target/reference mask differs from the prepared label row')
        fold=folds[row["fold"]]
        check(row["source_sha256"] in fold["held_out_recordings"] and row["source_sha256"] not in fold["training_recordings"],"OOF row has incorrect source split")
        check(row["participant_id"] in fold["held_out_participants"],"OOF row has incorrect held-out participant identity")
        if evaluation["group_key"]=="participant_id":check(row["participant_id"] not in fold["training_participants"],"OOF participant leakage")
        check(set(row["probabilities"])==set(labels),"OOF mode schema changed")
        for label,p in row["probabilities"].items():
            check(p is None or finite(p) and 0<=p<=1,"OOF probability out of range")
            # A full-data supported model does not imply support in every fold.
            fold_status=fold.get("model",{}).get("models",{}).get(label,{}).get("status")
            if fold_status!="supported":check(p is None,"Unsupported held-out fold emitted a probability")
    sequence_keys=[]
    oof_map={identity(row):row for row in oof}
    for recording in sequences:
        previous=-math.inf
        for window in recording["windows"]:
            check(window["start"]>=previous-1e-9,"Sequence windows overlap or are unsorted")
            previous=window["end"];sequence_keys.append((recording["source_sha256"],window["start"],window["end"]))
            check(set(window["probabilities"])==set(labels),"Sequence dropped an unsupported channel")
            row=oof_map.get((recording['source_sha256'],window['start'],window['end']))
            check(row is not None and all(recording.get(key)==prepared_map[identity(row)].get(key) for key in ('participant_id','response_id','role')),'Sequence identity/metadata differs from OOF source-time row')
            for key in ('probabilities','label_status','input_status'):
                check(window.get(key)==row.get(key),'Sequence differs from saved OOF '+key)
            fold=folds[row['fold']];p=window['prediction_provenance']
            check(p.get('out_of_fold') is True and p.get('fold')==row['fold'] and p.get('evaluation_scope')==evaluation['evaluation_scope'],'Sequence provenance differs from declared OOF fold/scope')
            for key in ('training_participants','training_recordings','held_out_participants','held_out_recordings'):
                check(p[key]==fold[key],'Sequence provenance differs from OOF fold: '+key)
        for a,b in recording.get("unmodeled_source_intervals",[]):check(finite(a) and finite(b) and b>a,"Invalid unmodeled source interval")
    check(set(sequence_keys)=={identity(r) for r in oof} and len(sequence_keys)==len(oof),"Sequence/OOF source-time identities differ")
    conditions={r.get("assigned_condition") for r in sequences}
    if len(conditions)<2:
        check(stage2.get("model") is None and not stage2.get("probabilities") and not stage2.get("held_out_predictions"),"Single assigned class must not generate an assistance model or scores")
        check(stage2.get("status")=="insufficient_classes_and_people","Single-class Stage2 status must retain the support limitation")
    metrics=[]
    for label,report in evaluation["metrics"].items():
        fitted=report.get("model") or {};prior=report.get("training_prior_baseline") or {}
        secondary=fitted.get("secondary_threshold_0_5") or {};prior_secondary=prior.get("secondary_threshold_0_5") or {}
        if report["status"]!="complete":check(not fitted,"Incomplete/unsupported label must not acquire a model headline")
        else:
            replay=score(oof,label);check(replay is not None,"Complete label lacks full prediction coverage")
            for key in ("expected_brier","soft_cross_entropy"):
                check(abs(replay[key]-fitted[key])<1e-9,"Independent metric arithmetic differs: "+label+"/"+key)
        if prior:
            replay_prior=score(oof,label,True)
            check(replay_prior is not None,"Saved prior headline lacks full eligible coverage")
            for key in ("expected_brier","soft_cross_entropy"):
                check(abs(replay_prior[key]-prior[key])<1e-9,"Independent prior metric arithmetic differs: "+label+"/"+key)
        metrics.append({"label":label,"final_model_status":model["models"][label]["status"],"oof_status":report["status"],"reason":report.get("reason"),
                        "eligible_windows":report["eligible_rows"],"predicted_eligible_windows":report["predicted_rows"],"prediction_coverage":report.get("coverage"),
                        "model_expected_brier":fitted.get("expected_brier"),"prior_expected_brier":prior.get("expected_brier"),
                        "model_soft_cross_entropy":fitted.get("soft_cross_entropy"),"prior_soft_cross_entropy":prior.get("soft_cross_entropy"),
                        "model_f1_at_half":secondary.get("f1"),"prior_f1_at_half":prior_secondary.get("f1"),
                        "model_balanced_accuracy_at_half":secondary.get("balanced_accuracy"),"prior_balanced_accuracy_at_half":prior_secondary.get("balanced_accuracy"),
                        "eligible_prediction_status_counts":report.get("eligible_prediction_status_counts",{}),"scope":evaluation["evaluation_scope"],"probability_calibrated":False})
    return feature_run,run,model,evaluation,stage2,rows,oof,sequences,split_rows,metrics


def inventory_and_coverage(feature_run,rows,families):
    source_rows=defaultdict(list)
    for row in rows:source_rows[row["source_sha256"]].append(row)
    inventory=[]
    for item in feature_run["recordings"]:
        parent=Path(item["parent_receipt"])
        check(parent.is_file() and sha(parent)==item["parent_receipt_sha256"],"Bound parent extraction receipt changed")
        receipt=strict_json(parent);reference=receipt.get("export_reference",receipt.get("response_context",{}))
        samples=source_rows[item["source_sha256"]]
        person=reference.get("participant_id") or (samples[0].get("participant_id") if samples else None)
        inventory.append({"participant_id":person,"response_id":reference.get("response_id"),"role":reference.get("role"),
                          "source_sha256":item["source_sha256"],"duration_seconds":item["duration_seconds"],"profile":receipt.get("profile"),
                          "scope":receipt.get("scope"),"suite_steps_finished":receipt.get("suite_steps_finished"),
                          "source_unchanged_during_extraction":receipt.get("source_unchanged_during_extraction"),
                          "source_media_issues":receipt.get('source_media_issues',[]),
                          "source_timing_recovery":receipt.get('source_timing_recovery'),
                          "audio_timestamp_recovery":receipt.get('audio_timestamp_recovery'),
                          "raw_visual_reuse":receipt.get('raw_visual_reuse'),
                          "processing_admissible":receipt.get('processing_admissible'),
                          "raw_code_fingerprint":receipt.get("raw_generation_code_fingerprint",receipt.get("code_fingerprint")),
                          "parent_component_statuses":{name:receipt.get(name,{}).get("status") for name in ("visual","openface","audio","visual_events","openface_summaries","acoustics","language","transcript_review","research")},
                          "parent_all_content_statuses":{name:value.get('status') for name,value in receipt.get('all_content',{}).items() if isinstance(value,dict) and 'status' in value},
                          "partial_derivation_admission":item.get('partial_admission'),
                          "parent_asr_status":receipt.get("audio",{}).get("asr_status"),
                          "parent_quality_all_requested_executed":receipt.get("quality",{}).get("all_requested_engines_executed"),
                          "declared_raw_component_statuses":receipt.get("raw_generation_component_statuses",receipt.get("original_component_statuses")),
                          "parent_receipt_sha256":item["parent_receipt_sha256"],"research_status":item["status"],
                          "research_derivation_status":item.get('derivation_status'),"empty_full_window_grid":len(samples)==0,
                          "whole_source_unmodeled_if_no_full_windows_seconds":item['duration_seconds'] if not samples else None,
                          "all_source_windows":len(samples),"analysis_selected_windows":sum(r.get("analysis_selected") is True for r in samples)})
    coverage=[];participant_summary=[]
    names=sorted({name for row in rows for name in row["features"]})
    people=sorted({r["participant_id"] for r in rows+inventory if r.get("participant_id")})
    for person in people:
        person_rows=[r for r in rows if r["participant_id"]==person]
        sources=[r for r in inventory if r["participant_id"]==person]
        participant_summary.append({"participant_id":person,"source_recordings":len(sources),
                                    "source_duration_seconds":sum(r["duration_seconds"] for r in sources),
                                    "profiles":dict(Counter(r["profile"] for r in sources)),"roles":dict(Counter(r["role"] for r in sources)),
                                    "parent_suite_incomplete_recordings":sum(r["suite_steps_finished"] is not True for r in sources),
                                    "parent_audio_status_counts":dict(Counter(str(r["parent_component_statuses"]["audio"]) for r in sources)),
                                    "parent_asr_status_counts":dict(Counter(str(r["parent_asr_status"]) for r in sources)),
                                    "all_source_windows":len(person_rows),"all_interview_source_windows":sum(r.get("role")=="interview" for r in person_rows),
                                    "selected_interview_windows":sum(r.get("role")=="interview" and r.get("analysis_selected") is True for r in person_rows)})
        for population,population_rows in [
            ("all_source",person_rows),("all_interview_source",[r for r in person_rows if r.get("role")=="interview"]),
            ("selected_interview",[r for r in person_rows if r.get("role")=="interview" and r.get("analysis_selected") is True])]:
            for name in names:
                qualified=[r for r in population_rows if r.get("qualification",{}).get(name) is True]
                present=sum(finite(r["features"].get(name)) for r in population_rows)
                q_present=sum(finite(r["features"].get(name)) for r in qualified)
                coverage.append({"participant_id":person,"population":population,"feature":name,"family":families.get(name),
                                 "all_windows":len(population_rows),"qualifying_windows":len(qualified),"available_windows":present,
                                 "qualified_available_windows":q_present,"available_fraction_all":present/len(population_rows) if population_rows else None,
                                 "completion_fraction_qualifying":q_present/len(qualified) if qualified else None})
    return inventory,participant_summary,coverage


def macros(oof,labels,development,person_independent):
    people=sorted({r["participant_id"] for r in oof});new=[p for p in people if p not in development]
    per_person=[];summary=[]
    for label in labels:
        reports={}
        for person in people:
            rows=[r for r in oof if r["participant_id"]==person]
            eligible=[r for r in rows if finite(r.get("targets",{}).get(label))]
            fitted=score(rows,label);prior=score(rows,label,True)
            reports[person]=(fitted,prior)
            per_person.append({"participant_id":person,"development_person":person in development,"label":label,
                               "eligible_windows":len(eligible),"predicted_eligible_windows":sum(finite(r.get("probabilities",{}).get(label)) for r in eligible),
                               "complete_model_predictions":fitted is not None,"model":fitted,"fold_training_prior":prior})
        for population,members in [("all_people",people),("new_people_only",new)]:
            fitted=strict_macro([reports[p][0] for p in members]) if person_independent else None
            prior=strict_macro([reports[p][1] for p in members]) if person_independent else None
            summary.append({"population":population,"participants":members,"participant_count":len(members),"label":label,
                            "status":"complete" if fitted is not None else "unavailable_or_incomplete_no_successful_fold_only_average",
                            "model":fitted,"fold_training_prior":prior,
                            "weighting":"Within-person equal-recording metrics, then equal mean over EVERY declared member; null if any member lacks complete eligible predictions."})
    return per_person,summary,new


def figure(metrics,destination,scope):
    os.environ.setdefault("MPLCONFIGDIR",str(ROOT/".local-data/matplotlib-cache"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    excluded=[r for r in metrics if r['label'] not in PROTOCOL_MODES]
    metrics=[r for label in PROTOCOL_MODES for r in metrics if r['label']==label]
    labels=[];label_key={};custom_count=0
    for row in metrics:
        label=row['label']
        if label.startswith('custom:'):
            custom_count+=1;short='C'+str(custom_count);label_key[short]=label;label=short
        labels.append(label)
    x=list(range(len(labels)))
    fig,ax=plt.subplots(figsize=(max(8.,len(labels)*.83),5.2),layout="constrained")
    complete=[r for r in metrics if r["oof_status"]=="complete" and finite(r["model_expected_brier"]) and finite(r["prior_expected_brier"])]
    ymax=max([.15]+[r[k] for r in complete for k in ("model_expected_brier","prior_expected_brier")])*1.32
    first=True
    for i,row in enumerate(metrics):
        if row in complete:
            ax.bar(i-.18,row["model_expected_brier"],width=.34,color="#176B87",label="Model" if first else None)
            ax.bar(i+.18,row["prior_expected_brier"],width=.34,color="#A3ADB8",label="Fold-training prior" if first else None);first=False
            ax.text(i,max(row["model_expected_brier"],row["prior_expected_brier"])+ymax*.035,
                    f"{row['predicted_eligible_windows']}/{row['eligible_windows']} eligible",ha="center",fontsize=8)
        else:
            ax.scatter([i],[ymax*.08],marker="x",color="#9A3333",s=60,zorder=4)
            ax.text(i,ymax*.15,"N/A",ha="center",va="bottom",fontsize=8,color="#803333")
    if not complete:
        from matplotlib.lines import Line2D
        ax.legend(handles=[Line2D([],[],marker="x",linestyle="",color="#9A3333",label="No fully supported model/prior comparison")],loc="upper right")
    else:ax.legend(frameon=False,loc="upper right")
    ax.set_xticks(x,labels,rotation=18,ha="right");ax.set_ylim(0,ymax);ax.set_ylabel("Expected Brier score (lower is better)")
    ax.set_title("Stage 1: predefined protocol modes (all-person descriptive)\nModel versus fold-training prior; "+('participant-held-out' if 'participant' in scope else 'exploratory held-out'),fontsize=12)
    if label_key:ax.set_xlabel('C1–C'+str(custom_count)+': custom channels; full labels/statuses in stage1_figure_label_key.json and stage1_metrics.csv')
    if excluded:
        unsupported=sum(r['oof_status']!='complete' for r in excluded)
        caption=(str(unsupported)+' custom labels lacked complete LOPO support; retained as N/A in table/CSV.' if unsupported==len(excluded)
                 else str(len(excluded))+' custom labels retained in full table/CSV; plot selection is the predefined six-mode policy.')
        ax.set_xlabel(caption,fontsize=8)
    ax.spines[["top","right"]].set_visible(False);ax.grid(axis="y",alpha=.2);ax.set_axisbelow(True)
    fig.savefig(destination,dpi=180);fig.savefig(destination.with_suffix(".pdf"));plt.close(fig)
    return {'plot_selection':'Six predefined protocol modes, independent of model performance','protocol_modes':list(PROTOCOL_MODES),'excluded_custom_labels':[{'label':r['label'],'oof_status':r['oof_status']} for r in excluded]}


def protocol_timeline(sequences,prepared_rows,recordings,destination,*,person_independent=False):
    """Fixed six-mode view; choose longest source before examining its scores."""
    if not sequences:return {'status':'no_interview_sequences'}
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    durations={r['source_sha256']:r['duration_seconds'] for r in recordings}
    chosen=sorted(sequences,key=lambda r:(-durations[r['source_sha256']],r['source_sha256']))[0]
    source=chosen['source_sha256'];duration=durations[source]
    reference={identity(r):r for r in prepared_rows};data=[]
    for window in chosen['windows']:
        row=reference[(source,window['start'],window['end'])]
        data.append({'start':window['start'],'end':window['end'],
                     'probabilities':{m:window['probabilities'].get(m) for m in PROTOCOL_MODES},
                     'reference_targets':{m:row['target_fractions'].get(m) if row['target_masks'].get(m) is True else None for m in PROTOCOL_MODES}})
    colors=('#146B8A','#A05D2B','#6C4FA2','#3A8055','#C24D62','#6A737C')
    fig,axes=plt.subplots(2,1,figsize=(11.5,6.5),sharex=True)
    fig.subplots_adjust(top=.78,bottom=.13,left=.075,right=.985,hspace=.34)
    fig.suptitle('Protocol-mode trajectories: longest interview recording',y=.985,fontsize=13)
    fig.text(.5,.83,f'Source SHA256 {source[:12]}...; duration {duration:.2f} seconds',ha='center',fontsize=8,color='#555D66')
    handles=[Line2D([],[],color=color,lw=1.8,label=mode.replace('-',' ')) for mode,color in zip(PROTOCOL_MODES,colors)]
    fig.legend(handles=handles,ncol=3,loc='upper center',bbox_to_anchor=(.5,.94),frameon=False,fontsize=9,columnspacing=2.5)
    prediction_title=('Participant-held-out' if person_independent else 'Exploratory held-out')+' Stage1: uncalibrated probability'
    for axis,key,title in zip(axes,('reference_targets','probabilities'),('Retrospective participant report: conditional occupancy',prediction_title)):
        for mode,color in zip(PROTOCOL_MODES,colors):
            run=[]
            def flush():
                if run:axis.stairs([r[key][mode] for r in run],[run[0]['start']]+[r['end'] for r in run],baseline=None,color=color,lw=1.45)
            for cell in data:
                if not finite(cell[key][mode]):flush();run=[];continue
                if run and abs(run[-1]['end']-cell['start'])>1e-6:flush();run=[]
                run.append(cell)
            flush()
        end=max((row['end'] for row in data),default=0.)
        if end<duration-1e-6:axis.axvspan(end,duration,color='#D8DDE3',alpha=.8,lw=0)
        axis.set_ylim(-.025,1.025);axis.set_xlim(0,duration);axis.set_ylabel('Reported fraction' if key=='reference_targets' else 'Predicted probability')
        axis.set_title(title,loc='left',fontsize=10);axis.grid(axis='y',alpha=.18)
        axis.spines[['top','right']].set_visible(False)
    axes[-1].set_xlabel('Original source time (seconds)')
    fig.text(.5,.025,'Null intervals are unplotted; channels may overlap. Shaded tail is unmodeled. Reports are not independent cognitive-state truth.',ha='center',fontsize=8)
    fig.savefig(destination,dpi=180,bbox_inches='tight');fig.savefig(destination.with_suffix('.pdf'),bbox_inches='tight');plt.close(fig)
    return {'status':'complete','selection_rule':'Longest eligible interview source duration, source SHA256 lexical tie break; fixed before score inspection',
            'participant_id':chosen['participant_id'],'response_id':chosen['response_id'],'source_sha256':source,
            'duration_seconds':duration,'plotted_modes':list(PROTOCOL_MODES),'window_count':len(data),
            'series_sha256':value_sha256(data),'data':data,'figure_png':destination.name,'figure_pdf':destination.with_suffix('.pdf').name,
            'prediction_coverage_by_mode':{m:sum(finite(w['probabilities'][m]) for w in data) for m in PROTOCOL_MODES},
            'reference_coverage_by_mode':{m:sum(finite(w['reference_targets'][m]) for w in data) for m in PROTOCOL_MODES}}


def fmt(value,digits=4):return "NA" if not finite(value) else f"{value:.{digits}f}"


def readme(feature_run,run,evaluation,stage2,participants,metrics,macro,new_people,development,audit_files,stage2_report):
    conditions=run.get("label_preparation",{}).get("assigned_conditions",{})
    support=stage2.get("metadata",{}).get("support",{})
    single=len(support.get("classes",[]))<2
    lines=["# 多参与者特征与两阶段模型结果包","",
           "本包根据已完成的源绑定特征与模型 JSON 自动生成。所有人数、录像数、窗口数、支持状态和指标均来自本次输入；不沿用先前单人结果的固定计数。","",
           "## 实际范围与验证单位","",
           f"特征集计数：`{json.dumps(feature_run['counts'],ensure_ascii=False,sort_keys=True)}`。",
           f"模型集计数：`{json.dumps(run['counts'],ensure_ascii=False,sort_keys=True)}`。",
           f"Stage1 留出范围：`{evaluation['evaluation_scope']}`，分组键 `{evaluation['group_key']}`。",
           f"正式访谈的已记录条件：`{json.dumps(conditions,ensure_ascii=False,sort_keys=True)}`。该条件是分组记录，不是经过核验的实际辅助使用。","",
           "| 参与者 | 源录像数 | 完整源窗口 | 正式访谈源窗口 | 选定访谈窗口 | 提取 profile | 父收据未全部完成 |",
           "|---|---:|---:|---:|---:|---|---:|"]
    rec=stage2_report.get('recording_unit',{});summary=[]
    if rec.get('reports',{}).get('all_people',{}).get('recording_metrics'):
        r=rec['reports']['all_people']['recording_metrics'];half=rec['reports']['all_people']['recording_fixed_half_reference'];new=rec['reports']['new_people_only']['recording_metrics'];old=stage2_report.get('model_metrics')
        summary += [('当前录像分类接近平凡参考，尚不支持可靠的分配条件分类器：' if abs(r['balanced_accuracy']-.5)<=.05 else '录像分类结果须结合概率基线、独立人数和外部验证限制解释：'),
                    f"全队列{rec['coverage']['eligible_recordings']}/{rec['coverage']['recordings_total']}段录像合格、独立参与者{rec['independent_people']}人；录像模型Accuracy={r['accuracy']:.1%}、BA={r['balanced_accuracy']:.1%}、F1={r['f1']:.3f}。Brier={r['brier_score']:.4f}、CE={r['soft_cross_entropy']:.4f}，均差于不读取标签的固定p=0.5参考（Brier={half['brier_score']:.4f}、CE={half['soft_cross_entropy']:.4f}）。不能因模型优于硬阈值下0%准确率的折先验而宣称有效。"]
        if new:summary += [f"排除开发人的新增人汇总：Accuracy={new['accuracy']:.1%}、BA={new['balanced_accuracy']:.1%}；原留出折训练集不变，仍不是隔离外部测试。"]
        if old:summary += [f"既有按人聚合基线另为{old['confusion']['tp']+old['confusion']['tn']}/{old['people_total']}正确（Accuracy={old['accuracy']:.1%}、BA={old['balanced_accuracy']:.1%}），仅检出{old['confusion']['tp']}/{old['confusion']['tp']+old['confusion']['fn']}名辅助条件参与者；不择优包装成已验证结果。"]
    complete=[r for r in metrics if r['oof_status']=='complete'];worse_ce=[r['label'] for r in complete if r['model_soft_cross_entropy']>r['prior_soft_cross_entropy']];better_bs=[r['label'] for r in complete if r['model_expected_brier']<r['prior_expected_brier']]
    summary += [f"Stage1的{len(complete)}个完整可评分标签中，{len(worse_ce)}个soft CE差于每折训练先验；Brier仅有{len(better_bs)}个改善（{', '.join(better_bs) or '无'}）。这些是回溯报告占比估计，不能称为已验证的思考识别器。"]
    cov=stage2_report.get('stage1_input_coverage')
    if cov:summary += [f"实际固定18输入的完整观测行只有{cov['joint_observed_rows']}/{cov['rows']}（{cov['joint_observed_fraction']:.1%}）；其余{cov['rows']-cov['joint_observed_rows']}行至少缺一项，插补/禁用非变异列仅在各训练折内决定。描述性{feature_run['counts']['ml_core_features']}列core矩阵在选定访谈窗口的{feature_run['counts']['ml_joint_complete_windows']}/{feature_run['counts']['interview_windows']}完整率采用不同列/分母，不能替代实际18列覆盖，更不能把插补当作观测。每字段全分母/合格分母详见输入覆盖表。"]
    lines[2:2]=['## 结果要点与实际输入覆盖','',*summary,'']
    for r in participants:lines.append(f"| {r['participant_id']} | {r['source_recordings']} | {r['all_source_windows']} | {r['all_interview_source_windows']} | {r['selected_interview_windows']} | {json.dumps(r['profiles'],ensure_ascii=False)} | {r['parent_suite_incomplete_recordings']} |")
    lines += ["","每人、每字段的全窗口覆盖和先决条件合格窗口完成率见 `reports/coverage_by_participant.csv`。零合格分母为 NA，不记作100%；完成率不是事件检测准确率。整段源窗口与自动/人工选定回答窗口分开报告，不能互换分母。","",
              "`source_inventory.csv` 保留每个父收据的引擎/ASR状态、scope、源变化标记及原始状态声明；`features/source_receipts/` 保留其未改写JSON与哈希。若局部ASR后处理使部分特征可计算，原先的partial状态和父链仍须按收据/审计说明解释，不能因后续特征完成或打包成功而改称原始提取全部完成。本脚本不更改任何源收据。","",
              "若存在源SHA绑定的重复视频PTS恢复，源媒体FAIL及其问题仍保留；source_timing_recovery记录处理许可、保留/舍弃的原始帧和视觉隔离窗口。视觉隔离窗口中的值不能被补成零或当作已观察到的行为，音频时间不移位。详见源库存、封存媒体元数据及对应恢复审计。","",
              "## Stage1：模型与每折训练先验","",
              "标签为参与者回溯报告的时间占比；未知或仅不确定时间不自动作阴性。独立 sigmoid 标签允许重叠，不强制相加为1。概率未经独立校准，不应将0.8解释为80%的实际正确率或私人认知真值。",
              "Expected Brier 与 soft cross-entropy 越低越好；F1/BA 使用报告占比与预测概率各自>=0.5的次级二值参考。原始评估按有效录像等权，参与者有效录像数不同可产生人级权重差异。",
              "","| 标签 | 留出支持 | 有预测/可评分窗口 | 模型 Brier | 先验 Brier | 模型 CE | 先验 CE | 模型 F1 | 先验 F1 | 模型 BA | 先验 BA |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in metrics:lines.append(f"| {r['label']} | {r['oof_status']} | {r['predicted_eligible_windows']}/{r['eligible_windows']} | "+" | ".join(fmt(r[k]) for k in ('model_expected_brier','prior_expected_brier','model_soft_cross_entropy','prior_soft_cross_entropy','model_f1_at_half','prior_f1_at_half','model_balanced_accuracy_at_half','prior_balanced_accuracy_at_half'))+" |")
    lines += ["","最终全数据模型可支持某标签，并不保证所有留出折都支持。失败折、不支持标签和缺输入弃权保留为 null；不会只汇总成功折来提高成绩。`figures/stage1_brier_vs_prior.png/.pdf` 仅为完整支持的模型/先验画比较柱，其余标签明确标为 NA。","",
              "## 开发参与者与新增留出参与者","",
              f"声明的开发参与者：`{json.dumps(sorted(development),ensure_ascii=False)}`。其中 FD23 的数据用于前期测量修复/可用性筛选，因此其留出折不能称为从未接触的独立测试。",
              f"本次可单独汇总的非开发参与者：`{json.dumps(new_people,ensure_ascii=False)}`。",
              "`reports/stage1_person_metrics.json` 与 `reports/stage1_person_macro.json` 将所有人宏平均和新增人宏平均分开；先在每人内部对有效录像等权，再对该组所有人等权。任一成员缺可评分标签或完整预测，该组该标签的模型宏平均为 NA。只在按人留出且通过身份隔离检查时计算这些宏平均。",
              "新增人的各自留出折不等于完全隔离的外部测试队列：他们可能出现在其他人的训练折中。前期开发、列选择、校准及后续调整均须在论文中披露。若存在独立审计宏平均文件，原文件随包保留；不可用时不会伪造审计结果。","",
              "### Stage1新增人的主要限定汇总","",
              "下表按新增人等权，区别于上方全人群按录像等权的描述性指标。覆盖不完整或任一新增人缺可评分参考时，该标签汇总为NA。原始折训练集不变，可包含开发人。","",
              "| 标签 | 新增人数 | 支持 | 模型 Brier | 先验 Brier | 模型 CE | 先验 CE | 模型 F1 | 先验 F1 | 模型 BA | 先验 BA |",
              "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in macro:
        if row['population']!='new_people_only':continue
        fitted=row.get('model') or {};prior=row.get('fold_training_prior') or {}
        values=[report.get(key) for key in ('expected_brier','soft_cross_entropy','f1_at_half','balanced_accuracy_at_half') for report in (fitted,prior)]
        lines.append(f"| {row['label']} | {row['participant_count']} | {row['status']} | "+' | '.join(fmt(v) for v in values)+' |')
    lines += ["","## Stage2与当前限制","","### 既有按人聚合基线","",f"实际状态：`{stage2['status']}`；人级支持：`{json.dumps(support,ensure_ascii=False,sort_keys=True)}`。"]
    if single:lines += ["本次只有一个已记录条件，故没有拟合 assistance 二分类模型，也没有生成 assistance 概率、准确率或分类基线。多段录像不等于多名独立参与者；不能补造另一类别。"]
    else:
        lines += [f"嵌套按人留出状态：`{stage2_report['status']}`；实际人级覆盖：`{json.dumps(stage2_report.get('coverage'),ensure_ascii=False,sort_keys=True)}`。性能单位为参与者，不能把访谈录像或窗口数当作独立测试人数。",
                  "下表只使用外层测试人始终被所有 Stage1 生成模型排除的嵌套预测；不是最终全数据拟合或全局OOF序列上的训练成绩。所有参与者每人等权；任一所列人缺概率，该组模型指标为NA。Brier/CE越低越好；概率未经独立校准。",
                  "",
                  "| 人群 | 预测人/总人 | 已记录辅助/未辅助人数 | 预测器 | Brier | CE | Accuracy | BA | Sensitivity | Specificity | TP/TN/FP/FN |",
                  "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|"]
        for population,predictions,model_metrics,prior_metrics in [
            ('全部参与者（描述性）',stage2_report['person_predictions'],stage2_report['model_metrics'],stage2_report['fold_training_prior_metrics']),
            ('新增参与者（主要限定汇总）',[p for p in stage2_report['person_predictions'] if p['participant_id'] in new_people],stage2_report.get('new_people_only',{}).get('model_metrics'),stage2_report.get('new_people_only',{}).get('fold_training_prior_metrics'))]:
            for predictor,report in [('序列logistic',model_metrics),('每折训练人先验',prior_metrics)]:
                predicted=sum(finite(p.get('probability' if predictor=='序列logistic' else 'training_prior_probability')) for p in predictions)
                labels=f"{sum(p['target']==1 for p in predictions)}/{sum(p['target']==0 for p in predictions)}"
                confusion='/'.join(str(report['confusion'][k]) for k in ('tp','tn','fp','fn')) if report else 'NA'
                lines.append(f"| {population} | {predicted}/{len(predictions)} | {labels} | {predictor} | "+' | '.join(fmt(report.get(k) if report else None) for k in ('brier_score','cross_entropy','accuracy','balanced_accuracy','sensitivity','specificity'))+f" | {confusion} |")
        lines += ["", "每折训练先验取该折实际训练参与者中辅助条件的比例；不是全样本类别比例。次级分类阈值为p>=0.5，平局判辅助，因此某些小样本分布下先验的分类准确率可能为0，不能将该阈值现象解读为强泛化优势。主要比较保留概率Brier/CE。未加入窗口自助法置信区间。",
                  "新增人汇总保留原始外层折，训练集可包含声明的开发人；它排除开发人的测试行，但不构成完全隔离的外部测试。结果仅预测记录的分配条件，不核验实际辅助使用。",
                  "逐人概率、目标、弃权和匹配先验见 `reports/stage2_person_predictions.csv`；混淆矩阵、完整覆盖及独立重算见 `reports/stage2_nested_metrics.json`。保存的轻量折模型和变换已重放核对，未重新训练或搜索超参数。"]
        if support.get('negative_people')==support.get('positive_people',-1)+1:
            positives=support['positive_people'];denominator=support['people']-1
            lines += [f"本队列的分配人数为辅助{positives}、未辅助{support['negative_people']}。若每折其余{denominator}人均可用，留出未辅助条件的人时训练先验为{positives}/{denominator}=0.5，平局被判为辅助；留出辅助条件的人时先验为{positives-1}/{denominator}<0.5，被判为未辅助。因此该匹配先验在固定硬阈值下可得到0%准确率，这是有限队列类别构成与平局规则的结果，不是分类器有效性的强证据。同一解释适用于录像单位的匹配先验。恒定单类预测的BA=0.5只可作为描述性平凡参考；全队列多数类比例不是留出验证成绩。"]
    policy=stage2_report['policy']
    lines += [f"Stage1原始序列保留全部{len(run['stage1']['supported_labels'])+len(run['stage1']['unsupported_labels'])}个源标签，包括自定义标签；Stage2仅复制投影到固定六个协议模式，再生成156个候选描述符，拟合仅用预先列明的{policy['feature_count']}项（每模式均值、标准差、相邻绝对变化）。未观测/不支持概率仍为null。被Stage2排除的自定义标签：`{json.dumps(policy['excluded_custom_labels'],ensure_ascii=False)}`。完整规则见 `models/stage2_mode_policy.json`。"]
    binding=stage2_report.get('sealed_assignment_binding',{})
    if binding:
        lines += [f"分配条件/来源已从序列逐项核对至准备清单、父收据与封存QA/源上下文，覆盖{binding['source_count']}个源、{binding['interview_sources']}个访谈来源。其中特征网格非空的访谈为{binding['interview_sources_with_full_windows']}个；其余{len(binding['empty_interview_sources'])}个不足完整5秒网格的短源保留为空序列，并将整段时间记录为未建模，不补造短窗口或零概率。原始提取状态与派生不适用状态分别保留。"]
    nested_replay=stage2_report.get('nested_stage1_replay',{})
    if nested_replay.get('status')=='passed':
        lines += [f"已从保存的{nested_replay['generating_models']}个嵌套Stage1生成模型独立重放六个协议通道：{nested_replay['numeric_probability_cells_replayed']}个数值概率和{nested_replay['missing_probability_cells_checked']}个缺失单元均与外层折轨迹一致。索引绑定原始输入行顺序、参数文件哈希和训练/预测人及来源排除。保存的生成模型含全部{nested_replay['generator_label_channels']}个标签参数；本次轨迹数值核对范围为Stage2实际使用的六通道。未新增拟合。"]
    else:lines += ["本次未建立所有嵌套Stage1生成模型参数的独立重放；不能仅凭声明的概率来源或Stage2重放，将其称为完整端到端参数重放。"]
    recording_report=stage2_report.get('recording_unit',{})
    if recording_report.get('status') not in (None,'not_declared'):
        lines += ["","### 次级按录像训练与输出的模型","",
                  f"实际状态：`{recording_report['status']}`；覆盖：`{json.dumps(recording_report['coverage'],ensure_ascii=False,sort_keys=True)}`。",
                  "该模型直接把一段录像的六模式/18项序列描述符作为输入，输出该录像的已记录分配条件概率；不是先把每人的所有录像合成一行再拟合。训练时每人总权重为1，均分到其可用录像；插补/标准化仅用训练人并按人等权。保留既有按人聚合基线；两种单位均在本次拟合前声明并同时报告，不依成绩选方法。",
                  "下表的录像指标在人内对合格录像等权，再在人间等权；混淆矩阵可为小数，其总权重为人数。录像数不替代独立参与者数。另列每个留出人所有合格录像概率的均值；某人任一合格录像缺预测，则该人聚合概率为NA。不足5秒无完整网格的录像保留一行且概率为null。","",
                  "| 人群 | 单位 | 可评分行/独立人数 | 预测器 | Brier | CE | Accuracy | BA | F1 | Sensitivity | Specificity | TP/TN/FP/FN（加权） |",
                  "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|"]
        for population,title in [('all_people','全部参与者（描述性）'),('new_people_only','新增参与者（主要限定汇总）')]:
            reports=recording_report['reports'][population]
            for unit,model_key,prior_key in [('录像','recording_metrics','recording_fold_prior'),('人级均值','person_metrics','person_fold_prior')]:
                constant_key='recording_fixed_half_reference' if unit=='录像' else 'person_fixed_half_reference'
                for predictor,key in [('序列logistic',model_key),('每折训练人先验',prior_key),('固定p=0.5参考',constant_key)]:
                    report=reports.get(key);n=f"{report['recordings_or_people_scored']}/{report['independent_people']}" if report else 'NA'
                    confusion='/'.join(fmt(report['confusion'][k],3) for k in ('tp','tn','fp','fn')) if report else 'NA'
                    lines.append(f"| {title} | {unit} | {n} | {predictor} | "+' | '.join(fmt(report.get(k) if report else None) for k in ('brier_score','soft_cross_entropy','accuracy','balanced_accuracy','f1','recall','specificity'))+f" | {confusion} |")
        lines += ["","录像模型与基线都采用同一外层按人留出划分及嵌套Stage1轨迹；新增人汇总继续保留原折训练集。Brier/CE为概率比较，阈值>=0.5的分类指标为次级。保存的逐录像轻量模型、等人权重、训练时变换、留出概率和两层指标均已独立重算，无重新拟合。该模型预测分配条件，仍不核验实际使用，概率未经独立校准。"]
    lines += ["序列特征保留概率幅度、变化、停留与共激活；null、时间缺口及区域边界打断序列，不把概率转成互斥 one-hot 标签。末尾不足完整窗口的时间由序列文件显式记录，不填造概率。",
              "人物/手部裁切、无校准凝视、ASR省略填充词及缺乏独立事件参考仍限制解释。某字段可计算不等于其行为含义或心理特异性已获验证。","",
              "瞳孔反应可作为未来扩展：当前RGB录像未提供经过验证的瞳孔直径/反应测量，未作为当前可用测量或18项ML输入。未来须采用校准瞳孔测量、控制照明并独立验证测量质量；现有眼镜/眼部遮挡也应纳入质量评估。","",
              "## 文件索引","",
              "- `features/`：完整源/选定窗口、ML矩阵、覆盖表、字段定义和特征运行清单；不含原始模型轨迹。",
              "- `features/source_bindings/`：源绑定所需的小型封存QA、分配上下文、媒体元数据与清单；不含录像或面部轨迹。",
              "- `models/`：实际拟合的轻量 logistic 参数、折模型、OOF概率、序列、支持/弃权状态及运行清单。最终模型描述性推断文件含训练录像推断，不能替代 OOF。",
              "- `reports/source_inventory.csv`、`participant_summary.csv`：真实源哈希、profile、角色、时长与窗口数。",
              "- `reports/stage1_metrics.csv`、`fold_splits.json`：包括不支持标签的完整比较与精确人/录像划分。",
              "- `reports/X_stage1_fixed18.csv`：实际使用的固定18列输入；`stage1_input_rows.csv`：对应原始行顺序、参与者、录像、源哈希与时间。",
              "- `reports/y_stage1.csv`、`target_masks_stage1.csv`：同序的全部源标签目标与可评分掩码，目标和身份不混入输入矩阵。缺值保持空白，未提前插补；`features/ml/X_core.csv`仅为队列描述性可用性筛选，不能替代实际使用矩阵。",
              "- `reports/stage1_person_metrics.json`、`stage1_person_macro.json`：人级及新增人宏平均，完整性门槛明确。",
              "- `reports/stage2_nested_metrics.json`、`stage2_person_predictions.csv`：嵌套人级评估、匹配每折训练先验、逐人预测与新增人限定汇总；单类时明确不生成模型。",
              "- `reports/stage2_recording_unit_metrics.json`、`stage2_video_predictions.csv`、`stage2_video_person_aggregates.csv`：次级按录像训练模型的逐录像/逐人结果，包含不合格短源的null记录。`models/stage2_recording_unit/` 保留实际最终/折参数；`models/recording-unit-policy.md` 保留拟合前单位/权重声明。",
              "- `features/clips/**/research_speech_asr_uncertainty.jsonl.gz`：小型ASR不确定性时间区间及省略/未定时证据；不是补造的词级真值。",
              "- `figures/`：标准Matplotlib科研图PNG/PDF。",
              "- `figures/stage1_protocol_timeline.png/.pdf`：按预先声明的最长访谈源选取，六个协议模式分三列两行图例；参考占比与留出概率分面显示。`reports/stage1_protocol_timeline_data.json` 保留逐窗口数值、源选择及哈希。全部自定义标签仍保留在原始完整通道表格/序列中。",
              "- `audits/`：可选独立审计脚本/JSON/日志，未加入原始帧图像。",
              "- `implementation/`：与模型指纹匹配的代码、相关测试和依赖锁文件；不含预训练NN资产。",
              "- `VALIDATION.json`、`MANIFEST.json`、`SHA256SUMS.txt`：结构/哈希/划分检查及包内文件完整性。","",
              "在包根目录可用 `PYTHONPATH=implementation python -m pilot_features --help` 查看匹配代码。原环境依赖记录位于 `implementation/analysis/requirements-lock-macos-arm64.txt`。例如 `PYTHONPATH=implementation python -m pilot_features predict-modes models/stage1/model.json features/all_source_windows.jsonl.gz --out new-mode-predictions.jsonl.gz` 会重放最终全数据模型；这些训练来源的重放概率不能替代本包保存的留出评估。预训练提取权重和录像未随包提供，不能仅凭本包重建原始NN轨迹。","",
              "该包包含派生研究数据和参与者标识，按研究数据权限保存；脚本未上传任何记录。哈希和结构审计不等于独立的心理构念效度或人群泛化证明。","",
              "## 可用于论文的英文报告段落","",
              "We evaluated independent fractional-target logistic models against fold-training prior baselines using source-aligned, nonoverlapping windows. Targets represented retrospective participant-reported activity occupancy rather than independently verified cognitive states, and concurrent labels were retained. We report prediction coverage and retain unsupported folds as missing rather than averaging only successful folds. All-person estimates are distinguished from equal-person summaries restricted to participants outside the declared development set; these summaries are not an externally isolated validation cohort. Probability outputs were not independently calibrated."]
    lines += ["Pupillary responses remain a future measurement extension: the current RGB recordings do not provide validated pupil-diameter or response measurements. Calibrated pupillometry with lighting control and independent measurement-quality validation would be required before adding this channel to the available measurements or model inputs."]
    if single:lines += ["Sequence-level assignment classification was implemented but not fitted because the observed cohort contained only one recorded assistance condition. No assistance probabilities or classification performance were estimated."]
    else:
        lines += [f"Assignment classification was evaluated at the participant level using outer-participant-held-out folds with fold-specific Stage1 probability trajectories. The cohort comprised {support['people']} participants ({support['positive_people']} assigned-assisted and {support['negative_people']} assigned-unassisted); coverage was {stage2_report.get('coverage',{}).get('people_scored',0)}/{support['people']}. We retain the all-participant estimate as descriptive and separately report the declared development-excluded subset, retaining its original fold training populations. Matched baselines use each outer fold's training-participant assignment prevalence. The fixed Stage2 input policy projects probability trajectories onto the six protocol modes and uses 18 predefined descriptors; source-specific custom labels remain available in the unprojected Stage1 exports. These estimates concern recorded assignment, not verified assistance use, and remain limited by the small participant sample, prior measurement development, and lack of independent probability calibration."]
    if recording_report.get('status') not in (None,'not_declared'):
        lines += ["A separately declared secondary classifier used one recording-level sequence descriptor vector per input, with fixed L2 logistic regression and equal total training weight per participant. We retained both this recording-unit analysis and the existing person-aggregate baseline irrespective of their relative performance. Evaluation reused the same outer-person-excluded Stage1 trajectories. Recording-level metrics weight participants equally, and person-level summaries average all eligible recording probabilities only when that participant has complete eligible prediction coverage. Recordings without a complete five-second source window remain explicit ineligible null outputs; they are not counted as negative examples. The independent sample size remains the participant count."]
    lines += ["",f"可选审计文件数：{len(audit_files)}。实际输入路径和哈希仅见 MANIFEST/VALIDATION；未绑定本次模型哈希的旧审计不能当作本次通过证明。",""]
    return "\n".join(lines)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features",type=Path,default=ROOT/".local-data/results/cohort-seven-person-features-2026-12-07")
    parser.add_argument("--models",type=Path,default=ROOT/".local-data/models/cohort-seven-person-2026-12-07")
    parser.add_argument("--out",type=Path,help="New delivery directory; existing destinations are never overwritten")
    parser.add_argument("--code-root",type=Path,default=ROOT/"analysis/pilot_features")
    parser.add_argument("--audit-root",type=Path,action="append",help="Optional audit directories; default is the current cohort audit directory")
    parser.add_argument("--development-participant",action="append",help="Known development person IDs; default is the earlier FD23 participant")
    args=parser.parse_args(argv)
    features=args.features.resolve();models=args.models.resolve();code_root=args.code_root.resolve()
    out=(args.out or models/"delivery").resolve()
    check(not out.exists(),"Output exists; choose a new delivery directory")
    check(features!=out and models!=out,"Delivery must not replace source outputs")
    initial_seals=seal_inputs(features,models)
    initial_code_fingerprint=package_code_fingerprint(code_root)
    data=validate_inputs(features,models,code_root)
    feature_run,run,model,evaluation,stage2,rows,oof,sequences,splits,metrics=data
    development=set(args.development_participant or [DEFAULT_DEVELOPMENT])
    assignment_binding=validate_assignment_bindings(feature_run,run,models,sequences,rows)
    initial_seals.update(assignment_binding.pop('_seals'))
    assignment_files=assignment_binding.pop('_files')
    stage2_report=validate_stage2(models,sequences,stage2,model['labels'],development)
    stage2_report['threshold_interpretation']={'threshold':.5,'tie_prediction':'assigned_assisted',
        'primary_probability_comparisons':['Brier','cross_entropy'],
        'limitation':'A zero hard-accuracy fold-prior baseline can be a finite-cohort/tie artifact; it does not by itself establish classifier validity. Constant-class BA0.5 is a descriptive trivial reference, not a cross-validated majority baseline.'}
    stage2_report['sealed_assignment_binding']=assignment_binding
    nested_file=models/'stage2_nested_stage1_inputs.json'
    stage2_report['nested_stage1_replay']=validate_nested_generators(models,run,model,strict_json(nested_file)) if nested_file.is_file() else {'status':'not_applicable_no_nested_evaluation','all_nested_generator_replay_established':False}
    stage2_report['recording_unit']=validate_recording_stage2(models,run,sequences,development)
    dictionary=strict_json(features/"feature_dictionary.json")
    inventory,participants,coverage=inventory_and_coverage(feature_run,rows,dictionary["feature_families"])
    person_independent=evaluation["group_key"]=="participant_id"
    per_person,macro,new_people=macros(oof,model["labels"],development,person_independent)
    roots=args.audit_root or [ROOT/".local-data/extraction-audit/new-cohort-2026-12-07"]
    out.parent.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix=".cohort-package-",dir=out.parent))
    copied=[];skipped_audits=[]
    def include(source,destination):
        source=Path(source);check(source.is_file() and not source.is_symlink(),"Only regular files may be packaged")
        check(source.suffix.lower() not in FORBIDDEN_SUFFIXES,"Forbidden recording/pretrained weight in package")
        destination=Path(destination);check(not destination.is_absolute() and '..' not in destination.parts,"Unsafe package member")
        target=stage/destination;target.parent.mkdir(parents=True,exist_ok=True)
        before=sha(source);shutil.copyfile(source,target)
        check(before==sha(source)==sha(target),"Source changed while packaging: "+str(source))
        copied.append({"path":destination.as_posix(),"source":str(source.resolve()),"sha256":before})
    try:
        # Explicit directory/file policies prevent accidentally collecting raw
        # face tracks, recording caches or neural assets under large run trees.
        feature_files=[features/name for name in ('run.json','feature_dictionary.json','all_source_windows.jsonl.gz','analysis_windows.jsonl.gz','events.jsonl.gz','input_exclusions.json','all_source_features.csv','analysis_features.csv','interview_features.csv')]
        feature_files+=list(features.glob('coverage_*.csv'))
        feature_files+=list((features/'clips').rglob('research_speech_asr_uncertainty.jsonl.gz'))
        feature_files+=[p for p in (features/'ml').rglob('*') if p.is_file() and p.suffix.lower() in {'.json','.gz','.csv'}]
        for p in sorted(set(feature_files)):
            if p.is_file():include(p,Path('features')/p.relative_to(features))
        for recording in feature_run['recordings']:
            parent=Path(recording['parent_receipt'])
            check(not contains_raw_keys(strict_json(parent)),"Parent receipt unexpectedly embeds raw landmarks; exclude those arrays before delivery")
            include(parent,Path('features/source_receipts')/(recording['source_sha256']+'.json'))
        for binding in assignment_files:
            source=Path(binding['source']);check(not contains_raw_keys(strict_json(source)),'Sealed source metadata unexpectedly contains raw landmarks')
            include(source,Path('features/source_bindings')/binding['destination'])
        export_audits={}
        for recording in feature_run['recordings']:
            parent=Path(recording['parent_receipt']).resolve()
            if ROOT not in parent.parents:continue
            expected_person=next(r['participant_id'] for r in inventory if r['source_sha256']==recording['source_sha256'])
            for ancestor in parent.parents:
                if ancestor==ROOT:break
                path=ancestor/'audit.json'
                if path.is_file():
                    audit=strict_json(path)
                    if audit.get('participant_id')==expected_person:
                        export_audits[ancestor.resolve()]=audit['participant_id'];break
        for directory,person in sorted(export_audits.items(),key=lambda item:str(item[0])):
            safe_name=hashlib.sha256(str(directory).encode()).hexdigest()[:12]
            for name in ('audit.json','batch.json','scoped_admission.json','scoped_subset_result.json','bad-recovery-result.json'):
                path=directory/name
                if path.is_file():
                    check(not contains_raw_keys(strict_json(path)),'Export audit unexpectedly embeds raw landmarks')
                    include(path,Path('features/source_export_audits')/safe_name/name)
        for p in model_package_files(models,run):
            if p.suffix=='.json':check(not contains_raw_keys(strict_json(p)),'Raw landmark data in a declared model artifact')
            elif p.name.endswith('.jsonl.gz'):check(not any(contains_raw_keys(row) for row in jsonl(p)),'Raw landmark data in a declared model JSONL artifact')
            include(p,Path('models')/p.relative_to(models))
        audit_files=[];audit_model_bindings=[]
        for index,root in enumerate(roots):
            root=root.resolve()
            if not root.is_dir():continue
            for p in sorted(root.iterdir()):
                if not p.is_file() or p.is_symlink() or p.suffix.lower() not in {'.json','.csv','.log','.txt','.md','.py'}:continue
                bound=None
                if p.suffix=='.json':
                    value=strict_json(p)
                    if contains_raw_keys(value):skipped_audits.append({'path':str(p),'reason':'raw_landmark_keys'});continue
                    bindings=[value.get(k) for k in ('source_model_run_sha256','model_run_sha256') if isinstance(value,dict) and value.get(k)]
                    check(len(set(bindings))<=1,'Audit declares conflicting model-run hash bindings: '+str(p))
                    bound=bindings[0] if bindings else None
                    if bound and bound!=sha(models/'run.json'):
                        skipped_audits.append({'path':str(p),'reason':'different_model_run_hash'});continue
                    audited_new=value.get('participant_roles',{}).get('new_held_out_people') if isinstance(value,dict) else None
                    if bound and audited_new is not None and set(audited_new)!=set(new_people):
                        skipped_audits.append({'path':str(p),'reason':'different_new_participant_population'});continue
                    is_model_audit=isinstance(value,dict) and ('audit' in p.stem.lower() or 'checks_total' in value or isinstance(value.get('checks'),list))
                    if bound and is_model_audit and value.get('status') not in {'pass','passed','complete'}:
                        raise ValueError('Independent model audit did not pass: '+str(p))
                destination=Path('audits')/(str(index)+'-'+root.name)/p.name
                if bound:audit_model_bindings.append({'path':destination.as_posix(),'model_run_sha256':bound,'status':value.get('status'),'kind':'independent_audit' if is_model_audit else 'bound_run_metadata'})
                include(p,destination);audit_files.append(destination.as_posix())
        for p in sorted(code_root.glob('*.py')):include(p,Path('implementation/pilot_features')/p.name)
        for pattern in ('test_temporal*.py','test_assistance_sequence.py','test_two_stage.py','test_research*.py'):
            for p in sorted((ROOT/'analysis/tests').glob(pattern)):
                destination=Path('implementation/tests')/p.name
                if not (stage/destination).exists():include(p,destination)
        for p in [Path(__file__).resolve(),ROOT/'analysis/pyproject.toml',ROOT/'analysis/requirements-lock-macos-arm64.txt',ROOT/'analysis/requirements-openface-inference.txt']:
            if p.is_file():include(p,Path('implementation')/p.relative_to(ROOT))
        for name in ('run-remaining-cohort.py','extract-0B-verified-subset.py','extract-0B-timing-recovery.py','extract-0B-audio-recovery.py'):
            path=ROOT/'scripts'/name
            if path.is_file():include(path,Path('implementation/scripts')/name)
        for index,root in enumerate(roots):
            for name in ('frozen-code','frozen-code-pts-recovery','frozen-code-audio-recovery'):
                snapshot=root/name/'pilot_features'
                if not snapshot.is_dir():continue
                files=sorted(snapshot.glob('*.py'))
                for path in files:include(path,Path('implementation/extraction_snapshots')/(str(index)+'-'+name)/'pilot_features'/path.name)
        write_csv(stage/'reports/source_inventory.csv',inventory)
        write_csv(stage/'reports/participant_summary.csv',participants)
        write_csv(stage/'reports/coverage_by_participant.csv',coverage)
        write_csv(stage/'reports/stage1_metrics.csv',metrics)
        write_json(stage/'reports/fold_splits.json',{'evaluation_scope':evaluation['evaluation_scope'],'folds':splits})
        write_json(stage/'reports/stage1_person_metrics.json',per_person)
        write_json(stage/'reports/stage1_person_macro.json',{'development_participants':sorted(development),'new_people':new_people,
                                                          'person_independent_evaluation':person_independent,'results':macro})
        prepared_training=jsonl(models/'labels/temporal_training_windows.jsonl.gz')
        names=model['feature_names'];labels=model['labels']
        feature_map={identity(r):r for r in rows};n=len(prepared_training)
        input_coverage={'rows':n,'features':names,'joint_observed_rows':sum(all(finite(r['features'].get(name)) for name in names) for r in prepared_training),
                        'per_feature':[{'feature':name,'all_rows':n,'observed_rows':sum(finite(r['features'].get(name)) for r in prepared_training),
                            'qualifying_rows':sum(feature_map[identity(r)]['qualification'].get(name) is True for r in prepared_training),
                            'observed_qualifying_rows':sum(finite(r['features'].get(name)) and feature_map[identity(r)]['qualification'].get(name) is True for r in prepared_training)} for name in names],
                        'interpretation':'Observed input coverage before imputation. Qualification is the predeclared channel/opportunity mask; missing values remain blank in X. Fold-training imputation is not observed data.'}
        input_coverage['joint_observed_fraction']=input_coverage['joint_observed_rows']/n if n else None
        for field in input_coverage['per_feature']:
            field['observed_fraction_all']=field['observed_rows']/n if n else None
            field['completion_fraction_qualifying']=field['observed_qualifying_rows']/field['qualifying_rows'] if field['qualifying_rows'] else None
        stage2_report['stage1_input_coverage']=input_coverage
        write_json(stage/'reports/stage1_input_coverage.json',input_coverage);write_csv(stage/'reports/stage1_input_coverage.csv',input_coverage['per_feature'])
        write_csv(stage/'reports/X_stage1_fixed18.csv',[{name:r['features'].get(name) for name in names} for r in prepared_training],names)
        write_csv(stage/'reports/stage1_input_rows.csv',[{'input_row':i,**{k:r.get(k) for k in ('row_id','participant_id','response_id','source_sha256','start','end')}} for i,r in enumerate(prepared_training)],['input_row','row_id','participant_id','response_id','source_sha256','start','end'])
        write_csv(stage/'reports/y_stage1.csv',[{label:r['target_fractions'].get(label) for label in labels} for r in prepared_training],labels)
        write_csv(stage/'reports/target_masks_stage1.csv',[{label:r['target_masks'].get(label) for label in labels} for r in prepared_training],labels)
        write_json(stage/'reports/stage2_nested_metrics.json',stage2_report)
        write_csv(stage/'reports/stage2_person_predictions.csv',
                  [{**p,'development_person':p['participant_id'] in development} for p in stage2_report['person_predictions']],
                  ['participant_id','development_person','target','probability','prediction','training_prior_probability','abstention_reason','fold_status'])
        recording_report=stage2_report['recording_unit']
        write_json(stage/'reports/stage2_recording_unit_metrics.json',recording_report)
        if recording_report['recording_predictions']:
            write_csv(stage/'reports/stage2_video_predictions.csv',[{**r,'development_person':r['participant_id'] in development} for r in recording_report['recording_predictions']])
            write_csv(stage/'reports/stage2_video_person_aggregates.csv',[{**r,'development_person':r['participant_id'] in development} for r in recording_report['person_predictions']])
        (stage/'figures').mkdir();label_key=figure(metrics,stage/'figures/stage1_brier_vs_prior.png',evaluation['evaluation_scope'])
        write_json(stage/'reports/stage1_figure_label_key.json',label_key)
        timeline=protocol_timeline(sequences,prepared_training,feature_run['recordings'],stage/'figures/stage1_protocol_timeline.png',person_independent=person_independent)
        write_json(stage/'reports/stage1_protocol_timeline_data.json',timeline)
        (stage/'README-ZH.md').write_text(readme(feature_run,run,evaluation,stage2,participants,metrics,macro,new_people,development,audit_files,stage2_report))
        validation={'status':'passed','completed_utc':datetime.now(timezone.utc).isoformat(),
                    'features_run_sha256':sha(features/'run.json'),'feature_windows_sha256':sha(features/'all_source_windows.jsonl.gz'),
                    'models_run_sha256':sha(models/'run.json'),'model_code_fingerprint':run['code_fingerprint'],
                    'feature_code_fingerprint':feature_run['code_fingerprint'],'packaged_code_fingerprint':package_code_fingerprint(code_root),
                    'source_recordings':len(inventory),'participants':len(participants),'oof_windows':len(oof),'sequence_recordings':len(sequences),
                    'labels':model['labels'],'exact_source_fold_isolation':True,'participant_fold_isolation':person_independent,
                    'unsupported_fold_probabilities_retained_as_null':True,'sequence_source_time_join_exact':True,
                    'independent_complete_label_brier_ce_replay':True,'parent_receipt_hashes_verified':len(inventory),
                    'stage2_status':stage2['status'],'stage2_model_present':stage2.get('model') is not None,
                    'sealed_assignment_binding':assignment_binding,
                    'stage2_nested_status':stage2_report['status'],'stage2_nested_coverage':stage2_report.get('coverage'),
                    'stage2_fixed_six_projection_and_18_features_verified':True,
                    'stage2_descriptor_transform_and_fold_prediction_replay':{
                        'status':'passed_for_saved_models' if any(f['model_present'] for f in stage2_report['fold_splits']) else 'not_applicable_no_fitted_fold_models',
                        'fold_models_checked':sum(f['model_present'] for f in stage2_report['fold_splits']),
                        'numeric_person_probabilities_checked':sum(finite(p.get('probability')) for p in stage2_report['person_predictions'])},
                    'nested_stage1_generator_replay':stage2_report['nested_stage1_replay'],
                    'recording_unit_stage2':{'status':recording_report['status'],'coverage':recording_report.get('coverage'),'fold_models_replayed':recording_report.get('fold_models_replayed')},
                    'protocol_timeline':{k:v for k,v in timeline.items() if k!='data'},
                    'audit_files_included':audit_files,'audit_model_run_bindings':audit_model_bindings,'audits_skipped':skipped_audits,
                    'scope':'Structural/source-binding, metric-arithmetic and declared-fold provenance audit; not independent event accuracy, calibration or cognitive-state validation.'}
        write_json(stage/'VALIDATION.json',validation)
        # The artifacts parsed for validation must be the very same bytes copied
        # into the package, even if an upstream process mutates a non-run file.
        verify_input_seals(initial_seals)
        check(package_code_fingerprint(code_root)==initial_code_fingerprint==run['code_fingerprint']==package_code_fingerprint(stage/'implementation/pilot_features'),'Implementation changed during packaging or packaged code differs')
        check(all(sha(recording['parent_receipt'])==recording['parent_receipt_sha256'] for recording in feature_run['recordings']),'Parent receipt changed during packaging')
        files=sorted(p for p in stage.rglob('*') if p.is_file())
        manifest={'format':'cohort-results-package-v1','input_artifacts':copied,
                  'files':[{'path':p.relative_to(stage).as_posix(),'sha256':sha(p),'bytes':p.stat().st_size} for p in files],
                  'excluded':'Recordings, source-frame images, raw landmark/track artifacts and pretrained neural weights; fitted lightweight logistic coefficients are included.'}
        write_json(stage/'MANIFEST.json',manifest)
        (stage/'SHA256SUMS.txt').write_text(''.join(f"{r['sha256']}  {r['path']}\n" for r in manifest['files'])+f"{sha(stage/'MANIFEST.json')}  MANIFEST.json\n")
        archive=stage/'COHORT-RESEARCH-RESULTS.zip'
        with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
            for p in sorted(stage.rglob('*')):
                if p.is_file() and p!=archive:z.write(p,p.relative_to(stage).as_posix())
        with zipfile.ZipFile(archive) as z:
            check(z.testzip() is None,"ZIP integrity check failed")
            for member in z.namelist():check(Path(member).suffix.lower() not in FORBIDDEN_SUFFIXES,"Forbidden binary media/weights entered ZIP")
        stage.rename(out)
        print(json.dumps({'status':'passed','delivery':str(out),'package':str(out/archive.name),'bytes':(out/archive.name).stat().st_size,
                          'sha256':sha(out/archive.name),'participants':len(participants),'source_recordings':len(inventory),
                          'stage2_status':stage2['status']},ensure_ascii=False,indent=2))
    except BaseException:
        shutil.rmtree(stage,ignore_errors=True)
        raise


if __name__=='__main__':main()
