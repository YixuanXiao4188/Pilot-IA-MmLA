#!/usr/bin/env python3
"""Read-only, once-per-receipt validation of the frozen raw extraction queue."""
import argparse
from collections import Counter
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time

WORKSPACE=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(WORKSPACE/'analysis'))
from pilot_features.research_pipeline import validate_saved_receipt,partial_derivation_admission
from pilot_features.common import code_fingerprint


def now():return datetime.now(timezone.utc).isoformat()
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def fingerprint(directory):
    digest=hashlib.sha256()
    for path in sorted(directory.glob('*.py')):
        digest.update(path.name.encode());digest.update(path.read_bytes())
    return digest.hexdigest()


def verify_audio_reuse(path,receipt,source):
    parent=path.parent
    manifest=json.loads((parent/'derived_manifest.json').read_text())['files']
    qa=json.loads((parent/'qa/quality_report.json').read_text())
    def sealed(name):
        if name not in manifest or sha(parent/name)!=manifest[name]['sha256']:
            raise ValueError('Audio recovery evidence is not sealed: '+name)
        return json.loads((parent/name).read_text())
    audio=sealed('audio_timestamp_recovery.json');reuse=sealed('raw_visual_reuse.json')
    if audio!=receipt.get('audio_timestamp_recovery') or audio!=receipt['audio'].get('metadata',{}).get('audio_timestamp_recovery') or audio!=qa.get('audio_timestamp_recovery'):
        raise ValueError('Audio timing recovery differs across receipt/audio/QA evidence')
    expected={'policy':'exact-source-overlapping-audio-PTS-quarantine-v1','source_sha256':source,'sample_rate':16000,
              'native_overlap_signatures':[[7,6398,7168],[15,14209,14590],[52,51194,52097]],
              'resampled_overlap_signatures':[[7,2116,2373],[15,4720,4847],[52,17048,17349]],
              'invalid_sample_ranges':[[1796,2710],[4400,5184],[16728,17686]],'guard_seconds':.02,
              'zero_padding_sample_count':2656,'zero_padding_is_known_missing_not_observed_silence':True,
              'no_clock_shift':True,'no_concatenation':True,'no_source_bytes_changed':True,'original_audio_status':'unavailable'}
    if any(audio.get(k)!=value for k,value in expected.items()):raise ValueError('Audio recovery differs from exact source-scoped policy')
    if audio.get('valid_intervals')!=receipt['audio'].get('valid_intervals'):raise ValueError('Recovered audio valid exposure differs')
    for a,b in audio['invalid_sample_ranges']:
        if any(max(a/16000,s)<min(b/16000,e)-1e-12 for s,e in audio['valid_intervals']):
            raise ValueError('Masked audio samples counted as valid exposure')
    if reuse!=receipt.get('raw_visual_reuse') or reuse!=qa.get('raw_visual_reuse'):
        raise ValueError('Visual reuse ledger differs across sealed QA and receipt')
    if reuse.get('policy')!='sealed-exact-source-visual-copy-audio-only-recovery-v1' or reuse.get('source_sha256')!=source or reuse.get('visual_and_openface_nn_rerun') is not False:
        raise ValueError('Unapproved visual model reuse policy')
    old=Path(reuse['parent_receipt']).resolve();expected_old=(parent.parents[1]/'extraction.json').resolve()
    if old!=expected_old or sha(old)!=reuse['parent_receipt_sha256'] or sha(old.parent/'derived_manifest.json')!=reuse['parent_manifest_sha256']:
        raise ValueError('Reused visual parent identity/digests changed')
    original=json.loads(old.read_text());old_manifest=json.loads((old.parent/'derived_manifest.json').read_text())['files']
    if original['source']['sha256']!=source or original['audio']['status']!='unavailable' or original.get('extractors_completed') is not False:
        raise ValueError('Original failed audio receipt was not preserved')
    names={'visual/visual_metadata.json','visual/visual_samples.jsonl.gz','openface/openface.metadata.json','openface/openface.samples.jsonl.gz'}
    if {item['relative_file'] for item in reuse['copied_raw_files']}!=names:raise ValueError('Visual reuse ledger scope changed')
    for item in reuse['copied_raw_files']:
        name=item['relative_file'];old_file=old.parent/name;new_file=parent/name
        if not (sha(old_file)==sha(new_file)==item['source_sha256']==item['copied_sha256']==old_manifest[name]['sha256']):
            raise ValueError('Reused raw neural output bytes differ: '+name)
        if old_file.stat().st_size!=new_file.stat().st_size or new_file.stat().st_size!=item['bytes']:
            raise ValueError('Reused raw neural output sizes differ: '+name)
    if receipt['audio'].get('status')!='complete' or receipt['audio'].get('asr_status') not in ['complete','complete_with_untimed_words']:
        raise ValueError('Recovered audio/ASR engine has not completed')
    return {'parent_receipt':str(old),'parent_receipt_sha256':sha(old),'audio_recovery_proof_sha256':sha(parent/'audio_timestamp_recovery.json'),
            'raw_visual_reuse_sha256':sha(parent/'raw_visual_reuse.json'),'all_four_neural_raw_files_bitwise_equal':True,
            'invalid_audio_sample_count':2656,'valid_audio_excludes_all_masks':True}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--minutes',type=float,default=20)
    parser.add_argument('--poll-seconds',type=float,default=45)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--stop-count',type=int,default=90)
    parser.add_argument('--milestones',default='30,50,70,90')
    parser.add_argument('--log-file',type=Path)
    parser.add_argument('--revalidate-failed',action='store_true')
    args=parser.parse_args()
    if not 0<args.poll_seconds<=45:parser.error('Poll interval must be in(0,45]seconds')
    audit=Path(__file__).resolve().parent
    root=WORKSPACE/'.local-data/results/new-cohort-2026-12-07'
    expected='e3d30015f661b964ddce9265b89343bd35fce130082da52646a6a4873cd6b691'
    frozen=audit/'frozen-code/pilot_features'
    recovery_source='f9de768c55008be3a9c16483044c6e2c62b2b6cc70700a7ab8731ed90c8b2ad2'
    recovery_fingerprint='73b4282e8fe8680afbfc6d3d896087ea93538889802cf6c06044533888ee94ec'
    recovery_frozen=audit/'frozen-code-pts-recovery/pilot_features'
    audio_fingerprint='5a02616242650f19178883f029d86e9f89c79e042edd6706f44aa5cd88ff8808'
    audio_frozen=audit/'frozen-code-audio-recovery/pilot_features'
    output=audit/'validation-progress.json'
    resolution_file=audit/'validation-alert-resolutions.json'
    resolutions=json.loads(resolution_file.read_text()) if resolution_file.is_file() else []
    records={};alerts=[];alert_keys=set();start=time.monotonic()
    milestones=[int(x) for x in args.milestones.split(',') if x]
    prior=None
    if args.resume and output.is_file():
        prior=json.loads(output.read_text())
        if prior.get('expected_raw_fingerprint')!=expected or prior.get('raw_root')!=str(root):
            raise ValueError('Resume state differs from frozen raw validation scope')
        records.update(prior['records']);alerts.extend(prior.get('alerts',[]))
    announced={value for value in milestones if value<=len(records)}
    revalidated=set()
    progress={'status':'monitoring','started_utc':now(),'expected_raw_fingerprint':expected,'raw_root':str(root),
              'poll_seconds':args.poll_seconds,'validation_policy':'validate_saved_receipt(allow_partial_derivations=True, verify_seal=True), once per immutable receipt. No models/inference or source mutation.',
              'records':records,'alerts':alerts,'resumed_verified_receipt_count':len(records),'target_receipts':args.stop_count,
              'prior_monitoring_started_utc':prior.get('started_utc') if prior else None,
              'script_sha256':sha(Path(__file__)),'monitor_pid':os.getpid(),
              'validator_code_fingerprint':code_fingerprint(),'monitor_duration_minutes':args.minutes}

    def emit(value):
        line=json.dumps(value)
        print(line,flush=True)
        if args.log_file:
            with args.log_file.open('a') as stream:stream.write(line+'\n')

    def alert(key,reason,path=None):
        if key in alert_keys:return
        alert_keys.add(key)
        item={'utc':now(),'reason':reason,'receipt':str(path) if path else None}
        alerts.append(item)
        emit({'event':'ALERT',**item})

    def save():
        resolved_alerts=[item for resolution in resolutions for item in resolution['original_alerts']]
        active_alerts=[item for item in alerts if item not in resolved_alerts]
        canonical={}
        for key,record in records.items():
            if record['validation']!='validation_failed':canonical[record.get('source_sha256') or key]=key
        observed={record.get('source_sha256') or key:record['source_group_label'] for key,record in records.items()}
        distinct=set(observed)
        progress.update(updated_utc=now(),elapsed_seconds=round(time.monotonic()-start,2),
                        counts={'seen_receipts':len(records),'validated_complete':sum(r['validation']=='validated_complete' for r in records.values()),
                                'seen_distinct_sources':len(distinct),'validated_distinct_sources':len(canonical),
                                'validated_known_ASR_untimed_partial':sum(r['validation']=='validated_known_ASR_untimed_partial' for r in records.values()),
                                'validated_known_selected_region_boundary_partial':sum(r['validation']=='validated_known_selected_region_boundary_partial' for r in records.values()),
                                'validated_known_no_full_window_source':sum(r['validation']=='validated_known_no_full_window_source' for r in records.values()),
                                'validation_failed':sum(r['validation']=='validation_failed' and not r.get('superseded_by') for r in records.values()),
                                'historical_failed_receipts':sum(r['validation']=='validation_failed' for r in records.values()),'alerts':len(alerts),
                                'active_alerts':len(active_alerts),'resolved_historical_alerts':len(alerts)-len(active_alerts)},
                        literal_asr_status_counts=dict(Counter(r['literal_statuses'].get('asr_status') for r in records.values())),
                        source_receipt_counts=dict(Counter(observed.values())),
                        canonical_source_receipt_counts=dict(Counter(records[key]['source_group_label'] for key in canonical.values())),
                        receipt_path_counts=dict(Counter(r['source_group_label'] for r in records.values())),canonical_receipts_by_source=canonical,
                        alert_resolution_file=str(resolution_file),active_alerts=active_alerts)
        tmp=output.with_suffix('.tmp')
        tmp.write_text(json.dumps(progress,indent=2,allow_nan=False)+'\n');tmp.replace(output)

    try:
        while True:
            actual=fingerprint(frozen)
            progress['observed_frozen_code_fingerprint']=actual
            if actual!=expected:alert('frozen_code_changed','Frozen raw code fingerprint changed: '+actual)
            paths=set(root.glob('*/clips/*/extraction.json'))|set(root.glob('*/clips/*/attempts/*/extraction.json'))
            for path in sorted(paths):
                key=str(path.resolve())
                current=sha(path)
                previous=records.get(key)
                if key in records:
                    if current!=records[key]['receipt_sha256']:
                        alert('receipt_changed:'+key,'Previously validated raw receipt changed',path)
                        continue
                    if not (args.revalidate_failed and records[key]['validation']=='validation_failed' and key not in revalidated):continue
                    revalidated.add(key)
                record={'receipt':key,'receipt_sha256':current,'source_group_label':path.relative_to(root).parts[0],
                        'response_id':path.parent.name,'validated_utc':now(),'validation':'validation_failed','literal_statuses':{}}
                try:
                    receipt=json.loads(path.read_text())
                    audio=receipt.get('audio',{});ref=receipt.get('export_reference',receipt.get('response_context',{}))
                    literal={name:receipt.get(name,{}).get('status') for name in ['visual','openface','audio','visual_events','openface_summaries','acoustics','language','research']}
                    literal.update({name:audio.get(name) for name in ['asr_status','vad_status','pitch_status']})
                    literal.update({'all_content.'+name:item.get('status') for name,item in receipt.get('all_content',{}).items() if isinstance(item,dict)})
                    record.update(participant_id=ref.get('participant_id'),source_sha256=receipt.get('source',{}).get('sha256'),
                                  response_id=ref.get('response_id',path.parent.name),
                                  role=ref.get('role'),question_id=ref.get('question_id'),code_fingerprint=receipt.get('code_fingerprint'),
                                  original_suite_steps_finished=receipt.get('suite_steps_finished'),literal_statuses=literal,
                                  declared_asr_language=audio.get('metadata',{}).get('asr',{}).get('language'),
                                  timed_word_count=audio.get('metadata',{}).get('timed_word_count'),
                                  untimed_word_count=audio.get('metadata',{}).get('untimed_word_count'))
                    special=record['source_sha256']==recovery_source
                    audio_attempt=special and path.parent.name=='audio-recovery' and path.parent.parent.name=='attempts'
                    expected_receipt_fingerprint=(audio_fingerprint if audio_attempt else recovery_fingerprint) if special else expected
                    if record['code_fingerprint']!=expected_receipt_fingerprint:
                        alert('receipt_code:'+key,'Raw receipt fingerprint differs from its source-scoped frozen queue',path)
                        raise ValueError('Unexpected source-scoped raw extraction fingerprint')
                    language=record['declared_asr_language']
                    if language not in [None,'en','english','English']:
                        alert('language:'+key,'New declared ASR language: '+str(language),path)
                    if audio.get('asr_status') in ['complete','complete_with_untimed_words'] and language is None:
                        alert('language_missing:'+key,'Completed ASR has no declared language',path)
                    validate_saved_receipt(path,allow_partial_derivations=True)
                    if special:
                        selected_frozen=audio_frozen if audio_attempt else recovery_frozen
                        if fingerprint(selected_frozen)!=expected_receipt_fingerprint:
                            raise ValueError('Source-scoped recovery frozen bytes differ from approved fingerprint')
                        base={p.name:sha(p) for p in frozen.glob('*.py')}
                        recovered={p.name:sha(p) for p in selected_frozen.glob('*.py')}
                        changed={name for name in set(base)|set(recovered) if base.get(name)!=recovered.get(name)}
                        if changed!={'media.py','pipeline.py'}:
                            raise ValueError('Recovery fork changes files beyond the approved media/pipeline pair')
                        proof=receipt.get('source_timing_recovery')
                        if not isinstance(proof,dict) or proof.get('source_sha256')!=recovery_source or proof.get('masked_visual_windows')!=[[0,5]]:
                            raise ValueError('Known recovery source lacks the approved sealed quarantine')
                        record['source_scoped_fingerprint_exception']={'source_sha256':recovery_source,'fingerprint':expected_receipt_fingerprint,
                            'frozen_bytes_verified':True,'only_changed_files':sorted(changed),
                            'sealed_recovery_proof_sha256':sha(path.parent/'source_timing_recovery.json'),
                            'original_media_status':proof.get('original_media_status'),'masked_visual_windows':proof['masked_visual_windows']}
                        if audio_attempt:record['audio_only_recovery_validation']=verify_audio_reuse(path,receipt,recovery_source)
                    sealed_duration=json.loads((path.parent/'media.json').read_text())['container_duration_seconds']
                    admission=partial_derivation_admission(receipt,duration_seconds=sealed_duration)
                    policy=admission.get('policy') if admission else None
                    record['partial_admission_policy']=policy
                    if receipt.get('suite_steps_finished') is True:record['validation']='validated_complete'
                    elif policy=='successful-raw-inference-with-untimed-ASR-v1':record['validation']='validated_known_ASR_untimed_partial'
                    elif policy=='successful-raw-inference-with-selected-region-word-boundary-v1':record['validation']='validated_known_selected_region_boundary_partial'
                    elif policy=='successful-raw-inference-with-no-full-window-v1':record['validation']='validated_known_no_full_window_source'
                    else:raise ValueError('Validated partial has no explicitly reviewed admission policy: '+str(policy))
                    if audio.get('asr_status') not in ['complete','complete_with_untimed_words'] and policy!='successful-raw-inference-with-no-full-window-v1':
                        alert('asr_status:'+key,'Unexpected literal ASR status: '+str(audio.get('asr_status')),path)
                    record['seal_and_source_bindings_verified']=True
                    if audio_attempt:
                        old_key=record['audio_only_recovery_validation']['parent_receipt']
                        if old_key not in records or records[old_key]['validation']!='validation_failed':
                            raise ValueError('Audio-only recovery has no preserved failed monitor parent')
                        old_record=records[old_key]
                        original_alerts=[item for item in alerts if item.get('receipt')==old_key]
                        resolution={'resolved_utc':now(),'receipt':old_key,'new_canonical_receipt':key,
                            'policy':'superseded-by-sealed-audio-only-recovery-v1','original_validation_record':dict(old_record),
                            'original_alerts':original_alerts,'old_receipt_sha256':old_record['receipt_sha256'],
                            'new_receipt_sha256':current,'evidence':record['audio_only_recovery_validation'],
                            'resolution':'Old raw failure remains unchanged. A separately validated complete audio-only attempt supersedes it for this one distinct source; copied neural raw files are bitwise identical.'}
                        resolutions.append(resolution);old_record['superseded_by']=key
                        resolution_file.write_text(json.dumps(resolutions,indent=2,allow_nan=False)+'\n')
                        emit({'event':'ALERT_RESOLVED','receipt':old_key,'new_canonical_receipt':key,'policy':resolution['policy'],'historical_failure_preserved':True})
                    if previous and previous['validation']=='validation_failed':
                        record['initial_validation_record']=previous
                        original_alerts=[item for item in alerts if item.get('receipt')==key and
                                         (item['reason'].startswith('Raw suite is partial outside known') or item['reason'].startswith('ValueError: Partial derivation reuse') or
                                          (policy=='successful-raw-inference-with-no-full-window-v1' and item['reason'] in
                                           ['Unexpected literal ASR status: insufficient_speech',
                                            'ValueError: No-full-window admission requires sealed source duration below five seconds']))]
                        resolution={'resolved_utc':now(),'receipt':key,'unchanged_receipt_sha256':current,
                                    'admission_policy':policy,'original_validation_record':previous,'original_alerts':original_alerts,
                                    'validator_code_fingerprint':progress['validator_code_fingerprint'],
                                    'validator_module_sha256':sha(Path(validate_saved_receipt.__code__.co_filename)),
                                    'admission_evidence':admission,
                                    'resolution':'Revalidated sealed original artifacts under the explicitly recorded strict reuse policy; raw status/flags/bytes unchanged. No completed-ASR or ML-window claim is added.'}
                        resolutions.append(resolution)
                        resolution_file.write_text(json.dumps(resolutions,indent=2,allow_nan=False)+'\n')
                        emit({'event':'ALERT_RESOLVED','receipt':key,'admission_policy':policy,'original_alerts_preserved':True})
                except Exception as exc:
                    record['validation']='validation_failed'
                    record['validation_error']=f'{type(exc).__name__}: {exc}'
                    if record.get('literal_statuses',{}).get('asr_status') not in ['complete','complete_with_untimed_words']:
                        alert('asr_status:'+key,'Unexpected literal ASR status: '+str(record.get('literal_statuses',{}).get('asr_status')),path)
                    alert('validation:'+key,record['validation_error'],path)
                records[key]=record
                save()
            save()
            for value in milestones:
                if progress['counts']['seen_distinct_sources']>=value and value not in announced:
                    announced.add(value)
                    emit({'event':'MILESTONE','milestone':value,**progress['counts'],'source_receipt_counts':progress['source_receipt_counts']})
            if args.stop_count and progress['counts']['validated_distinct_sources']>=args.stop_count and not progress['active_alerts']:
                progress['status']='all_requested_receipts_validated';save();break
            if time.monotonic()-start>=args.minutes*60:
                progress['status']='bounded_monitoring_complete';save();break
            time.sleep(min(args.poll_seconds,max(0,args.minutes*60-(time.monotonic()-start))))
    except KeyboardInterrupt:
        progress['status']='interrupted';save()
    emit({'event':'MONITOR_FINISHED','status':progress['status'],**progress['counts'],'output':str(output)})


if __name__=='__main__':main()
