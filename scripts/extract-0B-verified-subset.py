#!/usr/bin/env python3
"""Run only the independently verified members of one blocked local export.

The original failed audit is preserved. This controller never admits the single
nonmonotonic recording and never writes a terminal batch.json.
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import re
import sys

ROOT=Path(__file__).resolve().parents[1]
EXPECTED_CODE='e3d30015f661b964ddce9265b89343bd35fce130082da52646a6a4873cd6b691'
BAD_ID='B480614D-2852-430A-89F9-89CD0E0B1525'
BAD_SHA='f9de768c55008be3a9c16483044c6e2c62b2b6cc70700a7ab8731ed90c8b2ad2'


def require(condition,message):
    if not condition:raise ValueError(message)


def main():
    from pilot_features.common import code_fingerprint,sha256,write_json,write_jsonl,verify_artifacts
    from pilot_features.exports import ExportSource
    from pilot_features.media import probe_media
    from pilot_features.runner import _extract_recording,MEDIA_SUFFIXES
    require(code_fingerprint()==EXPECTED_CODE,'Use the unchanged frozen-code PYTHONPATH, not the current package')
    out=ROOT/'.local-data/results/new-cohort-2026-12-07/P01';out.mkdir(parents=True,exist_ok=True)
    lock=(out/'verified-subset.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    audit_path=out/'audit.json';audit=json.loads(audit_path.read_text());audit_sha=sha256(audit_path)
    require(not (out/'batch.json').exists(),'A terminal export batch already exists; never duplicate it')
    require(not audit['integrity_pass'] and audit['issues']==[] and audit['missing_files']==[] and audit['unexpected_files']==[],'Only the isolated media timing failure is admitted')
    require(audit['media_decode_requested'] is True and all(f.get('verified') is True for f in audit['files']),'Original full decode/file verification is required')
    bad=[r for r in audit['responses'] if r.get('issues')]
    require(len(bad)==1 and bad[0]['id']==BAD_ID and bad[0]['issues']==['Nonmonotonic video PTS'] and bad[0]['media']['issues']==['Nonmonotonic video PTS'],'Unexpected export/media failure; do not widen this admission')
    decoded=bad[0]['media']['decoded']
    require(decoded['0']['nonmonotonic']==1 and decoded['1']['nonmonotonic']==0,'Unexpected timing failure count')
    safe_rows=[r for r in audit['responses'] if r['id']!=BAD_ID]
    require(all(not r['issues'] and r['media']['status']=='pass' for r in safe_rows),'A proposed safe response did not pass its complete original media audit')
    verified={r['path']:r for r in audit['files']};source_path=Path(audit['source'])
    require(source_path.is_file() and not source_path.is_symlink(),'Original local ZIP is unavailable')
    jobs=[];annotations=[];safe_media={r['relativeFile']:r['media'] for r in safe_rows}
    with ExportSource(source_path) as source:
        with source.open('session.json') as stream:session_bytes=stream.read()
        require(hashlib.sha256(session_bytes).hexdigest()==verified['session.json']['sha256'],'Session metadata changed since the preserved audit')
        session=json.loads(session_bytes);manifest=source.json('manifest.json')
        require(all(name in verified and row['sha256']==verified[name]['sha256'] for name,row in manifest['files'].items()),'Manifest file digests differ from the preserved audit')
        require(manifest['files'][bad[0]['relativeFile']]['sha256']==BAD_SHA,'Unexpected quarantined source digest')
        questions={q.get('id'):q for q in session.get('bank',{}).get('questions',[])}
        entries=[dict(r) for r in session['responses']]
        completed={r['relativeFile'] for r in entries};interrupted={r.get('relativeFile') for r in session.get('interruptedRecordings',[])}
        if session.get('activeRecording'):interrupted.add(session['activeRecording'].get('relativeFile'))
        for name in sorted(source.names-completed):
            if Path(name).suffix.lower() in MEDIA_SUFFIXES:
                entries.append({'id':'unreferenced-'+hashlib.sha256(name.encode()).hexdigest()[:16],'relativeFile':name,'role':'interrupted' if name in interrupted else 'unreferenced','questionID':None})
        for response in session['responses']:
            for annotation in response.get('annotations',[]):
                annotations.append({**annotation,'participant_id':audit['participant_id'],'response_id':response.get('id'),'role':response.get('role'),'relative_file':response.get('relativeFile'),'evidence_kind':'participant_retrospective_report'})
        write_jsonl(out/'participant_reports.jsonl.gz',annotations)
        write_json(out/'study_context.json',{'participant_id':audit['participant_id'],'assignment':session.get('assignment'),'bank':session.get('bank'),'annotation_protocol':session.get('annotationProtocolVersion'),'predictor_policy':'Study context and participant reports are reference metadata, never automatic predictors.'})
        for response in entries:
            identifier=str(response.get('id',''));require(re.fullmatch(r'[A-Za-z0-9_-]{1,100}',identifier),'Invalid response identifier')
            if identifier==BAD_ID:continue
            name=response['relativeFile'];require(name in verified,'Unverified proposed subset member')
            if name not in safe_media:
                # The original exporter does not decode unreferenced device
                # tests. Verify only this small previously unprobed member.
                require(response['role'] in {'unreferenced','interrupted'},'Response missing from original audited media')
                with source.media_path(name,out/'.media-cache') as media:
                    require(sha256(media)==verified[name]['sha256'],'Unreferenced media differs from preserved file hash')
                    safe_media[name]=probe_media(media,full_decode=True)
                require(safe_media[name]['status']=='pass','Unreferenced member failed its scoped complete media audit')
            reference={'archive':str(source_path.resolve()),'relative_file':name,'participant_id':audit['participant_id'],'response_id':identifier,'question_id':response.get('questionID'),'role':response.get('role'),'eligible_main_interview':response.get('role')=='interview'}
            question=questions.get(response.get('questionID'),{})
            context={**reference,'prompt':question.get('prompt',''),'follow_up':question.get('followUp'),'annotation_count':len(response.get('annotations',[])),'participant_annotations_are_predictors':False,'participant_reports_sha256':hashlib.sha256(json.dumps(response.get('annotations',[]),sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest(),'assigned_condition':session.get('assignment',{}).get('condition'),'assignment_source':session.get('assignment',{}).get('source')}
            jobs.append({'source_path':str(source_path.resolve()),'output_dir':str(out.resolve()),'destination':str((out/'clips'/identifier).resolve()),'model_dir':str((ROOT/'.local-data/models').resolve()),'name':name,'reference':reference,'response':response,'expected':manifest['files'][name]['sha256'],'context':context,'region':{},'profile':'research','whisper_model':'small.en'})
    require(len(jobs)==14 and len({j['expected'] for j in jobs})==14,'This admission must contain exactly14 distinct safe recordings')
    admission={'status':'fourteen_verified_sources_admitted_one_quarantined','created_utc':datetime.now(timezone.utc).isoformat(),'original_audit_file':str(audit_path),'original_audit_sha256':audit_sha,'original_integrity_pass':False,'frozen_code_fingerprint':EXPECTED_CODE,'workers':3,'safe_sources':[{'response_id':j['reference']['response_id'],'relative_file':j['name'],'sha256':j['expected'],'media_status':safe_media[j['name']]['status']} for j in jobs],'pending_bad_source':{'response_id':BAD_ID,'sha256':BAD_SHA,'reason':'One equal decoded video PTS event; no source timing repair/admission in this controller'},'source_policy':'Per-response verified scoped admission; original failed export audit preserved; original worker contexts and assignment/reference binding unchanged','unreferenced_media_scoped_probes':{name:value for name,value in safe_media.items() if name not in {r['relativeFile'] for r in safe_rows}},'writes_terminal_batch':False}
    write_json(out/'scoped_admission.json',admission)
    results=[];failures=[];pending=[]
    for job in jobs:
        destination=Path(job['destination']);path=destination/'extraction.json'
        if path.is_file():
            receipt=json.loads(path.read_text())
            require(verify_artifacts(destination) and receipt['source']['sha256']==job['expected'] and receipt['code_fingerprint']==EXPECTED_CODE and receipt['export_reference']==job['reference'] and receipt['configuration']['context']==job['context'],'Existing receipt differs; refuse neural rerun or overwrite')
            results.append({'response_id':job['reference']['response_id'],'receipt':str(path.resolve()),'role':job['reference']['role'],'resumed':True,'extractors_completed':receipt['extractors_completed'],'suite_steps_finished':receipt.get('suite_steps_finished'),'window_count':receipt['window_count']})
        else:
            require(not destination.exists() or not any(destination.iterdir()),'Unsealed existing clip output; refusing an automatic rerun')
            pending.append(job)
    def progress(status):
        value={'status':status,'participant_id':audit['participant_id'],'workers':3,'controller_pid':os.getpid(),'clips':results,'failures':failures,'expected_subset_clips':14,'pending_bad_source':admission['pending_bad_source'],'original_audit_sha256':audit_sha,'scoped_admission_file':str(out/'scoped_admission.json')}
        write_json(out/'subset-progress.json',value);write_json(out/'batch.progress.json',value)
        return value
    progress('running_verified_subset')
    pending.sort(key=lambda j:-(j['response'].get('duration') or 0))
    with ProcessPoolExecutor(max_workers=3,mp_context=multiprocessing.get_context('spawn')) as pool:
        futures={pool.submit(_extract_recording,job):job for job in pending}
        for future in as_completed(futures):
            job=futures[future]
            try:results.append(future.result())
            except Exception as exc:failures.append({'response_id':job['reference']['response_id'],'relative_file':job['name'],'error':f'{type(exc).__name__}: {exc}'})
            progress('running_verified_subset')
    require(sha256(audit_path)==audit_sha,'Original failed audit was unexpectedly changed')
    final=progress('verified_subset_finished_pending_one_source' if not failures else 'verified_subset_finished_with_failures')
    write_json(out/'scoped_subset_result.json',final)
    print(json.dumps({'subset_clips':len(results),'failures':failures,'pending_bad_source':BAD_ID,'terminal_batch_written':False}),flush=True)
    return 2 if failures else 0


if __name__=='__main__':sys.exit(main())
