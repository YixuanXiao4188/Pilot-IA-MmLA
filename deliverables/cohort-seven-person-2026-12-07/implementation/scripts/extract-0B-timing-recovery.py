#!/usr/bin/env python3
"""Extract the sole byte-bound timing recovery, then join the verified subset."""
from datetime import datetime,timezone
import fcntl
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
AUDIT=ROOT/'.local-data/extraction-audit/new-cohort-2026-12-07'
OUT=ROOT/'.local-data/results/new-cohort-2026-12-07/P01'
BASE='e3d30015f661b964ddce9265b89343bd35fce130082da52646a6a4873cd6b691'
BAD_ID='B480614D-2852-430A-89F9-89CD0E0B1525'
BAD_SHA='f9de768c55008be3a9c16483044c6e2c62b2b6cc70700a7ab8731ed90c8b2ad2'


def require(condition,message):
    if not condition:raise ValueError(message)


def main():
    from pilot_features.common import code_fingerprint,sha256,write_json,verify_artifacts
    from pilot_features.exports import ExportSource
    from pilot_features.runner import _extract_recording
    from pilot_features.media import _RECOVERY_SHA
    lock=(OUT/'timing-recovery.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    controls=json.loads((AUDIT/'pts-recovery-controls.json').read_text())
    require(controls['status']=='passed' and controls['recovery_code_fingerprint']==code_fingerprint() and _RECOVERY_SHA==BAD_SHA,'Recovery code must match its completed controls')
    snapshot=AUDIT/'frozen-code-pts-recovery/pilot_features';original=AUDIT/'frozen-code/pilot_features'
    changed=[p.name for p in sorted(original.glob('*.py')) if p.read_bytes()!=(snapshot/p.name).read_bytes()]
    require(changed==['media.py','pipeline.py'],'Only the exact source timing/pipeline admission patch is allowed')
    admission=json.loads((OUT/'scoped_admission.json').read_text());original_audit=json.loads((OUT/'audit.json').read_text())
    require(sha256(OUT/'audit.json')==admission['original_audit_sha256'] and original_audit['integrity_pass'] is False,'Preserved original failed audit changed')
    source_path=Path(original_audit['source']);destination=OUT/'clips'/BAD_ID
    require(not (OUT/'batch.json').exists(),'Terminal batch exists; never duplicate extraction')
    require(not destination.exists() or not any(destination.iterdir()),'Recovery output already exists; preserve it rather than rerun')
    with ExportSource(source_path) as source:
        session=source.json('session.json');manifest=source.json('manifest.json')
        response=next(r for r in session['responses'] if r['id']==BAD_ID);name=response['relativeFile']
        require(manifest['files'][name]['sha256']==BAD_SHA,'Wrong recovery source bytes')
        questions={q.get('id'):q for q in session.get('bank',{}).get('questions',[])};question=questions.get(response.get('questionID'),{})
        reference={'archive':str(source_path.resolve()),'relative_file':name,'participant_id':original_audit['participant_id'],'response_id':BAD_ID,'question_id':response.get('questionID'),'role':response.get('role'),'eligible_main_interview':response.get('role')=='interview'}
        context={**reference,'prompt':question.get('prompt',''),'follow_up':question.get('followUp'),'annotation_count':len(response.get('annotations',[])),'participant_annotations_are_predictors':False,'participant_reports_sha256':hashlib.sha256(json.dumps(response.get('annotations',[]),sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest(),'assigned_condition':session.get('assignment',{}).get('condition'),'assignment_source':session.get('assignment',{}).get('source')}
        job={'source_path':str(source_path.resolve()),'output_dir':str(OUT.resolve()),'destination':str(destination.resolve()),'model_dir':str((ROOT/'.local-data/models').resolve()),'name':name,'reference':reference,'response':response,'expected':BAD_SHA,'context':context,'region':{},'profile':'research','whisper_model':'small.en'}
    freeze={'status':'frozen_for_one_source','created_utc':datetime.now(timezone.utc).isoformat(),'base_fingerprint':BASE,'recovery_code_fingerprint':code_fingerprint(),'frozen_package_path':str(snapshot.parent),'changed_modules':changed,'files':[{'path':p.name,'sha256':sha256(p)} for p in sorted(snapshot.glob('*.py'))],'wrapper_path':str(Path(__file__).resolve()),'wrapper_sha256':sha256(__file__),'controls_file':str(AUDIT/'pts-recovery-controls.json'),'controls_sha256':sha256(AUDIT/'pts-recovery-controls.json'),'original_source_sha256':BAD_SHA,'original_audit_sha256':admission['original_audit_sha256'],'policy':'Keep original bytes/PTS; discard zero-duration duplicate frame31, present last duplicate frame32; downstream visual first5s quarantine.'}
    write_json(AUDIT/'pts-recovery-code-freeze.json',freeze)
    write_json(OUT/'bad-recovery-progress.json',{'status':'extracting_one_recovery_source','response_id':BAD_ID,'code_fingerprint':code_fingerprint(),'wrapper_sha256':freeze['wrapper_sha256']})
    completed=_extract_recording(job)
    receipt=json.loads((destination/'extraction.json').read_text());block=receipt.get('source_timing_recovery')
    require(receipt['source']['sha256']==BAD_SHA and receipt['code_fingerprint']==freeze['recovery_code_fingerprint'],'Recovered source/fingerprint differs')
    require(block==json.loads((destination/'source_timing_recovery.json').read_text())==json.loads((destination/'qa/quality_report.json').read_text())['source_timing_recovery'],'Recovery proof copies differ')
    media=json.loads((destination/'media.json').read_text())
    require(media['status']=='fail' and media['issues']==['Nonmonotonic video PTS'] and media['processing_admissible'] is True and media['source_timing_recovery']==block,'Original media failure must remain visible')
    require(verify_artifacts(destination),'Recovery artifacts are not sealed')
    require(receipt['visual']['status']=='complete' and receipt['openface']['status'] in {'ok','complete'} and receipt['audio']['status'] in {'complete','partial'},'A raw recovery engine genuinely failed')
    write_json(OUT/'bad-recovery-result.json',{'status':'source_extraction_finished','clip':completed,'source_timing_recovery':block,'code_freeze_file':str(AUDIT/'pts-recovery-code-freeze.json')})
    write_json(OUT/'bad-recovery-progress.json',{'status':'waiting_for_verified_subset_to_finish','clip':completed})
    subset_path=OUT/'scoped_subset_result.json'
    while not subset_path.is_file():time.sleep(10)
    subset=json.loads(subset_path.read_text())
    require(not subset['failures'] and len(subset['clips'])==14,'Verified subset did not finish all14 sources without actual failures')
    clips=subset['clips']+[completed]
    require(len({r['response_id'] for r in clips})==15,'Final joined batch is not exactly15 distinct clips')
    require(sha256(OUT/'audit.json')==admission['original_audit_sha256'],'Original failed audit was altered')
    for item in clips:
        path=Path(item['receipt']);saved=json.loads(path.read_text())
        require(verify_artifacts(path.parent),'A joined source seal changed')
        expected=freeze['recovery_code_fingerprint'] if item['response_id']==BAD_ID else BASE
        require(saved['code_fingerprint']==expected and saved['source']['sha256'] in {row['sha256'] for row in admission['safe_sources']}|{BAD_SHA},'Joined source fingerprint/SHA is not admitted')
    batch={'status':'partial','participant_id':original_audit['participant_id'],'source':str(source_path.resolve()),'profile':'research','roles':'all','workers':{'verified_subset':3,'exact_timing_recovery':1},'clips':sorted(clips,key=lambda r:r['response_id']),'failures':[],'measurement_accuracy_verified':False,'original_export_integrity_pass':False,'original_audit_sha256':admission['original_audit_sha256'],'scoped_admission_file':str(OUT/'scoped_admission.json'),'source_timing_recovery':block,'timing_recovery_code_freeze_file':str(AUDIT/'pts-recovery-code-freeze.json'),'status_reason':'Original export audit remains failed;14 verified sources plus one source-specific duplicate-PTS recovery are preserved, with downstream first5s visual quarantine.'}
    write_json(OUT/'batch.json',batch);write_json(OUT/'bad-recovery-progress.json',{'status':'joined_terminal_partial_batch','clips':15,'batch_file':str(OUT/'batch.json')})
    print(json.dumps({'status':'partial','joined_clips':15,'batch':str(OUT/'batch.json'),'original_audit_preserved_failed':True}),flush=True)
    return 0


if __name__=='__main__':sys.exit(main())
