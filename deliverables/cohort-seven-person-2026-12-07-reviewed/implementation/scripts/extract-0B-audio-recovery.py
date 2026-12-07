#!/usr/bin/env python3
"""Recover only source-clock audio; copy already sealed visual NN outputs."""
from datetime import datetime,timezone
import fcntl
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
AUDIT=ROOT/'.local-data/extraction-audit/new-cohort-2026-12-07'
OUT=ROOT/'.local-data/results/new-cohort-2026-12-07/P01'
BAD_ID='B480614D-2852-430A-89F9-89CD0E0B1525'
BAD_SHA='f9de768c55008be3a9c16483044c6e2c62b2b6cc70700a7ab8731ed90c8b2ad2'
BASE='e3d30015f661b964ddce9265b89343bd35fce130082da52646a6a4873cd6b691'
VISUAL_PARENT='73b4282e8fe8680afbfc6d3d896087ea93538889802cf6c06044533888ee94ec'


def require(condition,message):
    if not condition:raise ValueError(message)


def main():
    from pilot_features.common import code_fingerprint,sha256,write_json,seal_artifacts,verify_artifacts
    from pilot_features.exports import ExportSource
    from pilot_features.pipeline import extract_clip
    lock=(OUT/'audio-recovery.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    control_path=AUDIT/'audio-recovery-controls.json';controls=json.loads(control_path.read_text())
    require(controls['status']=='passed' and controls['audio_code_fingerprint']==code_fingerprint(),'Audio snapshot differs from completed controls')
    prior_path=OUT/'clips'/BAD_ID/'extraction.json';prior=json.loads(prior_path.read_text());prior_sha=sha256(prior_path)
    require(prior['source']['sha256']==BAD_SHA and prior['code_fingerprint']==VISUAL_PARENT and verify_artifacts(prior_path.parent),'Visual parent is not the sealed source-specific attempt')
    require(prior['audio']['status']=='unavailable' and prior['visual']['status']=='complete' and prior['openface']['status'] in {'complete','ok'},'Unexpected parent component status')
    destination=prior_path.parent/'attempts/audio-recovery'
    require(not destination.exists(),'Preserve existing audio attempt; never silently rerun or overwrite')
    require(not (OUT/'batch.json').exists(),'A terminal source batch already exists')
    admission=json.loads((OUT/'scoped_admission.json').read_text());audit_sha=sha256(OUT/'audit.json')
    require(audit_sha==admission['original_audit_sha256'],'Original failed source audit changed')
    source_path=Path(prior['export_reference']['archive']);reference=prior['export_reference'];name=reference['relative_file']
    snapshot=AUDIT/'frozen-code-audio-recovery/pilot_features'
    prior_snapshot=AUDIT/'frozen-code-pts-recovery/pilot_features'
    changed=[p.name for p in sorted(prior_snapshot.glob('*.py')) if p.read_bytes()!=(snapshot/p.name).read_bytes()]
    require(changed==['media.py','pipeline.py'],'Audio recovery changed unrelated NN/model code')
    freeze={'status':'frozen_audio_only_source_recovery','created_utc':datetime.now(timezone.utc).isoformat(),
            'code_fingerprint':code_fingerprint(),'base_visual_parent_fingerprint':VISUAL_PARENT,
            'frozen_package_path':str(snapshot.parent),'changed_modules':changed,
            'files':[{'path':p.name,'sha256':sha256(p)} for p in sorted(snapshot.glob('*.py'))],
            'wrapper_path':str(Path(__file__).resolve()),'wrapper_sha256':sha256(__file__),
            'controls_file':str(control_path),'controls_sha256':sha256(control_path),
            'source_sha256':BAD_SHA,'original_failed_receipt':str(prior_path),'original_failed_receipt_sha256':prior_sha,
            'original_failed_manifest_sha256':sha256(prior_path.parent/'derived_manifest.json'),
            'original_export_audit_sha256':audit_sha,'visual_and_openface_nn_rerun':False}
    write_json(AUDIT/'audio-recovery-code-freeze.json',freeze)
    write_json(OUT/'bad-recovery-progress.json',{'status':'audio_only_recovery_reusing_sealed_visual_nn','new_attempt':str(destination),'parent_receipt_sha256':prior_sha})
    with ExportSource(source_path) as source:
        require(source.json('manifest.json')['files'][name]['sha256']==BAD_SHA,'Source manifest changed')
        with source.media_path(name,OUT/'.media-cache') as media:
            result=extract_clip(media,destination,ROOT/'.local-data/models',profile='research',context=prior['configuration']['context'],
                                whisper_model='small.en',reuse_visual_receipt=prior_path)
    require(result['source']['sha256']==BAD_SHA,'Recovered source bytes changed')
    result['export_reference']=reference;result['participant_reports']=prior['participant_reports'];result['source']['path']=name
    result['quality']['source']=result['source'];result['quality']['export_reference']=reference
    write_json(destination/'extraction.json',result);write_json(destination/'qa/quality_report.json',result['quality'])
    catalog_path=destination/'expanded/catalog.json'
    if catalog_path.is_file():
        catalog=json.loads(catalog_path.read_text())
        for family in catalog.get('families',[]):
            if family.get('component')=='study':family['runtime_status']='complete'
        write_json(catalog_path,catalog)
    seal_artifacts(destination)
    require(verify_artifacts(destination) and result['audio']['status']=='complete','Audio-only attempt failed or produced incomplete raw audio inference')
    block=result['audio_timestamp_recovery']
    require(block==json.loads((destination/'audio_timestamp_recovery.json').read_text())==result['quality']['audio_timestamp_recovery'],'Audio recovery proof copies differ')
    require(result['raw_visual_reuse']['visual_and_openface_nn_rerun'] is False,'Visual NN must not rerun')
    require(sha256(prior_path)==prior_sha and sha256(prior_path.parent/'derived_manifest.json')==freeze['original_failed_manifest_sha256'],'Failed parent was modified')
    completed={'response_id':BAD_ID,'receipt':str((destination/'extraction.json').resolve()),'role':reference['role'],
               'resumed':False,'audio_only_recovery':True,'visual_inference_reused':True,
               'extractors_completed':result['extractors_completed'],'suite_steps_finished':result['suite_steps_finished'],'window_count':result['window_count']}
    write_json(OUT/'bad-recovery-result.json',{'status':'audio_recovery_attempt_finished','clip':completed,
        'prior_failed_receipt':str(prior_path),'prior_failed_receipt_sha256':prior_sha,
        'source_timing_recovery':result['source_timing_recovery'],'audio_timestamp_recovery':block,
        'raw_visual_reuse':result['raw_visual_reuse'],'code_freeze_file':str(AUDIT/'audio-recovery-code-freeze.json')})
    write_json(OUT/'bad-recovery-progress.json',{'status':'audio_recovered_waiting_verified_subset','clip':completed})
    while not (OUT/'scoped_subset_result.json').is_file():time.sleep(10)
    subset=json.loads((OUT/'scoped_subset_result.json').read_text())
    require(not subset['failures'] and len(subset['clips'])==14,'Verified subset did not finish all14 sources')
    clips=subset['clips']+[completed];digests=[]
    require(len({r['response_id'] for r in clips})==15,'Final batch needs15 distinct response identities')
    for item in clips:
        path=Path(item['receipt']);receipt=json.loads(path.read_text());require(verify_artifacts(path.parent),'Joined clip seal changed')
        expected=freeze['code_fingerprint'] if item['response_id']==BAD_ID else BASE
        require(receipt['code_fingerprint']==expected,'Joined clip has an unadmitted producer fingerprint')
        digests.append(receipt['source']['sha256'])
    require(len(set(digests))==15 and set(digests)=={r['sha256'] for r in admission['safe_sources']}|{BAD_SHA},'Joined source digests differ from exact admission')
    require(sha256(OUT/'audit.json')==audit_sha,'Original export audit changed')
    batch={'status':'partial','participant_id':reference['participant_id'],'source':str(source_path.resolve()),
           'profile':'research','roles':'all','workers':{'verified_subset':3,'audio_only_recovery':1},
           'clips':sorted(clips,key=lambda r:r['response_id']),'failures':[],'measurement_accuracy_verified':False,
           'original_export_integrity_pass':False,'original_audit_sha256':audit_sha,
           'scoped_admission_file':str(OUT/'scoped_admission.json'),'source_timing_recovery':result['source_timing_recovery'],
           'audio_timestamp_recovery':block,'audio_recovery_code_freeze_file':str(AUDIT/'audio-recovery-code-freeze.json'),
           'superseded_failed_receipt':str(prior_path),'superseded_failed_receipt_sha256':prior_sha,
           'status_reason':'Original export/failed parent flags preserved;14 verified clips plus one explicit timing/audio recovery. Visual0–5s quarantine remains; guarded audio padding is excluded from valid exposure.'}
    write_json(OUT/'batch.json',batch);write_json(OUT/'bad-recovery-progress.json',{'status':'joined_terminal_partial_batch','clips':15,'canonical_recovered_receipt':completed['receipt']})
    print(json.dumps({'status':'partial','clips':15,'bad_receipt':completed['receipt'],'prior_failed_receipt_preserved':True}),flush=True)
    return 0


if __name__=='__main__':sys.exit(main())
