"""DRAFT: update visual-event rules from sealed frozen neural outputs only.

This file lives outside production until the active frozen extraction completes.
No model, media decode or source ZIP read occurs here. Outputs use a new attempt;
the verified parent and its raw artifacts are never edited.
"""
from __future__ import annotations

from datetime import datetime,timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import time

from pilot_features import common
from pilot_features.common import read_jsonl,seal_artifacts,sha256,verify_artifacts,write_json

CURRENT_PACKAGE_DIR=Path(common.__file__).resolve().parent
ALLOWED_CHANGED_MODULES=frozenset({'visual_events.py','runner.py','cli.py','refresh.py'})


def _package_snapshot(directory):
    directory=Path(directory)
    if not directory.is_dir():raise ValueError('Frozen/current package directory is missing')
    paths=sorted(directory.glob('*.py'))
    if not paths:raise ValueError('No Python modules in package snapshot')
    digest=hashlib.sha256();modules={}
    for path in paths:
        if path.is_symlink() or not path.is_file():raise ValueError('Package snapshot modules must be regular files')
        payload=path.read_bytes();digest.update(path.name.encode());digest.update(payload)
        modules[path.name]=hashlib.sha256(payload).hexdigest()
    return {'code_fingerprint':digest.hexdigest(),'module_sha256':modules,'package_directory':str(directory.resolve())}


def _frozen_snapshot(frozen_code):
    if isinstance(frozen_code,dict):
        declaration=dict(frozen_code)
        directory=declaration.get('package_directory',declaration.get('package_dir'))
        if not directory:raise ValueError('Frozen snapshot needs original package bytes, not only declared digests')
        actual=_package_snapshot(directory)
        declared=declaration.get('frozen_code_fingerprint',declaration.get('code_fingerprint'))
        if declared is not None and actual['code_fingerprint']!=declared:raise ValueError('Frozen package fingerprint differs from its declaration')
        if declaration.get('module_sha256') is not None and declaration['module_sha256']!=actual['module_sha256']:
            raise ValueError('Frozen package file hashes differ from declared snapshot')
        return actual
    path=Path(frozen_code)
    if path.is_dir():return _package_snapshot(path)
    declaration=json.loads(path.read_text())
    directory=declaration.get('package_directory',declaration.get('package_dir'))
    if directory and not Path(directory).is_absolute():declaration['package_directory']=str(path.parent/directory)
    return _frozen_snapshot(declaration)


def _remap(value,old,new):
    """Rewrite metadata path prefixes only; never edit JSONL/gzip data bytes."""
    if isinstance(value,str):
        return new+value[len(old):] if value==old or value.startswith(old+os.sep) else value
    if isinstance(value,list):return [_remap(item,old,new) for item in value]
    if isinstance(value,dict):
        output={}
        for key,item in value.items():
            updated=_remap(key,old,new) if isinstance(key,str) else key
            if updated in output:raise ValueError('Metadata path remap would collide with an existing key')
            output[updated]=_remap(item,old,new)
        return output
    return value


def _copy_scope(parent):
    """Prune attempts before walking; reject even unsealed added symlinks."""
    files=[]
    for directory,subdirs,names in os.walk(parent,followlinks=False):
        root=Path(directory)
        allowed=[]
        for name in subdirs:
            path=root/name
            if name=='attempts':continue
            if path.is_symlink():raise ValueError('Symlink under parent copy scope is forbidden')
            allowed.append(name)
        subdirs[:]=allowed
        for name in names:
            path=root/name
            if name=='derived_manifest.json' or (name.startswith('extraction') and name.endswith('.json')):continue
            if path.is_symlink() or not path.is_file():raise ValueError('Symlink/nonregular file under parent copy scope is forbidden')
            files.append(path)
    return sorted(files)


def _protected(relative):
    """Everything except new derivations and path-bearing JSON stays identical."""
    if relative.suffix=='.json':return False
    parts=relative.parts
    if parts and parts[0] in {'visual_events','expanded'}:return False
    if len(parts)>=2 and parts[0]=='all_content' and parts[1]=='visual_events':return False
    return True


def _validate_parent(parent,receipt,frozen):
    if receipt.get('suite_version')!='interview-video-suite-v2' or receipt.get('profile')!='full' or receipt.get('scope')!='full_clip':
        raise ValueError('Refresh requires a complete full-profile/full-clip parent')
    for name in ('extractors_completed','suite_steps_finished','implementation_unchanged_during_run','source_unchanged_during_extraction'):
        if receipt.get(name) is not True:raise ValueError('Parent completion/source/code stability check failed: '+name)
    config=receipt.get('configuration',{})
    if config.get('max_seconds') is not None or config.get('visual_stride',1)!=1 or config.get('asr',True) is not True:
        raise ValueError('Preview/no-ASR parent is not eligible for frozen raw reuse')
    if receipt.get('code_fingerprint')!=frozen['code_fingerprint']:
        raise ValueError('Frozen package code fingerprint does not match parent raw-generation fingerprint')
    digest=receipt.get('source',{}).get('sha256')
    if not isinstance(digest,str) or len(digest)!=64 or any(char not in '0123456789abcdefABCDEF' for char in digest):
        raise ValueError('Parent source SHA-256 is missing or malformed')
    if not verify_artifacts(parent):raise ValueError('Parent derived artifact seal verification failed')
    sealed=json.loads((parent/'derived_manifest.json').read_text())['files']
    def sealed_json(name):
        if name not in sealed:raise ValueError('Required parent metadata is not sealed: '+name)
        return json.loads((parent/name).read_text())
    source_quality=sealed_json('qa/quality_report.json')
    if source_quality.get('source')!=receipt.get('source'):
        raise ValueError('Parent receipt source differs from sealed source binding')
    if (receipt.get('export_reference') is not None or source_quality.get('export_reference') is not None) and source_quality.get('export_reference')!=receipt.get('export_reference'):
        raise ValueError('Parent receipt export reference differs from sealed source binding')
    if 'response_regions.json' in sealed and sealed_json('response_regions.json').get('regions')!=receipt.get('regions'):
        raise ValueError('Parent response regions differ from sealed admission metadata')
    if source_quality.get('automatic_regions',{}).get('regions') is not None and source_quality['automatic_regions']['regions']!=receipt.get('regions'):
        raise ValueError('Parent response regions differ from sealed QA admission metadata')
    statuses=receipt.get('quality',{}).get('component_statuses',{})
    if receipt.get('quality',{}).get('all_requested_engines_executed') is not True or not statuses or any(status not in {'complete','ok'} for status in statuses.values()):
        raise ValueError('Parent required extraction components are not complete')
    native=receipt.get('all_content',{})
    if not native or any(value.get('status') not in {'complete','ok'} for value in native.values()):
        raise ValueError('Parent whole-recording content is incomplete')
    # Runtime artifact pointers must refer to the sealed parent, not arbitrary
    # similarly shaped model outputs elsewhere. Source/model provenance paths
    # are not runtime inputs to this rule-only operation and remain unchanged.
    artifact_keys={'samples_file','tracks_file','windows_file','events_file','csv_file','pitch_file','words_file',
                   'vad_probabilities_file','transcript_segments_file','untimed_words_file','transcript_file','image_file'}
    def check_paths(value):
        if isinstance(value,dict):
            for key,item in value.items():
                if key in artifact_keys and item:
                    path=Path(item)
                    if not path.is_absolute() or parent not in path.resolve().parents or path.resolve().relative_to(parent).as_posix() not in sealed:
                        raise ValueError('Parent runtime artifact is not protected by its own seal: '+str(key))
                check_paths(item)
        elif isinstance(value,list):
            for item in value:check_paths(item)
    check_paths(receipt)
    for component in ('visual','openface','audio','gesture_tracks','ez'):
        if sealed_json(component+'_result.json')!=receipt.get(component):
            raise ValueError('Parent raw component metadata differs from its sealed artifact: '+component)


def refresh_visual(receipt,out_dir,frozen_code):
    """Refresh visual rules only from verified original model outputs.

    ``receipt`` is a parent extraction.json path. ``frozen_code`` is the original
    pilot_features directory or a JSON snapshot pointing to those original bytes.
    ``out_dir`` must not exist; nesting under parent/attempts is supported.
    """
    started=time.monotonic();started_utc=datetime.now(timezone.utc).isoformat()
    parent_path=Path(receipt)
    if parent_path.is_symlink() or not parent_path.is_file():raise ValueError('Expected a regular parent extraction receipt')
    parent_path=parent_path.resolve();parent=parent_path.parent
    parent_receipt=json.loads(parent_path.read_text());parent_receipt_sha=sha256(parent_path)
    frozen=_frozen_snapshot(frozen_code);_validate_parent(parent,parent_receipt,frozen)
    current=_package_snapshot(CURRENT_PACKAGE_DIR)
    frozen_files,current_files=frozen['module_sha256'],current['module_sha256']
    removed=set(frozen_files)-set(current_files)
    changed={name for name in set(frozen_files)|set(current_files) if frozen_files.get(name)!=current_files.get(name)}
    if removed or changed-ALLOWED_CHANGED_MODULES:
        raise ValueError('Forbidden production module change for strict frozen raw reuse: '+', '.join(sorted(removed|(changed-ALLOWED_CHANGED_MODULES))))
    requested=Path(out_dir).absolute()
    if requested.exists() or requested.is_symlink():raise FileExistsError('Refresh output must be a new separate attempt directory')
    # Only the explicitly pruned attempts subtree may contain nested output.
    if parent in requested.parents:
        relative=requested.relative_to(parent)
        if not relative.parts or relative.parts[0]!='attempts':raise ValueError('Nested refresh output must be inside the excluded attempts subtree')
        cursor=parent
        for part in relative.parts:
            cursor=cursor/part
            if cursor.is_symlink():raise ValueError('Refresh output must not traverse a parent symlink')
    out_dir=requested.resolve()
    if out_dir==parent or out_dir in parent.parents:raise ValueError('Refresh output cannot replace the parent or its ancestors')
    files=_copy_scope(parent)  # All validation happens before any output writes.
    protected={path.relative_to(parent).as_posix():sha256(path) for path in files if _protected(path.relative_to(parent))}
    primary_digest=sha256(parent/'windows.jsonl.gz')
    out_dir.mkdir(parents=True)
    old_prefix,new_prefix=str(parent),str(out_dir)
    try:
        for source in files:
            target=out_dir/source.relative_to(parent);target.parent.mkdir(parents=True,exist_ok=True)
            if source.suffix=='.json':write_json(target,_remap(json.loads(source.read_text()),old_prefix,new_prefix))
            else:shutil.copy2(source,target)
        result=_remap(parent_receipt,old_prefix,new_prefix)
        media=json.loads((out_dir/'media.json').read_text());seconds=media.get('container_duration_seconds')
        if not isinstance(seconds,(int,float)) or isinstance(seconds,bool) or not math.isfinite(seconds) or seconds<=0:
            raise ValueError('Verified source duration metadata is unavailable; no media is decoded during refresh')
        regions=result.get('regions',[]);native_regions=[[0.0,float(seconds)]]
        from pilot_features.visual_events import derive_visual
        result['visual_events']=derive_visual(result['visual'],result['openface'],out_dir/'visual_events',regions)
        if result['visual_events'].get('status') not in {'complete','ok'}:raise ValueError('New selected visual-event derivation did not complete')
        if regions==native_regions:
            result['all_content']['visual_events']=result['visual_events']
        else:
            result['all_content']['visual_events']=derive_visual(result['visual'],result['openface'],out_dir/'all_content'/'visual_events',native_regions)
            if result['all_content']['visual_events'].get('status') not in {'complete','ok'}:raise ValueError('New whole-source visual-event derivation did not complete')
        write_json(out_dir/'visual_events_result.json',result['visual_events'])
        write_json(out_dir/'all_content_result.json',result['all_content'])
        reports=result.get('participant_reports',[])
        report_fingerprint=hashlib.sha256(json.dumps(reports,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
        result.setdefault('response_context',{})['participant_reports_sha256']=report_fingerprint
        result.setdefault('configuration',{}).setdefault('context',{})['participant_reports_sha256']=report_fingerprint
        from pilot_features.expanded import assemble
        primary_rows=list(read_jsonl(out_dir/'windows.jsonl.gz'))
        components={'primary':{'status':'complete','windows_file':str(out_dir/'windows.jsonl.gz')},
                    **{name:result[name] for name in ('visual_events','gestures','acoustics','language','ez')},
                    'openface':result['openface_summaries']}
        for name in ('visual_events','gestures','acoustics','language'):
            components[name]={**components[name],'events_file':result['all_content'][name].get('events_file')}
        result['expanded']=assemble(primary_rows,components,out_dir/'expanded',source_id=result['source']['sha256'][:16],
                                    source_sha256=result['source']['sha256'],metadata=result.get('response_context'),selected_regions=regions)
        result['code_fingerprint']=current['code_fingerprint']
        result['raw_generation_code_fingerprint']=frozen['code_fingerprint']
        result['raw_generation_started_utc']=parent_receipt.get('started_utc')
        result['raw_generation_completed_utc']=parent_receipt.get('completed_utc')
        result['raw_generation_elapsed_seconds']=parent_receipt.get('elapsed_seconds')
        result['started_utc']=started_utc
        result['measurement_accuracy_verified']=False
        result['implementation_unchanged_during_run']=True
        result['source_unchanged_during_extraction']=parent_receipt['source_unchanged_during_extraction']
        from pilot_features.quality import quality_report
        result['quality']=quality_report(result,out_dir/'qa')
        if result.get('export_reference'):
            result['quality']['export_reference']=result['export_reference']
            write_json(out_dir/'qa'/'quality_report.json',result['quality'])
        if isinstance(result.get('contact_sheet'),dict):
            result['contact_sheet'].update({'inherited_from_parent':True,'inherited_parent_receipt_sha256':parent_receipt_sha,
                                           'updated_visual_rules_validated':False,
                                           'selection_note':'Copied parent source views; frames were not reselected using refreshed visual-event rules.'})
            write_json(out_dir/'qa'/'contact_sheet.json',result['contact_sheet'])
        from pilot_features.registry import catalog
        inventory=catalog({**components,'visual':result['visual'],'audio':result['audio'],'openface':result['openface'],
                           'admission':result.get('admission',{}),'review':result.get('transcript_review',{}),'quality':result['quality']})
        if result.get('export_reference'):
            for family in inventory.get('families',[]):
                if family.get('component')=='study':family['runtime_status']='complete'
        write_json(out_dir/'expanded'/'catalog.json',inventory)
        changed_raw=[name for name,digest in protected.items() if not (out_dir/name).is_file() or sha256(out_dir/name)!=digest]
        if changed_raw or sha256(out_dir/'windows.jsonl.gz')!=primary_digest:
            raise ValueError('Frozen raw/primary artifact changed during refresh: '+', '.join(changed_raw))
        if sha256(parent_path)!=parent_receipt_sha or not verify_artifacts(parent):raise ValueError('Parent changed during rule refresh')
        after_current=_package_snapshot(CURRENT_PACKAGE_DIR)
        if after_current!=current:raise ValueError('Current production code changed during rule refresh')
        if result['source']['sha256']!=parent_receipt['source']['sha256']:raise ValueError('Source SHA changed during rule refresh')
        result['refresh']={
            'method':'visual-rule-refresh-from-sealed-frozen-raw-v1','parent_receipt':str(parent_path),'parent_receipt_sha256':parent_receipt_sha,
            'parent_source_sha256':parent_receipt['source']['sha256'],'frozen_raw_generation_fingerprint':frozen['code_fingerprint'],
            'current_rule_package_fingerprint':current['code_fingerprint'],'allowed_changed_modules':sorted(ALLOWED_CHANGED_MODULES),
            'changed_modules':sorted(changed),'frozen_module_sha256':frozen_files,'current_module_sha256':current_files,
            'unchanged_module_sha256':{name:digest for name,digest in frozen_files.items() if current_files.get(name)==digest},
            'frozen_package_directory':frozen['package_directory'],'raw_artifacts_copied_bitwise':True,
            'protected_artifact_sha256':protected,'primary_windows_sha256':primary_digest,
            'source_SHA_preserved':True,'parent_unchanged':True,'no_neural_models_rerun':True,'no_media_decode':True,
            'source_stability_scope':'Inherited original extraction source audit plus copied sealed artifact byte validation; no new original-media audit or source decode is performed.',
            'raw_generation':{'started_utc':parent_receipt.get('started_utc'),'completed_utc':parent_receipt.get('completed_utc'),
                              'elapsed_seconds':parent_receipt.get('elapsed_seconds'),'code_fingerprint':frozen['code_fingerprint']},
            'participant_reports_sha256':report_fingerprint,'new_visual_rule_accuracy_verified':False,
            'frozen_files_proof':'Original package fingerprint recomputed from archived file bytes; all module changes outside the explicit rule/orchestration whitelist are rejected.'}
        result['completed_utc']=datetime.now(timezone.utc).isoformat()
        result['elapsed_seconds']=time.monotonic()-started
        result['derived_manifest_file']=str(out_dir/'derived_manifest.json')
        result['suite_steps_finished']=True
        result['all_content_scope']='Whole recording retained; response admission restricts modeling windows only.'
        write_json(out_dir/'refresh_provenance.json',result['refresh'])
        seal_artifacts(out_dir)
        write_json(out_dir/'extraction.json',result)
        if not verify_artifacts(out_dir):raise ValueError('Refreshed derived artifact seal failed verification')
        return result
    except Exception as exc:
        write_json(out_dir/'refresh.failed.json',{'status':'failed','parent_receipt':str(parent_path),'error_type':type(exc).__name__,'error':str(exc)})
        # A failed attempt must never look like a canonical completed receipt.
        if (out_dir/'extraction.json').exists():(out_dir/'extraction.json').unlink()
        raise
