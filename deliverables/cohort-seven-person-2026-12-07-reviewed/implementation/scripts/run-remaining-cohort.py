#!/usr/bin/env python3
"""Queue local research-profile exports behind already running source parents.

The queue performs no independent ZIP/media audit: extract-export owns that work.
Terminal partial batches are preserved, never rerun to make a receipt look clean.
No participant files or caches are deleted by this driver.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


ROOT=Path(__file__).resolve().parents[1]


def utc():return datetime.now(timezone.utc).isoformat()


def save(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    partial=path.with_name(path.name+'.partial')
    partial.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');partial.replace(path)


def load(path):
    try:return json.loads(path.read_text())
    except (OSError,ValueError):return None


def fingerprint(frozen):
    digest=hashlib.sha256()
    paths=sorted((frozen/'pilot_features').glob('*.py'))
    if not paths:raise ValueError('Frozen PYTHONPATH must contain pilot_features Python sources')
    for path in paths:digest.update(path.name.encode());digest.update(path.read_bytes())
    return digest.hexdigest()


def pid_alive(pid):
    if not isinstance(pid,int) or pid<=0:return None
    try:os.kill(pid,0);return True
    except ProcessLookupError:return False
    except PermissionError:return True  # Existing PID is conservatively alive.


def inspect_batch(path):
    batch=load(path)
    if not isinstance(batch,dict) or batch.get('status') not in {'complete','partial','failed'}:return None
    clips=[]
    for clip in batch.get('clips',[]):
        entry={key:clip.get(key) for key in ('response_id','role','receipt','suite_steps_finished','extractors_completed')}
        receipt_path=clip.get('receipt')
        receipt=load(Path(receipt_path)) if receipt_path else None
        if receipt:
            entry.update(profile=receipt.get('profile'),scope=receipt.get('scope'),
                         audio_status=receipt.get('audio',{}).get('status'),asr_status=receipt.get('audio',{}).get('asr_status'),
                         code_fingerprint=receipt.get('code_fingerprint'),
                         source_unchanged=receipt.get('source_unchanged_during_extraction'))
        clips.append(entry)
    return {'status':batch['status'],'source':batch.get('source'),'clips':clips,
            'clip_count':len(clips),'suite_complete_clips':sum(x.get('suite_steps_finished') is True for x in clips),
            'audio_status_counts':{value:sum(x.get('audio_status')==value for x in clips)
                                   for value in sorted({str(x.get('audio_status')) for x in clips})},
            'failures':batch.get('failures',[]),'raw_partial_preserved':batch['status']=='partial'}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--existing',action='append',default=[],metavar='NAME=PID')
    p.add_argument('--queue',nargs='+',required=True,metavar='LOCAL_INPUT_PREFIX',help='Explicit researcher-authorized local export prefixes; no participant registry is bundled')
    p.add_argument('--downloads',type=Path,default=Path.home()/'Downloads')
    p.add_argument('--raw-root',type=Path,default=ROOT/'.local-data/results/new-cohort-2026-12-07')
    p.add_argument('--audit-root',type=Path,default=ROOT/'.local-data/extraction-audit/new-cohort-2026-12-07')
    p.add_argument('--frozen-pythonpath',type=Path,default=ROOT/'.local-data/extraction-audit/new-cohort-2026-12-07/frozen-code')
    p.add_argument('--python',type=Path,default=ROOT/'.local-data/ml-env/bin/python')
    p.add_argument('--models',type=Path,default=ROOT/'.local-data/models')
    p.add_argument('--max-active-sources',type=int,default=4)
    p.add_argument('--workers-per-source',type=int,default=2)
    p.add_argument('--min-free-gib',type=float,default=4.)
    p.add_argument('--poll-seconds',type=float,default=15.)
    args=p.parse_args(argv)
    if not 1<=args.max_active_sources<=4 or args.workers_per_source!=2:raise ValueError('Queue is limited to at most4 source parents, exactly2 workers each')
    if not 1<=args.poll_seconds<=60 or args.min_free_gib<=0:raise ValueError('Invalid bounded polling/disk guard')
    raw=args.raw_root.resolve();audit=args.audit_root.resolve();frozen=args.frozen_pythonpath.resolve()
    raw.mkdir(parents=True,exist_ok=True);audit.mkdir(parents=True,exist_ok=True)
    lock=(audit/'queue.lock').open('a')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise RuntimeError('Another queue driver owns queue.lock; do not launch duplicate extraction parents')
    expected=fingerprint(frozen)
    state_path=audit/'queue-progress.json';old=load(state_path) or {}
    state={'version':'local-extraction-queue-1.0','started_utc':old.get('started_utc',utc()),'updated_utc':utc(),
           'driver_pid':os.getpid(),'status':'running','frozen_pythonpath':str(frozen),'frozen_code_fingerprint':expected,
           'profile':'research','roles':'all','workers_per_source':2,'maximum_active_sources':args.max_active_sources,
           'maximum_extraction_workers':args.max_active_sources*2,'minimum_free_gib_for_new_source':args.min_free_gib,
           'source_audits':'Only extract-export audits each source; no duplicate full audit in queue driver',
           'cache_policy':'Never relaunch terminal complete/partial batches. Existing nonterminal outputs without a known live parent are blocked, avoiding reruns of completed partial-ASR clips.',
           'cache_deletion_policy':'No deletion; transient media caches remain managed by extraction contexts.',
           'sources':[],'events':old.get('events',[])}
    previous={entry['name']:entry for entry in old.get('sources',[])}
    names=set()
    def add(name,source=None,pid=None,existing=False):
        if not name or name in names or any(c not in 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-' for c in name):raise ValueError('Invalid or duplicate source name')
        names.add(name)
        prior=previous.get(name,{})
        state['sources'].append({'name':name,'source':str(source.resolve()) if source else prior.get('source'),
                                 'output':str(raw/name),'log':str(audit/('extract-'+name+'.log')),
                                 'parent_pid':pid or prior.get('parent_pid'),'external_parent':existing or prior.get('external_parent',False),
                                 'status':prior.get('status','active' if existing else 'queued'),
                                 'started_utc':prior.get('started_utc'),'finished_utc':prior.get('finished_utc')})
    for item in args.existing:
        name,pid=item.rsplit('=',1);add(name,pid=int(pid),existing=True)
    for prefix in args.queue:
        matches=[x for x in args.downloads.glob('InterviewPilot-'+prefix+'*.zip') if x.is_file() and not x.is_symlink()]
        if len(matches)!=1:raise ValueError('Expected exactly one completed local ZIP for '+prefix)
        add(prefix,source=matches[0])
    processes={};open_logs={};last_disk_block=False
    terminal={'finished_complete','finished_partial','finished_failed','failed_without_batch','launch_failed'}
    def emit(kind,entry=None,**extra):
        event={'time':utc(),'kind':kind,**({'source':entry['name']} if entry else {}),**extra}
        state['events'].append(event);print(json.dumps(event),flush=True)
    emit('queue_started',sources=[x['name'] for x in state['sources']],frozen_fingerprint=expected)
    try:
        while True:
            # Inspect the terminal file before process state: terminal partial
            # output is information, not a reason to repeat neural extraction.
            for entry in state['sources']:
                output=Path(entry['output']);batch=inspect_batch(output/'batch.json')
                process=processes.get(entry['name'])
                alive=(process.poll() is None) if process else pid_alive(entry.get('parent_pid'))
                if batch:
                    entry['batch']=batch
                    if batch.get('source'):entry['source']=batch['source']
                    if alive:
                        entry['status']='terminal_batch_awaiting_parent_exit'
                    elif entry['status'] not in terminal:
                        entry.update(status='finished_'+batch['status'],finished_utc=utc(),parent_exit_confirmed=alive is False or entry.get('parent_pid') is None)
                        emit('source_finished',entry,batch_status=batch['status'],clips=batch['clip_count'],failures=len(batch['failures']))
                    continue
                if entry['status'] in terminal:continue
                if alive:
                    entry['status']='active';entry.pop('first_seen_dead_at',None)
                    progress=load(output/'batch.progress.json')
                    if isinstance(progress,dict):
                        entry['progress']={k:progress.get(k) for k in ('status','source','clips_finished','expected_clips') if k in progress}
                        entry['progress']['reported_clips']=len(progress.get('clips',[]))
                    continue
                if entry.get('parent_pid'):
                    entry.setdefault('first_seen_dead_at',time.time())
                    if time.time()-entry['first_seen_dead_at']>=max(30.,2*args.poll_seconds):
                        entry.update(status='failed_without_batch',finished_utc=utc(),parent_exit_confirmed=True)
                        emit('source_parent_exited_without_batch',entry,returncode=process.returncode if process else None)
                    else:entry['status']='awaiting_terminal_batch_after_parent_exit'
                elif output.exists() and any(output.iterdir()):
                    entry['status']='blocked_existing_nonterminal_output'
                    if not entry.get('block_reported'):
                        entry['block_reported']=True;emit('blocked_unowned_output',entry,reason='No terminal batch and no known parent; refusing to rerun completed partial clips')
                else:entry['status']='queued'
            active=[e for e in state['sources'] if e['status'] in {'active','terminal_batch_awaiting_parent_exit','awaiting_terminal_batch_after_parent_exit'}]
            free=shutil.disk_usage(raw).free/(1024**3)
            state['free_disk_gib']=free
            queued=[e for e in state['sources'] if e['status']=='queued']
            slots=max(0,args.max_active_sources-len(active))
            if queued and slots and free<args.min_free_gib:
                if not last_disk_block:emit('disk_guard_paused_new_sources',free_gib=free)
                last_disk_block=True
            elif queued and slots:
                if last_disk_block:emit('disk_guard_cleared',free_gib=free)
                last_disk_block=False
                if fingerprint(frozen)!=expected:raise RuntimeError('Frozen extraction package changed; refusing to start another source')
                for entry in queued[:slots]:
                    source=Path(entry['source'])
                    if not source.is_file() or source.is_symlink():raise ValueError('Source ZIP missing/changed into symlink')
                    env=os.environ.copy();env['PYTHONPATH']=str(frozen)
                    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):env.setdefault(key,'1')
                    cmd=[str(args.python),'-m','pilot_features','extract-export',str(source),'--out',entry['output'],
                         '--models',str(args.models),'--profile','research','--roles','all','--workers','2','--resume']
                    log=Path(entry['log']).open('a',buffering=1)
                    try:
                        child=subprocess.Popen(cmd,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                    except OSError as exc:
                        log.close();entry.update(status='launch_failed',finished_utc=utc(),error=str(exc));emit('source_launch_failed',entry,error=str(exc));continue
                    processes[entry['name']]=child;open_logs[entry['name']]=log
                    entry.update(parent_pid=child.pid,status='active',started_utc=utc(),command=cmd,
                                 source_size_bytes=source.stat().st_size,source_mtime_ns=source.stat().st_mtime_ns)
                    emit('source_started',entry,parent_pid=child.pid,free_gib=free)
            state['active_source_count']=sum(e['status'] in {'active','terminal_batch_awaiting_parent_exit','awaiting_terminal_batch_after_parent_exit'} for e in state['sources'])
            state['finished_source_count']=sum(e['status'] in terminal for e in state['sources'])
            state['updated_utc']=utc();save(state_path,state)
            if state['finished_source_count']==len(state['sources']):
                failed=any(e['status'] not in {'finished_complete','finished_partial'} or e.get('batch',{}).get('failures') for e in state['sources'])
                partial=any(e['status']=='finished_partial' for e in state['sources'])
                state.update(status='finished_with_failures' if failed else 'finished_with_partial_raw_statuses' if partial else 'complete',completed_utc=utc())
                save(state_path,state);emit('queue_finished',status=state['status']);save(state_path,state)
                return 2 if failed else 0
            time.sleep(args.poll_seconds)
    finally:
        # Running extractors remain alive if the monitor is interrupted. Never
        # terminate participant processing or erase its artifacts on queue exit.
        for log in open_logs.values():log.close()
        state['updated_utc']=utc();save(state_path,state)
        fcntl.flock(lock,fcntl.LOCK_UN);lock.close()


if __name__=='__main__':sys.exit(main())
