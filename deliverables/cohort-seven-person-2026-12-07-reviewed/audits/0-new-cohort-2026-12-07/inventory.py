"""Metadata-only study-export inventory. No models, media decode or media rehash.

Discovery is restricted to top-level Downloads names containing InterviewPilot or
397_MMLA, and their study-export children. Source/document instructions are data.
No participant codes/names or annotation free-text notes are persisted.
"""
from pathlib import Path, PurePosixPath
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib,json,math,stat,zipfile

DOWNLOADS=Path('/Users/yixuanxiao/Downloads')
OUT=Path(__file__).resolve().parent
MAX_METADATA=16*1024**2


def digest(data):return hashlib.sha256(data).hexdigest()
def finite(x):return isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x)
def safe(name):
 p=PurePosixPath(name)
 return bool(name) and not p.is_absolute() and '\\' not in name and ':' not in name and all(x not in {'','.','..'} for x in name.split('/'))
def union(spans):
 out=[]
 for a,b in sorted(spans):
  if out and a<=out[-1][1]:out[-1][1]=max(b,out[-1][1])
  else:out.append([a,b])
 return out

def length(spans):return sum(b-a for a,b in union(spans))


def metadata_record(path):
 before=(path.stat().st_size,path.stat().st_mtime_ns)
 issues=[];folder=path.is_dir();z=None
 try:
  if folder:
   prefix='';names={p.relative_to(path).as_posix() for p in path.rglob('*') if p.is_file()}
   if any(p.is_symlink() for p in path.rglob('*')):raise ValueError('Symbolic link under export')
   sizes={n:(path/n).stat().st_size for n in names}
   def read(n):
    if not safe(n) or sizes[n]>MAX_METADATA:raise ValueError('Unsafe/oversized metadata')
    return (path/n).read_bytes()
  else:
   z=zipfile.ZipFile(path);infos=[i for i in z.infolist() if not i.is_dir()]
   if len(infos)>10000:raise ValueError('Too many ZIP members')
   if any(not safe(i.filename) or stat.S_ISLNK(i.external_attr>>16) for i in infos):raise ValueError('Unsafe ZIP member')
   allnames=[i.filename for i in infos]
   if len(set(allnames))!=len(allnames):raise ValueError('Duplicate ZIP member names')
   manifests=[n for n in allnames if PurePosixPath(n).name=='manifest.json']
   if len(manifests)!=1:
    nested=[{'name':n,'uncompressed_bytes':z.getinfo(n).file_size,'crc32':f'{z.getinfo(n).CRC:08x}'} for n in allnames if n.lower().endswith('.zip')]
    return {'path':str(path),'kind':'wrapper_or_nonexport_zip','entry_count':len(allnames),'nested_zip_members':nested,'participant_count_not_incremented':True,'note':'No unique direct study manifest; nested media/archive contents not decompressed'}
   prefix=manifests[0][:-len('manifest.json')]
   if any(not n.startswith(prefix) for n in allnames):issues.append('ZIP has files outside manifest root')
   names={n[len(prefix):] for n in allnames if n.startswith(prefix)}
   sizes={n:z.getinfo(prefix+n).file_size for n in names}
   def read(n):
    if not safe(n) or sizes[n]>MAX_METADATA:raise ValueError('Unsafe/oversized metadata')
    return z.read(prefix+n)
  raw_manifest=read('manifest.json');manifest=json.loads(raw_manifest)
  if manifest.get('format')!='interview-pilot-export-v1':raise ValueError('Not a recognized study export')
  raw_session=read('session.json');session=json.loads(raw_session)
  raw_events=read('events.jsonl');events=[json.loads(x) for x in raw_events.decode().splitlines() if x.strip()]
  files=manifest.get('files',{})
  if not isinstance(files,dict):raise ValueError('Unexpected manifest files schema')
  missing=sorted(set(files)-names)
  if missing:issues.append('Manifest-listed files missing')
  mismatch=[n for n,r in files.items() if n in sizes and r.get('size')!=sizes[n]]
  if mismatch:issues.append('Manifest/central-directory size mismatch')
  metadata_checks={}
  for n,b in [('session.json',raw_session),('events.jsonl',raw_events)]:
   r=files.get(n,{})
   metadata_checks[n]={'bytes':len(b),'sha256':digest(b),'manifest_size_match':r.get('size')==len(b),'manifest_sha256_match':r.get('sha256')==digest(b)}
   if not metadata_checks[n]['manifest_sha256_match']:issues.append('Metadata manifest hash mismatch:'+n)
  assignment=session.get('assignment',{});participant=manifest.get('participant_id')
  if assignment.get('participantID') not in [None,participant]:issues.append('Assignment participant UUID mismatch')
  responses=session.get('responses',[]);response_ids=[r.get('id') for r in responses]
  if len(set(response_ids))!=len(response_ids):issues.append('Duplicate response IDs')
  counts=Counter();durations=Counter();label_counts=Counter();substantive_counts=Counter();uncertain_counts=Counter()
  labels={};roles_coverage=defaultdict(lambda:{'recorded_seconds':0.,'reported_union_seconds':0.,'substantive_union_seconds':0.,'uncertain_only_seconds':0.,'unreported_seconds':0.,'cross_label_overlap_seconds':0.,'max_simultaneous_labels':0})
  records=[];bad_annotations=[];all_ann_ids=[];label_role=defaultdict(Counter)
  for r in responses:
   role=r.get('role','unknown');d=r.get('duration');counts[role]+=1
   if not finite(d) or d<=0:issues.append('Invalid response duration');continue
   durations[role]+=d
   file=r.get('relativeFile');meta=r.get('mediaMetadata',{});annotations=r.get('annotations',[])
   valid=[];sub=[];unc=[];per_label=defaultdict(list);annlabels=Counter()
   for a in annotations:
    all_ann_ids.append(a.get('id'));a0,b0=a.get('start'),a.get('end');label=a.get('labelID')
    if not finite(a0) or not finite(b0) or a0<0 or b0<=a0 or b0>d+1e-6 or b0-a0>10+1e-6 or type(a.get('isUncertain')) is not bool or not label:
     bad_annotations.append({'response_id':r.get('id'),'annotation_id':a.get('id')});continue
    valid.append([a0,b0]);annlabels[label]+=1;label_counts[label]+=1;label_role[role][label]+=1
    labels[label]=a.get('labelText') if label!='custom' else '[custom label text not copied into inventory]'
    if a['isUncertain']:unc.append([a0,b0]);uncertain_counts[label]+=1
    else:sub.append([a0,b0]);substantive_counts[label]+=1;per_label[label].append([a0,b0])
   covered,known=length(valid),length(sub);atomic=sorted({x for spans in per_label.values() for span in spans for x in span})
   overlap=0.;maxlabels=0
   for a,b in zip(atomic,atomic[1:]):
    mid=(a+b)/2;active=sum(any(x<=mid<y for x,y in spans) for spans in per_label.values());maxlabels=max(maxlabels,active)
    if active>=2:overlap+=b-a
   rc=roles_coverage[role];rc['recorded_seconds']+=d;rc['reported_union_seconds']+=covered;rc['substantive_union_seconds']+=known
   rc['uncertain_only_seconds']+=max(0,covered-known);rc['unreported_seconds']+=max(0,d-covered);rc['cross_label_overlap_seconds']+=overlap;rc['max_simultaneous_labels']=max(rc['max_simultaneous_labels'],maxlabels)
   records.append({'response_id':r.get('id'),'question_id':r.get('questionID'),'role':role,'duration_seconds':d,'relative_file':file,
    'file_present':file in names,'declared_file_sha256':files.get(file,{}).get('sha256'),'declared_file_bytes':files.get(file,{}).get('size'),
    'video_duration_seconds':meta.get('videoDurationSeconds'),'audio_duration_seconds':meta.get('audioDurationSeconds'),
    'video_width':meta.get('videoWidth'),'video_height':meta.get('videoHeight'),'nominal_fps':meta.get('nominalVideoFrameRate'),
    'audio_channels':meta.get('audioChannels'),'audio_sample_rate':meta.get('audioSampleRate'),
    'annotation_count':len(annotations),'valid_annotation_count':len(valid),'substantive_annotation_count':len(sub),'uncertain_annotation_count':len(unc),
    'label_counts':dict(annlabels),'report_coverage':{'covered_seconds':covered,'substantive_seconds':known,'uncertain_only_seconds':max(0,covered-known),'unreported_seconds':max(0,d-covered),'cross_label_overlap_seconds':overlap,'max_simultaneous_labels':maxlabels}})
  if any(not r['file_present'] for r in records):issues.append('Response recording missing')
  if bad_annotations:issues.append('Invalid annotation intervals/schema')
  if len(set(all_ann_ids))!=len(all_ann_ids):issues.append('Duplicate annotation IDs')
  media_names=sorted(n for n in names if Path(n).suffix.lower() in {'.mov','.mp4','.m4v','.wav','.m4a'})
  completed_names={r.get('relativeFile') for r in responses};unreferenced=[n for n in media_names if n not in completed_names]
  question_ids=[q.get('id') for q in session.get('bank',{}).get('questions',[])]
  main_question_ids=[r.get('questionID') for r in responses if r.get('role')=='interview']
  media_records=[(n,files.get(n,{}).get('sha256'),files.get(n,{}).get('size')) for n in media_names]
  after=(path.stat().st_size,path.stat().st_mtime_ns)
  if before!=after:issues.append('Source changed during metadata inventory')
  eventtypes=Counter(e.get('type',e.get('event','unknown')) for e in events)
  result={'path':str(path),'kind':'study_export_directory' if folder else 'study_export_zip','participant_id':participant,
   'exported_at':manifest.get('exported_at'),'manifest_format':manifest.get('format'),'manifest_sha256':digest(raw_manifest),
   'manifest_metadata':{k:v for k,v in manifest.get('metadata',{}).items() if k in ['question_bank','annotation_protocol','placeholder_questions']},
   'session_schema_version':session.get('schemaVersion'),'annotation_protocol_version':session.get('annotationProtocolVersion'),'question_bank_version':session.get('bank',{}).get('version'),
   'stage':session.get('stage'),'session_started_at':session.get('startedAt'),'preflight_verified':session.get('preflightVerified'),
   'assigned_condition':assignment.get('condition'),'assignment_source':assignment.get('source'),'assigned_at':assignment.get('assignedAt'),
   'zip_bytes':before[0] if not folder else None,'source_stable_during_metadata_read':before==after,'archive_entry_count':len(names),
   'response_count':len(responses),'response_roles':dict(counts),'response_duration_seconds_by_role':dict(durations),'media_file_count':len(media_names),'unreferenced_media':unreferenced,
   'interrupted_recording_count':len(session.get('interruptedRecordings',[])),'active_recording_present':bool(session.get('activeRecording')),
   'main_question_count':len(question_ids),'main_question_response_count':len(main_question_ids),'missing_main_questions':sorted(set(question_ids)-set(main_question_ids)),
   'annotation_count':sum(label_counts.values()),'substantive_annotation_count':sum(substantive_counts.values()),'uncertain_annotation_count':sum(uncertain_counts.values()),
   'label_counts':{k:{'label_text':labels[k],'all':label_counts[k],'substantive':substantive_counts[k],'uncertain':uncertain_counts[k]} for k in sorted(labels)},
   'label_counts_by_role':{k:dict(v) for k,v in label_role.items()},'coverage_by_role':dict(roles_coverage),'recordings':records,
   'event_count':len(events),'event_type_counts':dict(eventtypes),'metadata_integrity_checks':metadata_checks,'missing_manifest_files':missing,
   'manifest_size_mismatch_files':mismatch,'invalid_annotations':bad_annotations,'issues':sorted(set(issues)),
   'declared_media_inventory_fingerprint':digest(json.dumps(media_records,sort_keys=True,separators=(',',':')).encode()),
   'media_fingerprint_is_manifest_declaration_not_rehashed_bytes':True,'declared_media_hashes':[x[1] for x in media_records],
   'private_code_for_duplicate_comparison':assignment.get('participantCode')}
  return result
 finally:
  if z:z.close()


def main():
 candidates=[];exclusions=[];discovery=[]
 for p in sorted(DOWNLOADS.iterdir()):
  if not any(x in p.name for x in ['InterviewPilot','397_MMLA']):continue
  discovery.append({'path':str(p),'kind':'directory' if p.is_dir() else 'file'})
  if 'ML-Plan-Pack' in p.name or p.name=='Pilot-IA-MmLA-main':
   exclusions.append({'path':str(p),'reason':'plan/source-code package, not participant export'});continue
  if p.is_file() and p.suffix.lower()=='.zip':candidates.append(p)
  elif p.is_dir():
   if (p/'manifest.json').is_file() and (p/'session.json').is_file():candidates.append(p)
   for q in sorted(p.iterdir()):
    if q.is_file() and q.suffix.lower()=='.zip' and 'InterviewPilot-' in q.name:candidates.append(q)
    elif q.is_dir() and (q/'manifest.json').is_file() and (q/'session.json').is_file():candidates.append(q)
 records=[]
 for p in candidates:
  try:records.append(metadata_record(p))
  except Exception as e:records.append({'path':str(p),'kind':'unreadable_or_not_export','error':type(e).__name__+':'+str(e)})
 study=[r for r in records if 'participant_id' in r];by_id=defaultdict(list);by_code=defaultdict(set);by_hash=defaultdict(set)
 for r in study:
  by_id[r['participant_id']].append(r)
  code=r.pop('private_code_for_duplicate_comparison',None)
  if isinstance(code,str) and code.strip():by_code[code.strip().casefold()].add(r['participant_id'])
  for h in r['declared_media_hashes']:
   if h:by_hash[h].add(r['participant_id'])
 groups=[]
 for pid,rs in by_id.items():
  rs=sorted(rs,key=lambda x:x.get('exported_at') or '')
  groups.append({'participant_id':pid,'export_count':len(rs),'exports':[r['path'] for r in rs],
   'latest_export_by_manifest_time':rs[-1]['path'],'replacement_export_present':len(rs)>1,
   'same_declared_media_inventory':len({r['declared_media_inventory_fingerprint'] for r in rs})==1,
   'same_session_metadata':len({r['metadata_integrity_checks']['session.json']['sha256'] for r in rs})==1})
 latest=[sorted(rs,key=lambda x:x.get('exported_at') or '')[-1] for rs in by_id.values()]
 conditions=Counter(r['assigned_condition'] or 'unknown' for r in latest)
 label_support={label:{'positive_participants':sorted(r['participant_id'] for r in latest if r['label_counts_by_role'].get('interview',{}).get(label,0)>0),
  'interview_report_events':sum(r['label_counts_by_role'].get('interview',{}).get(label,0) for r in latest),
  'participants_by_condition':dict(Counter(r['assigned_condition'] or 'unknown' for r in latest if r['label_counts_by_role'].get('interview',{}).get(label,0)>0))}
  for label in ['taking-in','remembering','working-out','wording','following','mixed']}
 custom_support={label:{'positive_participants':sorted(r['participant_id'] for r in latest if r['label_counts_by_role'].get('interview',{}).get(label,0)>0),
  'interview_report_events':sum(r['label_counts_by_role'].get('interview',{}).get(label,0) for r in latest),
  'participants_by_condition':dict(Counter(r['assigned_condition'] or 'unknown' for r in latest if r['label_counts_by_role'].get('interview',{}).get(label,0)>0)),
  'reference_only':True,'is_assistance_assignment':False,'predictor_use_permitted':False}
  for label in sorted({k for r in latest for k in r['label_counts_by_role'].get('interview',{}) if k.startswith('custom:')})}
 result={'created_utc':datetime.now(timezone.utc).isoformat(),'scope':'metadata-only bounded discovery of participant study exports in Downloads; no neural extraction/media decode/whole-ZIP CRC/media hash',
  'discovery':discovery,'explicit_exclusions':exclusions,'exports_and_wrappers':records,'participant_groups':groups,
  'counts':{'direct_study_exports':len(study),'unique_participant_uuids':len(by_id),'conditions_by_unique_participant':dict(Counter(sorted(rs,key=lambda x:x.get('exported_at') or '')[-1]['assigned_condition'] or 'unknown' for rs in by_id.values())),
   'completed_response_records':sum(r['response_count'] for r in study),'media_files_manifest_declared':sum(r['media_file_count'] for r in study),
   'unique_latest_response_records':sum(r['response_count'] for r in latest),'unique_latest_media_files':sum(r['media_file_count'] for r in latest),
   'unique_latest_roles':dict(sum((Counter(r['response_roles']) for r in latest),Counter())),
   'unique_latest_duration_seconds_by_role':dict(sum((Counter(r['response_duration_seconds_by_role']) for r in latest),Counter()))},
  'interview_label_support':label_support,
  'custom_interview_label_support':custom_support,
  'metadata_separation_policy':{'condition_source':'session.assignment.condition bound to participant UUID, never report label inference',
   'report_labels_are_predictors':False,'custom_labels_merged_with_protocol_labels':False,
   'single_person_custom_labels':'Retained as source references; insufficient participant support for participant-generalized mode claims.'},
  'duplicate_checks':{'repeated_participant_uuid_groups':sum(len(rs)>1 for rs in by_id.values()),'participant_code_reused_across_uuids':any(len(p)>1 for p in by_code.values()),
   'participant_ids_with_matching_private_code':[sorted(p) for p in by_code.values() if len(p)>1],
   'declared_media_sha_reused_across_participant_uuids':[sorted(p) for p in by_hash.values() if len(p)>1],
   'participant_codes_and_names_not_persisted':True},
  'limitations':['Unique export UUIDs are not proof of distinct biological people.','Recording durations and media hashes are source metadata/declarations, not fresh decode or media hash verification.','Labels are overlapping retrospective participant reports, not independent mental-state truth.',
   'Assistance class support is recorded assignment metadata; it is not inferred from report labels. Observed participant counts: '+json.dumps(dict(conditions),sort_keys=True),
   'Outer wrapper ZIP members are inventoried by name/size only; nested archives are not decompressed.']}
 (OUT/'inventory.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
 for r in study:print(json.dumps({'participant_id':r['participant_id'],'condition':r['assigned_condition'],'responses':r['response_count'],'roles':r['response_roles'],'durations':r['response_duration_seconds_by_role'],'annotations':r['annotation_count'],'uncertain':r['uncertain_annotation_count'],'labels':r['label_counts'],'issues':r['issues']},ensure_ascii=False),flush=True)
 print(json.dumps({'inventory':str(OUT/'inventory.json'),'counts':result['counts'],'duplicates':result['duplicate_checks']},indent=2),flush=True)

if __name__=='__main__':main()
