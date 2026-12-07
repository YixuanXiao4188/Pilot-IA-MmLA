"""Read-only original ZIP protocol audit. No media or original files are modified."""
import collections,csv,datetime,gzip,hashlib,json,statistics,zipfile
from pathlib import Path
ROOT=Path('/Users/yixuanxiao/Downloads/Pilot-IA-MmLA-main')
OUT=ROOT/'research/pilot-report-readiness-2026-12-07/ia-design'
sources=json.loads((ROOT/'.local-data/models/cohort-seven-person-2026-12-07/labels/sources_recordings.json').read_text())
paths={}
for r in sources:
 if r['participant_id'] not in paths:
  receipt=json.loads(Path(r['provenance']['parent_receipt']).read_text());paths[r['participant_id']]=receipt['response_context']['archive']
def union(iv):
 result=[]
 for a,b in sorted(iv):
  if not result or a>result[-1][1]:result.append([a,b])
  else:result[-1][1]=max(result[-1][1],b)
 return result

def seconds(iv):return sum(b-a for a,b in union(iv))
def dt(s):return datetime.datetime.fromisoformat(s.replace('Z','+00:00'))
people=[];labels={};annot=[];eventcounts=collections.Counter();bankhashes=set();sessions=[];timelines=[]
for index,(person,path) in enumerate(sorted(paths.items()),1):
 with zipfile.ZipFile(path) as z:
  sn=next(n for n in z.namelist() if n.endswith('/session.json'));en=next(n for n in z.namelist() if n.endswith('/events.jsonl'))
  sb=z.read(sn);eb=z.read(en);d=json.loads(sb);ev=[json.loads(s) for s in eb.decode().splitlines() if s.strip()]
  bankhash=hashlib.sha256(json.dumps(d['bank'],sort_keys=True,separators=(',',':')).encode()).hexdigest();bankhashes.add(bankhash)
  inter=[r for r in d['responses'] if r['role']=='interview'];read=[r for r in d['responses'] if r['role']=='reading']
  known=[];uncert=[];overlap=0;perlabel=collections.defaultdict(lambda:dict(intervals=0,seconds=0.));mainann=[];endtofirst=[];endtoever=[];reviewwait=[];ordervalid=True
  for r in inter:
   aa=r['annotations'];mainann+=aa
   sub=seconds([(a['start'],a['end']) for a in aa if not a['isUncertain']]);cov=seconds([(a['start'],a['end']) for a in aa]);known.append(sub);uncert.append(cov-sub)
   by=collections.defaultdict(list)
   for a in aa:by[a['labelID']].append((a['start'],a['end']))
   for label,ii in by.items():perlabel[label]['intervals']+=len(ii);perlabel[label]['seconds']+=seconds(ii)
   overlap+=sum(seconds(ii) for ii in by.values())-cov
   finish=next((e for e in ev if e['type']=='answer_recording_finished' and e['details'].get('question_id')==r['questionID']),None)
   if finish:
    first=next((e for e in ev if e['type']=='review_completed' and e['details'].get('response_id')==r['id']),None)
    added=next((e for e in ev if e['type']=='annotation_added' and e['details'].get('response_id')==r['id']),None)
    if added:endtoever.append((dt(added['wall_time'])-dt(finish['wall_time'])).total_seconds())
    if first:reviewwait.append((dt(first['wall_time'])-dt(finish['wall_time'])).total_seconds())
    if aa:endtofirst.append((min(dt(a['createdAt']) for a in aa)-dt(finish['wall_time'])).total_seconds())
    timelines.append(dict(alias=f'P{index:02d}',question_id=r['questionID'],response_id=r['id'],answer_finished=finish['wall_time'],first_review_completed=first['wall_time'] if first else None,first_review_coverage=first['details']['covered_fraction'] if first else None,first_ever_annotation_added=added['wall_time'] if added else None,first_ever_annotation_delay_s=(dt(added['wall_time'])-dt(finish['wall_time'])).total_seconds() if added else None,earliest_retained_annotation_created_at=min(a['createdAt'] for a in aa) if aa else None,retained_annotation_count=len(aa)))
  durations=[a['end']-a['start'] for a in mainann]
  tot=sum(r['duration'] for r in inter);sub=sum(known);unc=sum(uncert)
  counts=collections.Counter(e['type'] for e in ev);eventcounts.update(counts)
  confirms={}
  main_prompt_texts={q['prompt'] for q in d['bank']['questions']}|{q['followUp'] for q in d['bank']['questions'] if q.get('followUp')}
  main_speech_requests=[e for e in ev if e['type']=='placeholder_prompt_speech_requested' and e['details'].get('text') in main_prompt_texts]
  for typ in sorted(t for t in counts if 'participant_confirmed_cluely_' in t):
   vals=[e['details'].get('confirmed') for e in ev if e['type']==typ];confirms[typ]=dict(true=sum(v is True for v in vals),false=sum(v is False for v in vals),other=sum(v not in [True,False] for v in vals))
  row=dict(alias=f'P{index:02d}',participant_id=person,archive=path,session_member=sn,events_member=en,session_sha256=hashlib.sha256(sb).hexdigest(),events_sha256=hashlib.sha256(eb).hexdigest(),
   assignment=d['assignment']['condition'],assignment_source=d['assignment']['source'],assignment_at=d['assignment']['assignedAt'],session_started_at=d['startedAt'],stage=d['stage'],protocol=d['annotationProtocolVersion'],question_bank_version=d['bank']['version'],question_bank_sha256=bankhash,
   bank_order=[q['id'] for q in d['bank']['questions']],response_order=[r['questionID'] for r in inter],roles=dict(collections.Counter(r['role'] for r in d['responses'])),interrupted_recordings=len(d.get('interruptedRecordings',[])),
   source_mov_files=sum(n.lower().endswith('.mov') for n in z.namelist()),session_recorded_main_seconds=tot,main_annotations=len(mainann),known_union_seconds=sub,uncertain_only_seconds=unc,coverage_fraction=(sub+unc)/tot,substantive_fraction=sub/tot,
   same_time_multiple_label_excess_seconds=overlap,exact_or_near_10s_intervals=sum(v>=9.9 for v in durations),annotation_duration_median_s=statistics.median(durations),annotation_max_s=max(durations),
   label_counts_and_seconds=dict(perlabel),behavioral_followups_shown=sum(r['followUpShown'] for r in inter),reading_annotation_count=sum(len(r['annotations']) for r in read),
   seconds_answer_end_to_earliest_retained_annotation=endtofirst,seconds_answer_end_to_first_ever_annotation=endtoever,seconds_answer_end_to_first_review_complete=reviewwait,
   event_type_counts=dict(counts),main_prompt_speech_requests=len(main_speech_requests),main_prompt_speech_request_events=main_speech_requests,cluely_participant_confirmations=confirms,session_fields=sorted(d),nonmedia_members=[n for n in z.namelist() if not n.endswith('/') and not n.lower().endswith('.mov')])
  people.append(row)
  annot+=mainann
summary=dict(people=7,assignment_sources=dict(collections.Counter(p['assignment_source'] for p in people)),conditions=dict(collections.Counter(p['assignment'] for p in people)),distinct_banks=len(bankhashes),all_question_orders_identical=len({tuple(p['response_order']) for p in people})==1,
 main_recordings=sum(p['roles']['interview'] for p in people),practice_recordings=sum(p['roles']['practice'] for p in people),reading_recordings=sum(p['roles']['reading'] for p in people),source_mov_files=sum(p['source_mov_files'] for p in people),
 main_session_recorded_seconds=sum(p['session_recorded_main_seconds'] for p in people),annotations_main=sum(p['main_annotations'] for p in people),annotations_near10=sum(p['exact_or_near_10s_intervals'] for p in people),
 known_union_seconds=sum(p['known_union_seconds'] for p in people),uncertain_only_seconds=sum(p['uncertain_only_seconds'] for p in people),coverage_min=min(p['coverage_fraction'] for p in people),coverage_max=max(p['coverage_fraction'] for p in people),
 behavioral_followups_shown=sum(p['behavioral_followups_shown'] for p in people),event_type_counts=dict(eventcounts),
 available_qualitative_data=['participant custom retrospective interval labels','ASR transcripts tied to source windows (automatic; not independently verified)','camera/microphone replay evidence','annotation edit/replay and participant Cluely confirmation logs'],
 unavailable_in_exports=['prior-knowledge survey','demographics','graded answer-quality rubric or scores','independent coder labels','Cluely suggestion text/history','screen recording or screen-position geometry','eye tracking calibration','objective Cluely consultation timestamps'],
 clock_assumptions=['wall_time and createdAt are app/device wall-clock timestamps with second precision; no independently calibrated clock is available','Delays are elapsed wall-clock intervals, not active replay/annotation durations','Current retained annotation createdAt is distinct from first-ever annotation_added; removed/replaced annotations remain only in event history','review_completed is a UI transition and can report zero coverage; it is not evidence that a clip was actually annotated'],
 interpretation='These are seven researcher-assigned single-condition sessions, not a verified randomized or crossover trial. All time and coverage summaries here use original session.json recorded durations, not independently measured media PTS durations.')
(OUT/'protocol-evidence.json').write_text(json.dumps(dict(summary=summary,participants=people,annotation_timelines=timelines),indent=2,allow_nan=False))
with (OUT/'annotation-timing.csv').open('w',newline='') as f:
 writer=csv.DictWriter(f,fieldnames=list(timelines[0]));writer.writeheader();writer.writerows(timelines)
print(json.dumps(summary,indent=2))
for p in people:print(p['alias'],p['assignment'],round(p['session_recorded_main_seconds']/60,2),'min',p['main_annotations'],'annotations',round(p['coverage_fraction']*100,2),'%covered',p['exact_or_near_10s_intervals'],'near10',p['same_time_multiple_label_excess_seconds'],'multi_excess',p['label_counts_and_seconds'])
