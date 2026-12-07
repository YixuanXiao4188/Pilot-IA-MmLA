"""Reproduce capture-time audit from original ZIPs; no annotation dates used."""
import json,zipfile,datetime
from pathlib import Path
OUT=Path(__file__).resolve().parent
base=json.loads((OUT/'protocol-evidence.json').read_text());rows=[]
def dt(s):return datetime.datetime.fromisoformat(s.replace('Z','+00:00'))
for x in base['participants']:
 with zipfile.ZipFile(x['archive']) as z:
  session=json.loads(z.read(x['session_member']));events=[json.loads(t) for t in z.read(x['events_member']).decode().splitlines() if t.strip()]
 interview=[r for r in session['responses'] if r['role']=='interview'];reading=next(r for r in session['responses'] if r['role']=='reading')
 first,last=interview[0],interview[-1]
 end=next(e for e in events if e['type']=='answer_recording_finished' and e['details']['question_id']==last['questionID'])
 rend=next(e for e in events if e['type']=='answer_recording_finished' and e['details']['question_id']=='reading')
 rstart=next(e for e in events if e['type']=='answer_recording_started' and e['details']['question_id']=='reading')
 rows.append(dict(alias=x['alias'],participant_id=x['participant_id'],condition=x['assignment'],archive=x['archive'],session_member=x['session_member'],events_member=x['events_member'],session_sha256=x['session_sha256'],events_sha256=x['events_sha256'],first_interview_start=first['startedAt'],last_interview_start=last['startedAt'],last_interview_end=end['wall_time'],reading_start=reading['startedAt'],reading_started_event=rstart['wall_time'],reading_end=rend['wall_time'],gap_last_interview_end_to_reading_start_s=(dt(reading['startedAt'])-dt(end['wall_time'])).total_seconds(),span_first_interview_to_reading_start_s=(dt(reading['startedAt'])-dt(first['startedAt'])).total_seconds(),span_first_interview_to_reading_end_s=(dt(rend['wall_time'])-dt(first['startedAt'])).total_seconds()))
result=dict(clock_assumptions=base['summary']['clock_assumptions'],participants=rows,interpretation='Capture times from response startedAt and answer_recording_finished, not annotation createdAt. Timing cannot establish unchanged camera geometry, posture, lighting or task equivalence.')
(OUT/'reading-capture-timing.json').write_text(json.dumps(result,indent=2))
print(json.dumps({'participants':len(rows),'min_gap_s':min(r['gap_last_interview_end_to_reading_start_s'] for r in rows),'max_gap_s':max(r['gap_last_interview_end_to_reading_start_s'] for r in rows),'max_capture_span_s':max(r['span_first_interview_to_reading_end_s'] for r in rows)}))
