#!/usr/bin/env python3
"""Trace two machine-candidate types to unchanged canonical source clocks.

No audio/video is decoded or copied. Existing ASR text is reproduced as draft
machine evidence, never a human transcript or validated psychological label.
"""
from collections import Counter,defaultdict
import csv
from datetime import datetime,timezone
import gzip
import hashlib
import json
import math
from pathlib import Path
import zipfile

ROOT=Path(__file__).resolve().parents[3]
OUT=Path(__file__).resolve().parent
BASE=ROOT/'.local-data/results/cohort-seven-person-features-2026-12-07'
SUPP=ROOT/'.local-data/analysis/direct-feature-assistance-2026-12-07/native_token_normalization'
TYPES={'immediate_repetition_candidate':'research_speech.immediate_repetition_count',
       'conditional_phrase_candidate':'research_speech.conditional_phrase_candidate_count'}


def finite(x):return type(x) in (int,float) and math.isfinite(x)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def jl(p):
    with gzip.open(p,'rt') as stream:return [json.loads(line) for line in stream if line.strip()]


def main():
    inputs={}
    def bind(path):inputs[str(Path(path).resolve())]=sha(path);return path
    run=load(bind(BASE/'run.json'));allrows=jl(bind(BASE/'all_source_windows.jsonl.gz'))
    selected=[r for r in allrows if r['role']=='interview' and r['analysis_selected'] is True]
    assert len(selected)==1410
    by_source=defaultdict(list)
    for row in selected:by_source[row['source_sha256']].append(row)
    with bind(SUPP/'recording_rates.csv').open(encoding='utf-8-sig') as stream:rates=list(csv.DictReader(stream))
    aliases={r['participant_id']:r['alias'] for r in rates}
    expected={(r['source_sha256'],r['feature']):r for r in rates}
    inventory=[];counts=Counter();qualified=Counter();tokens=Counter();window_checks=0;archives={}
    for entry in run['recordings']:
        if entry['role']!='interview':continue
        source=entry['source_sha256'];research=load(bind(entry['research_receipt']))
        speech=research['components']['research_speech'];events=jl(bind(speech['events_file']))
        tracks=jl(bind(speech['tracks_file']));native_rows=jl(bind(speech['windows_file']))
        native={(r['start'],r['end']):r for r in native_rows}
        parent=load(bind(entry['parent_receipt']));reference=parent['export_reference']
        assert parent['source']['sha256']==source and reference['role']=='interview'
        archive=Path(reference['archive']);assert archive.is_file()
        if str(archive) not in archives:
            with zipfile.ZipFile(archive) as z:archives[str(archive)]={i.filename:i.file_size for i in z.infolist()}
        names=archives[str(archive)];relative=reference['relative_file']
        matches=[relative] if relative in names else [n for n in names if n.endswith('/'+relative)]
        assert len(matches)==1,'Original ZIP member must resolve uniquely'
        member=matches[0];assert names[member]==parent['source']['size_bytes']
        for kind,field in TYPES.items():
            short=field.split('.',1)[1];clipcount=cliptokens=clipqualified=0
            for window in by_source[source]:
                value=window['features'].get(field)
                if not(window['qualification'].get(field) is True and finite(value)):continue
                n=native[window['start'],window['end']]
                assert n['qualification'][short] is True and n['features'][short]==value
                opportunity=n['opportunities']['recognized_tokens']
                assert type(opportunity) is int and opportunity>=0 and n['opportunities']['asr_channel_qualified'] is True
                # Match the actual production ownership expression, which differs
                # from event.start for repeated-token episodes spanning a boundary.
                owned=[(i,e) for i,e in enumerate(events) if e['type']==kind and
                       window['start']<=e.get('repeat_onset',e.get('restart_onset',e['start']))<window['end']]
                assert len(owned)==value,(source,kind,window['start'],len(owned),value)
                clipcount+=len(owned);cliptokens+=opportunity;clipqualified+=1;window_checks+=1
                for index,event in owned:
                    indices=event.get('raw_word_indices',[])
                    matched=[r for r in tracks if r['raw_word_index'] in indices and r['audio_span']==event['audio_span'] and r['region_index']==event['region_index']]
                    assert matched and set(indices)=={r['raw_word_index'] for r in matched}
                    context=[r for r in tracks if r['audio_span']==event['audio_span'] and r['region_index']==event['region_index'] and
                             r['end']>=event['start']-3 and r['start']<=event['end']+3]
                    owner=event.get('repeat_onset',event.get('restart_onset',event['start']))
                    row=dict(candidate_id=f"{aliases[entry['participant_id']]}-{reference['question_id']}-{kind}-{index:04d}",
                             review_status='UNREVIEWED_MACHINE_CANDIDATE',human_verdict='',human_notes='',
                             participant_alias=aliases[entry['participant_id']],question_id=reference['question_id'],
                             response_id=entry['response_id'],source_sha256=source,
                             source_archive=str(archive.resolve()),source_member=member,export_relative_file=relative,
                             source_locator=str(archive.resolve())+'!'+member,
                             source_duration_seconds=entry['duration_seconds'],event_index_in_native_file=index,event_type=kind,
                             event_start_seconds=event['start'],event_end_seconds=event['end'],
                             ownership_time_seconds=owner,ownership_rule='repeat_onset' if 'repeat_onset' in event else 'event_start',
                             owning_selected_window_start=window['start'],owning_selected_window_end=window['end'],
                             qualified_window_candidate_count=value,qualified_window_recognized_tokens=opportunity,
                             native_event_text=event.get('text',''),matched_lexical_phrase=event.get('matched_phrase',''),
                             native_context_before=event.get('context_before',''),native_context_after=event.get('context_after',''),
                             raw_word_indices_json=json.dumps(indices),
                             raw_ASR_matched_words_json=json.dumps([{k:r[k] for k in ['raw_word_index','part_index','word','token','start','end','probability']} for r in matched],ensure_ascii=False),
                             raw_ASR_context_json=json.dumps([{k:r[k] for k in ['raw_word_index','word','start','end','probability']} for r in context],ensure_ascii=False),
                             evidence=event.get('evidence',''),qualification_reason='selected interview5s window; qualified finite count; qualified native timed ASR; source-time event ownership exactly matches saved count',
                             review_challenge='Check audible match, speaker/prompt/quotation, alignment and ASR errors; for repetition also deliberate emphasis; do not infer thinking, fluency or actual assistance.',
                             source_events_file=speech['events_file'],source_tracks_file=speech['tracks_file'])
                    inventory.append(row);counts[kind]+=1
            exp=expected[source,field]
            assert clipcount==float(exp['candidate_count_sum']) and cliptokens==int(exp['recognized_token_sum']) and clipqualified==int(exp['qualified_windows'])
            qualified[kind]+=clipqualified;tokens[kind]+=cliptokens
    assert counts=={'immediate_repetition_candidate':7,'conditional_phrase_candidate':110}
    assert qualified=={'immediate_repetition_candidate':1316,'conditional_phrase_candidate':1316}
    assert tokens=={'immediate_repetition_candidate':13117,'conditional_phrase_candidate':13117}
    assert len({r['candidate_id'] for r in inventory})==len(inventory)==117
    assert all(sha(p)==h for p,h in inputs.items()),'Bound source changed'
    inventory.sort(key=lambda r:(r['participant_alias'],r['question_id'],r['ownership_time_seconds'],r['event_type']))
    with (OUT/'candidate_inventory.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(inventory[0]));writer.writeheader();writer.writerows(inventory)
    proof=dict(status='complete',completed_utc=datetime.now(timezone.utc).isoformat(),candidate_status='UNREVIEWED_MACHINE_CANDIDATES',
               precision_review_challenge_packet_only=True,recall_or_population_prevalence_estimable=False,
               human_transcription_or_gold_labels_created=False,media_decoded_copied_or_uploaded=False,
               candidate_counts=dict(counts),qualified_windows_per_feature=dict(qualified),native_recognized_tokens_per_feature=dict(tokens),
               selected_interview_windows=1410,retained_interview_sources=84,positive_candidate_inventory_rows=117,
               per_window_count_ownership_checks=window_checks,owning_time_rule="repeat_onset, otherwise restart_onset, otherwise event.start; half-open source5s intervals",
               count_reconciliation='Every qualified-window event count and every recording candidate/token total matches the prior supplementary denominator CSV.',
               explicit_assigned_condition_not_in_inventory=True,
               source_hashes=inputs,builder_sha256=sha(__file__),inventory_sha256=sha(OUT/'candidate_inventory.csv'))
    (OUT/'packet_receipt.json').write_text(json.dumps(proof,ensure_ascii=False,indent=2)+'\n')
    (OUT/'README.md').write_text('''# Unreviewed speech-candidate validation packet

117 existing machine candidates:7 immediate token repetitions and110 conditional phrase hits. They come only from the same1,316 qualified selected interview windows per feature used in the token-normalization supplement. No human has validated these rows. The inventory does not include assigned condition or model predictions.

Open the original local ZIP/member given by source_locator and inspect the original source seconds. No source video was copied, decoded, re-timed or uploaded. Event start/end and the owning5s window are separate: repeated-token episodes belong by repeat_onset, which can differ from the episode start. The packet exactly reconciles every qualifying window and all84 recording totals with the saved supplement.

ASR words, probabilities and context are reproduced from existing machine artifacts, not newly transcribed speech. Review audible lexical occurrence, timing, speaker/prompt/quotation and ASR errors; for repetitions distinguish exact repeats from deliberate emphasis. Conditional hits mean if/unless/assuming that/provided that, not verified conditional reasoning. Leave human_verdict blank until independent review.

This positive-candidate packet can support a precision challenge, including identifying errors. It cannot estimate recall, specificity, population prevalence, cognitive state or assistance use: it contains no sampled machine-negative intervals and ASR may omit true events. A separate source-sampled negative/reference annotation protocol is needed for those questions. Do not use these same feature-selected cases as independent detector validation.

Reproduce from project root with python3 research/pilot-report-readiness-2026-12-07/validation-packet/build_candidate_packet.py. packet_receipt.json binds the source artifacts, ownership/count proof, script and output hashes. No original result, source, or fitted model is changed.
''')
    print(json.dumps({k:proof[k] for k in ['status','candidate_counts','qualified_windows_per_feature','positive_candidate_inventory_rows','per_window_count_ownership_checks']},indent=2))


if __name__=='__main__':main()
