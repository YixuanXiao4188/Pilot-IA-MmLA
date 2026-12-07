#!/usr/bin/env python3
"""Post hoc two-field native-token denominator check; no model fitting.

This does not add tests to or change the primary63-feature correction family.
Only qualified, finite measurements and native observed token opportunities
enter per-recording pooled ratios; each observed recording/person is equal.
"""
from __future__ import annotations

import argparse
import ast
import csv
from datetime import datetime,timezone
import gzip
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import statistics

ROOT=Path(__file__).resolve().parents[4]
FIELDS=('research_speech.conditional_phrase_candidate_count','research_speech.immediate_repetition_count')


def finite(value):return type(value) in (int,float) and math.isfinite(value)


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def load(path):return json.loads(Path(path).read_text(),parse_constant=lambda v:(_ for _ in ()).throw(ValueError('Nonfinite JSON:'+v)))


def jl(path):
    with gzip.open(path,'rt') as stream:return [json.loads(line) for line in stream if line.strip()]


def write_json(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def write_csv(path,rows):
    with Path(path).open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]) if rows else [])
        writer.writeheader()
        for row in rows:writer.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in row.items()})


def check(condition,message):
    if not condition:raise ValueError(message)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--features',type=Path,default=ROOT/'.local-data/results/cohort-seven-person-features-2026-12-07')
    parser.add_argument('--assignments',type=Path,default=ROOT/'.local-data/models/cohort-seven-person-2026-12-07/labels/sources_recordings.json')
    parser.add_argument('--out',type=Path,default=Path(__file__).resolve().parent)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    check(not (args.out/'results.json').exists(),'Existing supplementary results are preserved; choose a new output')
    inputs={}
    def bind(path):inputs[str(Path(path).resolve())]=sha(path);return path
    run=load(bind(args.features/'run.json'));dictionary=load(bind(args.features/'feature_dictionary.json'))
    sources=load(bind(args.assignments));raw=jl(bind(args.features/'all_source_windows.jsonl.gz'))
    selected=[r for r in raw if r['role']=='interview' and r['analysis_selected'] is True]
    check(len({(r['source_sha256'],r['start'],r['end']) for r in selected})==len(selected),'Duplicate selected source windows')
    contexts={r['source_sha256']:r for r in sources};source_entries={r['source_sha256']:r for r in run['recordings']}
    interviews=[s for s in sources if s['role']=='interview'];people={}
    for source in interviews:
        person=source['participant_id'];condition=source['assigned_condition']
        check(condition in {'assisted','unassisted'},'Unknown assignment cannot become a negative')
        check(person not in people or people[person]==condition,'Within-person assignment conflict')
        people[person]=condition
    aliases={person:f'P{i+1:02d}' for i,person in enumerate(sorted(people))}
    rows_by_source={s['source_sha256']:[] for s in interviews}
    for row in selected:
        source=contexts[row['source_sha256']]
        check(all(row.get(k)==source.get(k) for k in ('participant_id','response_id','question_id','role')),'Selected row/source assignment metadata mismatch')
        rows_by_source[row['source_sha256']].append(row)
    recording=[];totals={f:dict(qualified_windows=0,excluded_windows=0,qualified_tokens=0,numerator=0) for f in FIELDS}
    for source in interviews:
        digest=source['source_sha256'];entry=source_entries[digest]
        result=load(bind(entry['research_receipt']));native_path=Path(result['components']['research_speech']['windows_file'])
        native_rows=jl(bind(native_path));native={(r['start'],r['end']):r for r in native_rows}
        check(len(native)==len(native_rows),'Duplicate native speech windows')
        for field in FIELDS:
            short=field.split('.',1)[1];numerator=denominator=qualified=excluded=0
            for row in rows_by_source[digest]:
                native_row=native.get((row['start'],row['end']));check(native_row is not None,'Missing native source-time opportunity row')
                value=row['features'].get(field);opportunity=native_row.get('opportunities',{}).get('recognized_tokens')
                usable=(row['qualification'].get(field) is True and finite(value) and type(opportunity) is int and opportunity>=0)
                if not usable:excluded+=1;continue
                check(native_row['qualification'].get(short) is True and native_row['features'].get(short)==value,'Native/merged qualified feature values differ')
                check(native_row['opportunities'].get('asr_channel_qualified') is True,'Qualified numerator has an unqualified native ASR channel')
                check(value>=0 and abs(value-round(value))<1e-10,'Event numerator must be a finite nonnegative count')
                numerator+=value;denominator+=opportunity;qualified+=1
            rate=100*numerator/denominator if denominator>0 else None
            recording.append({'feature':field,'participant_id':source['participant_id'],'alias':aliases[source['participant_id']],
                'assigned_condition':source['assigned_condition'],'response_id':source['response_id'],'question_id':source['question_id'],
                'source_sha256':digest,'selected_windows':len(rows_by_source[digest]),'qualified_windows':qualified,'excluded_windows':excluded,
                'candidate_count_sum':numerator,'recognized_token_sum':denominator,'candidates_per_100_recognized_tokens':rate,
                'missing_reason':None if denominator>0 else 'no_positive_observed_token_denominator; not_zero_imputed'})
            for key,value in [('qualified_windows',qualified),('excluded_windows',excluded),('qualified_tokens',denominator),('numerator',numerator)]:totals[field][key]+=value
    participant=[];results=[];permutation_rows=[]
    for field in FIELDS:
        for person,condition in sorted(people.items()):
            clips=[r for r in recording if r['feature']==field and r['participant_id']==person]
            available=[r['candidates_per_100_recognized_tokens'] for r in clips if finite(r['candidates_per_100_recognized_tokens'])]
            participant.append({'feature':field,'participant_id':person,'alias':aliases[person],'assigned_condition':condition,
                'recordings_total':len(clips),'recordings_with_positive_token_denominator':len(available),
                'participant_equal_recording_mean_per_100_tokens':statistics.mean(available) if available else None})
        observations=[r for r in participant if r['feature']==field and finite(r['participant_equal_recording_mean_per_100_tokens'])]
        check(len(observations)==len(people)==7,'This requested35-permutation supplement needs all seven observed people; never impute missing participants')
        values=[r['participant_equal_recording_mean_per_100_tokens'] for r in observations]
        assigned={i for i,r in enumerate(observations) if r['assigned_condition']=='assisted'};check(len(assigned)==3,'Expected3assigned-assisted and4unassisted people')
        def difference(indices):
            indices=set(indices);return statistics.mean(v for i,v in enumerate(values) if i in indices)-statistics.mean(v for i,v in enumerate(values) if i not in indices)
        observed=difference(assigned);distribution=[]
        for indices in combinations(range(len(values)),len(assigned)):
            value=difference(indices);distribution.append(abs(value));permutation_rows.append({'feature':field,'assigned_assisted_aliases':[observations[i]['alias'] for i in indices],'mean_difference':value,'absolute_difference':abs(value),'observed_assignment':set(indices)==assigned})
        tail=sum(value>=abs(observed)-1e-12 for value in distribution)
        results.append({'feature':field,'unit':'candidate count per100recognized timed ASR tokens; pooled within qualified recording windows, then equal recordings per person',
            'independent_people':len(values),'assisted_people':len(assigned),'unassisted_people':len(values)-len(assigned),
            'assisted_mean':statistics.mean(v for i,v in enumerate(values) if i in assigned),'unassisted_mean':statistics.mean(v for i,v in enumerate(values) if i not in assigned),
            'assisted_minus_unassisted':observed,'absolute_mean_difference':abs(observed),'exact_two_sided_absolute_tail_p':tail/len(distribution),
            'permutation_tail_count':tail,'permutations':len(distribution),'aggregation':'100*sum(count)/sum(native recognized_tokens) per recording over the same qualified selected windows; equal observed recording mean per person; equal person group means',
            'opportunity_totals':totals[field],'conditional_on_qualified_ASR_and_positive_recording_token_exposure':True})
    code_path=ROOT/'analysis/pilot_features/research_speech.py';tree=ast.parse(code_path.read_text());lexicon=next(ast.literal_eval(n.value)['conditional'] for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='LEXICONS' for t in n.targets))
    bind(code_path)
    for path,digest in inputs.items():check(sha(path)==digest,'Input changed during supplementary analysis')
    output={'status':'complete','completed_utc':datetime.now(timezone.utc).isoformat(),'analysis_role':'post_hoc_two_field_native_token_denominator_check',
        'primary63_test_family_unchanged':True,'not_confirmatory_or_independent_winner_validation':True,
        'target':'Researcher-assigned condition, not verified actual assistance use','selected_interview_windows':len(selected),'retained_interview_sources':len(interviews),
        'results':results,'conditional_lexicon':list(lexicon),'lexical_interpretation':'Longest-first exact normalized English phrase hits: if/unless/assuming that/provided that; not verified conditional reasoning, mental state or stance. Immediate repetitions are exact adjacent normalized single-token repeat candidates; deliberate emphasis and ASR errors remain possible.',
        'null_assumption':'Participant assignment exchangeability is assumed for the exact permutation null; randomization is not established.',
        'multiplicity':'Two explicitly supplementary unadjusted post hoc p-values; not silently added to or substituted for the primary63-test family.',
        'limitations':['Recognized tokens are ASR opportunities, not exhaustive acoustic word counts.','Selected prompt exclusion is automated and does not establish speaker identity.','Count onsets and token midpoints follow existing window definitions; source grid and event definitions are unchanged.','Token normalization does not control camera, language, task response style, ASR reliability or other confounders.','Only seven people; correlated windows/recordings are not permutation units.'],
        'source_files':inputs,'script_sha256':sha(__file__)}
    write_csv(args.out/'recording_rates.csv',recording);write_csv(args.out/'participant_rates.csv',participant);write_csv(args.out/'permutations.csv',permutation_rows)
    write_json(args.out/'results.json',output)
    (args.out/'METHOD.md').write_text('Post hoc supplementary denominator check for exactly two already inspected fields.\n\nUse qualified finite counts and native recognized-token opportunities from the same selected interview windows. Pool numerator/denominator within recording; give observed recordings equal weight within person and people equal weight within condition. A zero token denominator is missing, never zero rate. All seven people are required for the35assignments of3assisted/4unassisted; p is the full exact absolute-mean-difference tail including observed assignment, without MonteCarlo/+1 correction.\n\nThese two unadjusted supplementary checks do not replace or expand the primary63-feature multiplicity family. They are not confirmatory evidence, new-model validation, or proof of actual assistance use/cognitive state. Exact lexicons, source hashes, exclusion/opportunity counts and all permutations are in results.json and CSVs.\n')
    print(json.dumps({'status':'complete','output':str(args.out.resolve()),'results':results},indent=2))


if __name__=='__main__':main()
