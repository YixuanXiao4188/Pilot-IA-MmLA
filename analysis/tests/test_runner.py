"""Runner regressions with opaque media and mocked heavy extraction only."""
from __future__ import annotations

import copy
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import uuid
import zipfile

from pilot_features.common import read_jsonl, seal_artifacts, sha256, write_json, write_jsonl
from pilot_features.exports import audit_export as real_audit
from pilot_features.runner import _cached, collect_dataset, discover, process_export, run_sources


PARTICIPANT = "5f53fa18-1c15-49ce-ac8a-ab1b9201a6c6"
WHEN = "2026-12-06T20:00:00Z"


def _export(root, *, extra_roles=False):
    root.mkdir(parents=True)
    responses=[]
    for role in (["interview","practice","reading"] if extra_roles else ["interview"]):
        identifier=str(uuid.uuid4())
        responses.append({"id":identifier,"questionID":"q1" if role=="interview" else role,
                          "role":role,"relativeFile":f"recordings/{role}-{identifier}.mov",
                          "duration":5.,"startedAt":WHEN,"followUpShown":False,"annotations":[]})
    session={"schemaVersion":1,"assignment":{"participantID":PARTICIPANT,"participantCode":"SYNTHETIC",
               "condition":"assisted","source":"researcherAssigned","assignedAt":WHEN},
             "bank":{"version":"runner-control","isPlaceholder":False,"questions":[{"id":"q1","prompt":"Synthetic prompt", "kind":"caseStudy", "difficulty":"easy"}],
                     "readingText":"Synthetic text","readingPrompt":"Read."},
             "stage":"complete","startedAt":WHEN,"responses":responses,"interruptedRecordings":[],
             "annotationProtocolVersion":"quotes-10s-union80-v1"}
    (root/'recordings').mkdir()
    for response in responses:
        (root/response['relativeFile']).write_bytes(b'opaque media '+response['role'].encode())
    if extra_roles:
        session['interruptedRecordings']=[{'id':str(uuid.uuid4()),'questionID':'q1','role':'interview',
                                          'relativeFile':'recordings/interrupted.mov','startedAt':WHEN,'followUpShown':False}]
        (root/'recordings/interrupted.mov').write_bytes(b'opaque interrupted clip')
        (root/'recordings/unreferenced.mov').write_bytes(b'opaque unreferenced clip')
    write_json(root/'session.json',session)
    (root/'events.jsonl').write_text(json.dumps({'type':'control','wall_time':WHEN,'host_uptime_seconds':1.,'app_elapsed_seconds':1.,'details':{}})+'\n')
    manifest={'format':'interview-pilot-export-v1','participant_id':PARTICIPANT,'exported_at':WHEN,'metadata':{},'files':{}}
    for file in root.rglob('*'):
        if file.is_file():manifest['files'][file.relative_to(root).as_posix()]={'sha256':sha256(file),'size':file.stat().st_size}
    write_json(root/'manifest.json',manifest)
    return root,session


def _receipt(root, *, digest='a'*64, participant=PARTICIPANT, role='interview', context=None):
    root.mkdir(parents=True,exist_ok=True)
    raw={'start':0.,'end':5.,'features':{'speech_fraction':.5},'valid_fraction':{'speech_fraction':1.},'missing_reasons':{}}
    expanded={**raw,'features':{'primary.speech_fraction':.5,'ez.object_person_mean_count':1.},
              'valid_fraction':{'primary.speech_fraction':1.,'ez.object_person_mean_count':1.}}
    event={'type':'blink_candidate','start':1.,'end':1.1,'component':'visual_events','source_id':digest[:16]}
    write_jsonl(root/'windows.jsonl.gz',[raw])
    write_jsonl(root/'expanded/windows.jsonl.gz',[expanded])
    write_jsonl(root/'expanded/events.jsonl.gz',[event])
    (root/'expanded/features.csv').write_text('primary.speech_fraction\n0.5\n')
    reference={'participant_id':participant,'response_id':'response-control','question_id':'q1','role':role,
               'annotation_count':900,'condition':'assisted'}
    result={'suite_version':'interview-video-suite-v2','profile':'full','code_fingerprint':'control-code',
            'source':{'sha256':digest,'path':'synthetic-source.mov'},'suite_steps_finished':True,
            'extractors_completed':True,'window_count':1,
            'quality':{'source':{'sha256':digest,'path':'synthetic-source.mov'},'original_measurement':True},'response_context':reference,
            'configuration':{'profile':'full','whisper_model':'small.en','asr':True,'max_seconds':None,
                             'visual_stride':1,'explicit_regions':None,'regions_reviewed':False,'context':context or {}},
            'expanded':{'windows_file':str((root/'expanded/windows.jsonl.gz').resolve()),
                        'csv_file':str((root/'expanded/features.csv').resolve()),
                        'events_file':str((root/'expanded/events.jsonl.gz').resolve())}}
    write_json(root/'qa/quality_report.json',result['quality'])
    seal_artifacts(root)
    write_json(root/'extraction.json',result)
    return result


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.temporary=tempfile.TemporaryDirectory();self.addCleanup(self.temporary.cleanup)
        self.root=Path(self.temporary.name)
        patcher=patch('pilot_features.runner.code_fingerprint',return_value='control-code')
        patcher.start();self.addCleanup(patcher.stop)

    def test_discover_export_roots_without_also_treating_members_as_loose_clips(self):
        source=self.root/'collection';source.mkdir()
        export,_=_export(source/'nested/participant')
        loose=source/'ordinary.mov';loose.write_bytes(b'ordinary clip')
        archive=source/'participant.zip'
        with zipfile.ZipFile(archive,'w') as writer:
            for file in export.rglob('*'):
                if file.is_file():writer.write(file,f'{PARTICIPANT}/{file.relative_to(export).as_posix()}')
        found=discover(source)
        self.assertEqual(set(found),{export.resolve(),loose.resolve(),archive.resolve()})
        self.assertFalse(any(p.suffix=='.mov' and export.resolve() in p.parents for p in found))

    def test_discovery_rejects_symlink_source_and_skips_hidden_loose_media(self):
        source=self.root/'collection';source.mkdir()
        visible=source/'visible.wav';visible.write_bytes(b'visible')
        hidden=source/'.cache';hidden.mkdir();(hidden/'hidden.wav').write_bytes(b'hidden')
        (source/'linked.wav').symlink_to(visible)
        self.assertEqual(discover(source),[visible.resolve()])
        with self.assertRaises(ValueError):discover(source/'linked.wav')

    def test_run_output_cannot_be_created_inside_input_collection(self):
        source=self.root/'collection';source.mkdir();(source/'clip.mov').write_bytes(b'opaque')
        destination=source/'outputs'
        with patch('pilot_features.runner.extract_clip') as extraction:
            with self.assertRaisesRegex(ValueError,'outside'):
                run_sources(source,destination,self.root/'models')
            extraction.assert_not_called()
        self.assertFalse(destination.exists())

    def test_export_output_guard_preserves_all_source_bytes(self):
        source,_=_export(self.root/'participant')
        before={p.relative_to(source):p.read_bytes() for p in source.rglob('*') if p.is_file()}
        with self.assertRaisesRegex(ValueError,'outside'):
            process_export(source,source/'outputs',self.root/'models')
        self.assertEqual(before,{p.relative_to(source):p.read_bytes() for p in source.rglob('*') if p.is_file()})

    def test_cache_happy_path_and_source_hash_model_config_context_and_region_invalidation(self):
        out=self.root/'cache';_receipt(out)
        path=out/'extraction.json'
        self.assertIsNotNone(_cached(path,'a'*64,'full'))
        calls=[{'digest':'b'*64},{'profile':'core'},{'whisper_model':'medium.en'},
               {'context':{'prompt':'a different known prompt'}},{'regions':[[1.,5.]]},{'reviewed':True}]
        for changes in calls:
            kwargs={'digest':'a'*64,'profile':'full',**changes}
            with self.subTest(changes=changes):self.assertIsNone(_cached(path,**kwargs))
        with patch('pilot_features.runner.code_fingerprint',return_value='new-code'):
            self.assertIsNone(_cached(path,'a'*64,'full'))

    def test_cache_rejects_preview_or_incomplete_suite(self):
        for field,value in [('asr',False),('max_seconds',1.),('visual_stride',2)]:
            out=self.root/field;record=_receipt(out);record['configuration'][field]=value
            write_json(out/'extraction.json',record)
            self.assertIsNone(_cached(out/'extraction.json','a'*64,'full'))
        out=self.root/'unfinished';record=_receipt(out);record['suite_steps_finished']=False
        write_json(out/'extraction.json',record)
        self.assertIsNone(_cached(out/'extraction.json','a'*64,'full'))

    def test_cache_rejects_missing_expanded_artifacts(self):
        for field in ('windows_file','csv_file','events_file'):
            out=self.root/field;record=_receipt(out);Path(record['expanded'][field]).unlink()
            self.assertIsNone(_cached(out/'extraction.json','a'*64,'full'))

    def test_cache_rejects_missing_primary_artifact_that_dataset_collection_requires(self):
        out=self.root/'cache';_receipt(out);(out/'windows.jsonl.gz').unlink()
        self.assertIsNone(_cached(out/'extraction.json','a'*64,'full'))

    def test_cache_rejects_corrupt_artifacts_and_missing_seal_but_allows_later_reference_additions(self):
        for name in ('windows.jsonl.gz','expanded/windows.jsonl.gz','expanded/features.csv','expanded/events.jsonl.gz','qa/quality_report.json'):
            with self.subTest(name=name):
                out=self.root/name.replace('/','-');_receipt(out)
                target=out/name;data=target.read_bytes()
                # Same byte count isolates the content-hash check from size.
                target.write_bytes(bytes([data[0]^1])+data[1:])
                self.assertIsNone(_cached(out/'extraction.json','a'*64,'full'))
        out=self.root/'missing-seal';_receipt(out);(out/'derived_manifest.json').unlink()
        self.assertIsNone(_cached(out/'extraction.json','a'*64,'full'))
        out=self.root/'later-reference';_receipt(out)
        (out/'independent-reference-v1.json').write_text('{"reviewed":true}')
        self.assertIsNotNone(_cached(out/'extraction.json','a'*64,'full'))

    def test_malformed_json_receipt_is_cache_miss_not_export_abort(self):
        for index,record in enumerate(([],{'expanded':[]},None)):
            out=self.root/str(index);out.mkdir();write_json(out/'extraction.json',record)
            with self.subTest(record=record):self.assertIsNone(_cached(out/'extraction.json','a'*64,'full'))
        out=self.root/'nested';record=_receipt(out);record['expanded']=[]
        write_json(out/'extraction.json',record)
        self.assertIsNone(_cached(out/'extraction.json','a'*64,'full'))

    def test_duplicate_receipts_deduplicate_source_windows_and_events(self):
        one,two=self.root/'one',self.root/'two';_receipt(one);_receipt(two)
        result=collect_dataset([one,two,one],self.root/'dataset')
        self.assertEqual(result['window_rows'],1)
        self.assertEqual(result['events'],1)
        self.assertEqual(len(result['duplicate_source_windows_excluded']),1)
        self.assertEqual(len(list(read_jsonl(self.root/'dataset/events.jsonl.gz'))),1)

    def test_duplicate_source_events_with_different_scores_do_not_double_count(self):
        one,two=self.root/'one',self.root/'two';_receipt(one);_receipt(two)
        for root,score in ((one,.8),(two,.9)):
            path=root/'expanded/events.jsonl.gz'
            event=list(read_jsonl(path))[0];event['model_score']=score
            event['attempt_note']=root.name
            write_jsonl(path,[event]);seal_artifacts(root)
        result=collect_dataset([one,two],self.root/'dataset')
        self.assertEqual(result['window_rows'],1)
        self.assertEqual(result['events'],1)
        events=list(read_jsonl(self.root/'dataset/events.jsonl.gz'))
        self.assertEqual(len(events),1)
        self.assertIn(events[0]['model_score'],(.8,.9))

    def test_current_receipt_supersedes_old_response_mask_as_whole_attempt(self):
        old,new=self.root/'a-old',self.root/'z-current'
        old_record=_receipt(old);old_record['code_fingerprint']='superseded-code'
        old_record['regions']=[[0.,5.]]
        write_json(old/'extraction.json',old_record)
        new_record=_receipt(new);new_record['regions']=[[5.,10.]]
        new_record['configuration']['explicit_regions']=[[5.,10.]]
        write_json(new/'extraction.json',new_record)
        for name in ('windows.jsonl.gz','expanded/windows.jsonl.gz'):
            rows=list(read_jsonl(new/name))
            for row in rows:row['start'],row['end']=5.,10.
            write_jsonl(new/name,rows)
        events=list(read_jsonl(new/'expanded/events.jsonl.gz'))
        for event in events:event['start'],event['end']=6.,6.1
        write_jsonl(new/'expanded/events.jsonl.gz',events);seal_artifacts(new)
        result=collect_dataset([old,new],self.root/'dataset')
        rows=list(read_jsonl(result['dataset_file']))
        self.assertEqual([(r['start'],r['end']) for r in rows],[(5.,10.)])
        self.assertEqual([r['receipt'] for r in rows],[str((new/'extraction.json').resolve())])
        self.assertEqual([e['start'] for e in read_jsonl(self.root/'dataset/events.jsonl.gz')],[6.])

    def test_canonical_selection_falls_back_when_newer_attempt_artifacts_are_missing_or_corrupt(self):
        for index,artifact in enumerate(('windows.jsonl.gz','expanded/windows.jsonl.gz','qa/quality_report.json')):
            with self.subTest(artifact=artifact):
                old,new=self.root/f'{index}-old',self.root/f'{index}-new'
                old_record=_receipt(old);new_record=_receipt(new)
                old_record['completed_utc']='2026-12-06T21:00:00+00:00'
                new_record['completed_utc']='2026-12-06T22:00:00+00:00'
                write_json(old/'extraction.json',old_record);write_json(new/'extraction.json',new_record)
                if artifact.endswith('windows.jsonl.gz') and artifact.startswith('expanded'):
                    (new/artifact).write_bytes(b'corrupted gzip artifact')
                else:
                    (new/artifact).unlink()
                result=collect_dataset([old,new],self.root/f'dataset-{index}')
                rows=list(read_jsonl(result['dataset_file']))
                self.assertEqual(len(rows),1)
                self.assertEqual(rows[0]['receipt'],str((old/'extraction.json').resolve()))

    def test_participant_groups_and_roles_stay_metadata_unknown_targets_stay_unknown(self):
        one,two=self.root/'one',self.root/'two'
        _receipt(one,digest='a'*64,participant='participant-a',role='interview')
        _receipt(two,digest='b'*64,participant='participant-b',role='practice')
        result=collect_dataset([one,two],self.root/'dataset')
        rows=list(read_jsonl(result['dataset_file']))
        self.assertEqual({row['participant_id'] for row in rows},{'participant-a','participant-b'})
        self.assertEqual({row['role'] for row in rows},{'interview','practice'})
        for row in rows:
            self.assertEqual(row['features'],{'speech_fraction':.5})
            self.assertNotIn('annotation_count',row['expanded_features'])
            self.assertNotIn('condition',row['expanded_features'])
            self.assertIsNone(row['target']);self.assertFalse(row['assessable']);self.assertIsNone(row['target_source'])
        with Path(result['csv_file']).open() as stream:
            header=next(csv.reader(stream))
        self.assertIn('participant_id',header)
        self.assertNotIn('condition',header)
        self.assertNotIn('annotation_count',header)

    def test_all_roles_include_interrupted_and_unreferenced_without_primary_eligibility(self):
        source,_=_export(self.root/'participant',extra_roles=True)
        calls=[]
        def fake_extract(media,out,models,**kwargs):
            calls.append(kwargs['context'])
            return _receipt(Path(out),digest=sha256(media),context=kwargs['context'])
        def metadata_audit(path,out,**kwargs):return real_audit(path,out,decode=False)
        with patch('pilot_features.runner.audit_export',side_effect=metadata_audit),patch('pilot_features.runner.extract_clip',side_effect=fake_extract):
            result=process_export(source,self.root/'out',self.root/'models')
        self.assertEqual(result['status'],'complete',result)
        self.assertEqual({context['role'] for context in calls},{'interview','practice','reading','interrupted','unreferenced'})
        self.assertEqual(len(calls),5)
        for context in calls:
            self.assertEqual(context['eligible_main_interview'],context['role']=='interview')
            self.assertFalse(context['participant_annotations_are_predictors'])

    def test_parallel_clip_isolation_collects_failure_and_can_resume_successes(self):
        from concurrent.futures import ThreadPoolExecutor
        source, session = _export(self.root/'participant', extra_roles=True)
        outputs = []
        def fake_extract(media, out, models, **kwargs):
            outputs.append(Path(out))
            if kwargs['context']['role'] == 'practice':
                raise RuntimeError('controlled failed engine')
            return _receipt(Path(out), digest=sha256(media), context=kwargs['context'])
        def pool(**kwargs):
            self.assertEqual(kwargs['max_workers'], 2)
            self.assertEqual(kwargs['mp_context'].get_start_method(), 'spawn')
            return ThreadPoolExecutor(max_workers=2)
        with patch('pilot_features.runner.audit_export', side_effect=lambda path,out,**kwargs:real_audit(path,out,decode=False)), patch('pilot_features.runner.extract_clip',side_effect=fake_extract), patch('pilot_features.runner.ProcessPoolExecutor',side_effect=pool):
            result = process_export(source,self.root/'out',self.root/'models',workers=2)
            resumed = process_export(source,self.root/'out',self.root/'models',workers=2,resume=True)
        self.assertEqual(result['status'],'partial')
        self.assertEqual(len(result['clips']),4)
        self.assertEqual(len(result['failures']),1)
        self.assertIn('controlled failed engine',result['failures'][0]['error'])
        self.assertEqual(len(set(outputs)),5)
        self.assertEqual(len(outputs),6)  # Only the failed clip runs a second time.
        self.assertTrue(all(row['resumed'] for row in resumed['clips']))
        self.assertEqual(len(resumed['failures']),1)
        progress=json.loads((self.root/'out/batch.progress.json').read_text())
        self.assertEqual(len(progress['clips']),4)
        self.assertEqual(len(progress['failures']),1)
        for row in result['clips']:
            self.assertTrue(Path(row['receipt']).is_file())

    def test_worker_bound_checked_before_creating_outputs(self):
        source,_=_export(self.root/'participant')
        for invalid in (0,5,True,1.5):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError,'workers'):
                process_export(source,self.root/'out',self.root/'models',workers=invalid)
        self.assertFalse((self.root/'out').exists())

    def test_interview_only_does_not_run_practice_reading_or_unreferenced(self):
        source,_=_export(self.root/'participant',extra_roles=True)
        calls=[]
        def fake_extract(media,out,models,**kwargs):
            calls.append(kwargs['context'])
            return _receipt(Path(out),digest=sha256(media),context=kwargs['context'])
        with patch('pilot_features.runner.audit_export',side_effect=lambda path,out,**kwargs:real_audit(path,out,decode=False)),patch('pilot_features.runner.extract_clip',side_effect=fake_extract):
            result=process_export(source,self.root/'out',self.root/'models',roles='interview')
        self.assertEqual(result['status'],'complete',result)
        self.assertEqual([context['role'] for context in calls],['interview'])

    def test_export_reference_and_qa_rewrites_leave_result_resumable_without_reexecuting_models(self):
        source,_=_export(self.root/'participant')
        calls=[]
        def fake_extract(media,out,models,**kwargs):
            calls.append(kwargs['context'])
            return _receipt(Path(out),digest=sha256(media),context=kwargs['context'])
        with patch('pilot_features.runner.audit_export',side_effect=lambda path,out,**kwargs:real_audit(path,out,decode=False)),patch('pilot_features.runner.extract_clip',side_effect=fake_extract):
            first=process_export(source,self.root/'out',self.root/'models')
            second=process_export(source,self.root/'out',self.root/'models',resume=True)
        self.assertEqual(first['status'],'complete',first)
        self.assertEqual(second['status'],'complete',second)
        self.assertEqual(len(calls),1)
        self.assertTrue(second['clips'][0]['resumed'])

    def test_unfinished_required_engines_make_standalone_run_and_export_batch_partial(self):
        source=self.root/'clip.mov';source.write_bytes(b'opaque standalone source')
        def incomplete_extract(media,out,models,**kwargs):
            result=_receipt(Path(out),digest=sha256(media),context=kwargs.get('context'))
            result['suite_steps_finished']=False
            result['extractors_completed']=False
            write_json(Path(out)/'extraction.json',result)
            return result
        with patch('pilot_features.runner.extract_clip',side_effect=incomplete_extract):
            run=run_sources(source,self.root/'run',self.root/'models')
        self.assertEqual(run['status'],'partial',run)
        export,_=_export(self.root/'participant')
        with patch('pilot_features.runner.audit_export',side_effect=lambda path,out,**kwargs:real_audit(path,out,decode=False)),patch('pilot_features.runner.extract_clip',side_effect=incomplete_extract):
            batch=process_export(export,self.root/'batch',self.root/'models')
        self.assertEqual(batch['status'],'partial',batch)

    def test_resume_with_changed_model_config_creates_separate_attempt_and_then_reuses_it(self):
        source,_=_export(self.root/'participant')
        calls=[]
        def fake_extract(media,out,models,**kwargs):
            calls.append(kwargs['whisper_model'])
            result=_receipt(Path(out),digest=sha256(media),context=kwargs['context'])
            result['configuration']['whisper_model']=kwargs['whisper_model']
            write_json(Path(out)/'extraction.json',result)
            return result
        with patch('pilot_features.runner.audit_export',side_effect=lambda path,out,**kwargs:real_audit(path,out,decode=False)),patch('pilot_features.runner.extract_clip',side_effect=fake_extract):
            first=process_export(source,self.root/'out',self.root/'models',whisper_model='small.en')
            self.assertEqual(first['status'],'complete',first)
            receipt=Path(first['clips'][0]['receipt'])
            preserved={p:p.read_bytes() for p in (receipt,receipt.parent/'windows.jsonl.gz',receipt.parent/'qa/quality_report.json')}
            changed=process_export(source,self.root/'out',self.root/'models',resume=True,whisper_model='medium.en')
            resumed=process_export(source,self.root/'out',self.root/'models',resume=True,whisper_model='medium.en')
        self.assertEqual(changed['status'],'complete',changed)
        self.assertNotEqual(changed['clips'][0]['receipt'],str(receipt))
        self.assertIn('attempts',Path(changed['clips'][0]['receipt']).parts)
        self.assertFalse(changed['clips'][0]['resumed'])
        self.assertTrue(resumed['clips'][0]['resumed'])
        self.assertEqual(changed['clips'][0]['receipt'],resumed['clips'][0]['receipt'])
        self.assertEqual(calls,['small.en','medium.en'])
        self.assertEqual(preserved,{p:p.read_bytes() for p in preserved})

    def test_same_archive_path_media_and_annotation_count_cannot_reuse_stale_report_metadata(self):
        # The recording and annotation count are deliberately unchanged. Only
        # report boundaries/text/uncertainty change inside the same ZIP path.
        # A safe implementation may refresh metadata or retry extraction; this
        # contract does not force unnecessary model reruns.
        changes={
            'boundaries':{'start':1.2,'end':2.0},
            'text':{'labelText':'Revised supplied activity label'},
            'uncertainty':{'isUncertain':True},
        }
        for name,mutation in changes.items():
            with self.subTest(change=name):
                base=self.root/name
                source,session=_export(base/'export')
                annotation={'id':str(uuid.uuid4()),'start':.2,'end':.8,'labelID':'working-out',
                            'labelText':'Working out information','isUncertain':False,'createdAt':WHEN}
                session['responses'][0]['annotations']=[annotation]
                archive=base/'same-export.zip'
                def rewrite_archive():
                    write_json(source/'session.json',session)
                    manifest=json.loads((source/'manifest.json').read_text())
                    manifest['files']['session.json']={'sha256':sha256(source/'session.json'),'size':(source/'session.json').stat().st_size}
                    write_json(source/'manifest.json',manifest)
                    with zipfile.ZipFile(archive,'w') as writer:
                        for file in sorted(source.rglob('*')):
                            if file.is_file():writer.write(file,f'{PARTICIPANT}/{file.relative_to(source).as_posix()}')
                rewrite_archive()
                media_digest=sha256(source/session['responses'][0]['relativeFile'])
                def fake_extract(media,out,models,**kwargs):
                    return _receipt(Path(out),digest=sha256(media),context=kwargs['context'])
                with patch('pilot_features.runner.audit_export',side_effect=lambda path,out,**kwargs:real_audit(path,out,decode=False)),patch('pilot_features.runner.extract_clip',side_effect=fake_extract):
                    first=process_export(archive,base/'out',self.root/'models')
                    self.assertEqual(first['status'],'complete',first)
                    original=json.loads(Path(first['clips'][0]['receipt']).read_text())
                    self.assertEqual(original['participant_reports'],[annotation])
                    session['responses'][0]['annotations']=[dict(annotation,**mutation)]
                    rewrite_archive()
                    self.assertEqual(sha256(source/session['responses'][0]['relativeFile']),media_digest)
                    updated=process_export(archive,base/'out',self.root/'models',resume=True)
                self.assertEqual(updated['status'],'complete',updated)
                current=json.loads(Path(updated['clips'][0]['receipt']).read_text())
                expected=session['responses'][0]['annotations']
                self.assertEqual(current['source']['sha256'],original['source']['sha256'])
                self.assertEqual(len(current['participant_reports']),len(original['participant_reports']))
                self.assertEqual(current['participant_reports'],expected)
                dataset=collect_dataset([base/'out'],base/'dataset')
                reports=list(read_jsonl(dataset['dataset_file']))[0]['participant_reports']
                self.assertEqual(len(reports),1)
                self.assertAlmostEqual(reports[0]['overlap_seconds'],expected[0]['end']-expected[0]['start'])
                self.assertEqual(reports[0]['label_text'],expected[0]['labelText'])
                self.assertEqual(reports[0]['is_uncertain'],expected[0]['isUncertain'])


if __name__=='__main__':unittest.main()
