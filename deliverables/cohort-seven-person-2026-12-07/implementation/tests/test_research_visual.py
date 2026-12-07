"""Controls for literature-linked observations, missingness and timing."""
import copy
import math
from pathlib import Path
import tempfile
import unittest

from pilot_features.common import read_jsonl, write_jsonl, sha256
from pilot_features import research_visual as rv


def rows(n=50, step=.1):
    tracks=[]
    gaze=[]
    for i in range(n):
        t=round(i*step,8)
        end=round((i+1)*step,8)
        tracks.append(dict(t=t,end=end,region_id=0,features={
            'head_yaw_deg':30.,'head_pitch_deg':10.,'head_angular_speed_deg_s':12.,
            'head_relative_shoulder_x':.1*(i%2),'head_relative_shoulder_y':0.},
            quality={'head_valid':True,'shoulders_valid':True,'eyes_valid':True},
            states={'bilateral_closed':False,'left_near_face':False,'right_near_face':None,
                    'left_chin_support':False,'right_chin_support':None}))
        gaze.append(dict(t=t,end=end,region_id=0,features={'gaze_yaw_deg':-12.,
                    'gaze_pitch_deg':5.,'gaze_angular_speed_deg_s':10.},
                    quality={'gaze_valid':True},states={}))
    return tracks,gaze


def event(kind,start,end,**extra):
    return {**dict(type=kind,start=start,end=end,duration_seconds=end-start,
                   region_id=0,boundary_censored=False),**extra}


def summarize(tracks=None,gaze=None,events=None,audio=None,windows=None,regions=None):
    if tracks is None:tracks,gaze=rows()
    return rv.summarize(rv.posture_tracks(tracks),gaze,events or [],audio or {},
                        windows or [{'start':0.,'end':5.,'region_id':0}],regions or [[0.,5.]])


class ResearchVisualTests(unittest.TestCase):
    def test_head_and_gaze_remain_distinct_without_fabricated_eye_transform(self):
        r=summarize()[0]
        self.assertAlmostEqual(r['features']['head_yaw_mean_deg'],30.)
        self.assertAlmostEqual(r['features']['model_gaze_yaw_mean_deg'],-12.)
        self.assertIsNone(r['features']['eye_in_head_yaw_mean_deg'])
        self.assertFalse(r['qualification']['eye_in_head_yaw_mean_deg'])
        self.assertIn('no_validated_common',r['missing_reasons']['eye_in_head_yaw_mean_deg'])

    def test_missing_measurements_never_become_zero_behavior(self):
        t,g=rows()
        for row in t:row['quality']={'head_valid':False,'eyes_valid':False};row['states']={}
        for row in g:row['quality']['gaze_valid']=False;row['features']={}
        r=summarize(t,g)[0]
        for key in ['blink_completed_count','relative_gaze_excursion_count','head_yaw_mean_deg','projected_near_face_fraction']:
            self.assertIsNone(r['features'][key],key)
            self.assertFalse(r['qualification'][key],key)
        # A zero diagnostic valid-eye duration is truthful, not zero blinks.
        self.assertEqual(r['features']['valid_bilateral_eye_seconds'],0.)

    def test_qualified_no_blinks_is_zero_but_mean_duration_has_no_opportunity(self):
        r=summarize()[0]
        self.assertEqual(r['features']['blink_completed_count'],0)
        self.assertEqual(r['features']['blink_rate_per_valid_minute'],0.)
        self.assertTrue(r['qualification']['blink_completed_count'])
        self.assertIsNone(r['features']['blink_duration_mean_s'])
        self.assertFalse(r['qualification']['blink_duration_mean_s'])

    def test_censored_blinks_do_not_enter_completed_count(self):
        t,g=rows();events=[event('blink_candidate',1.,1.2),event('blink_candidate',2.,2.2,boundary_censored=True)]
        r=summarize(t,g,events)[0]
        self.assertEqual(r['features']['blink_completed_count'],1)
        self.assertAlmostEqual(r['features']['blink_duration_mean_s'],.2)

    def test_two_axis_excursions_use_union_for_occupancy_but_distinct_counts(self):
        t,g=rows();events=[event('gaze_excursion_candidate',1.,2.,axis='gaze_yaw_deg'),
                          event('gaze_excursion_candidate',1.,2.,axis='gaze_pitch_deg')]
        r=summarize(t,g,events)[0]
        self.assertEqual(r['features']['relative_gaze_excursion_count'],2)
        self.assertAlmostEqual(r['features']['relative_gaze_excursion_occupancy'],.2)

    def test_return_inherits_unobserved_parent_boundary(self):
        t,g=rows();events=[event('gaze_excursion_candidate',1.,2.,axis='gaze_yaw_deg',boundary_censored=True),
                          event('gaze_return_candidate',2.,2.2,axis='gaze_yaw_deg')]
        r=summarize(t,g,events)[0]
        self.assertEqual(r['features']['relative_gaze_return_count'],0)

    def test_vad_overlap_and_lags_are_source_seconds_not_private_phases(self):
        t,g=rows();events=[event('gaze_excursion_candidate',1.,2.,axis='gaze_yaw_deg'),
                          event('gaze_return_candidate',2.,2.2,axis='gaze_yaw_deg')]
        audio={'vad_status':'complete','valid_intervals':[[0.,5.]],'speech_intervals':[[1.5,2.],[2.5,3.]]}
        r=summarize(t,g,events,audio)[0]
        self.assertAlmostEqual(r['features']['relative_gaze_excursion_during_vad_fraction'],.5)
        self.assertAlmostEqual(r['features']['relative_gaze_excursion_to_next_vad_onset_mean_s'],.5)
        self.assertAlmostEqual(r['features']['relative_gaze_return_to_next_vad_onset_mean_s'],.5)

    def test_audio_gap_and_region_boundary_prevent_lag(self):
        t,g=rows();events=[event('gaze_excursion_candidate',1.,1.4,axis='gaze_yaw_deg')]
        audio={'vad_status':'complete','valid_intervals':[[0.,1.6],[2.,5.]],'speech_intervals':[[2.5,3.]]}
        r=summarize(t,g,events,audio)[0]
        self.assertIsNone(r['features']['relative_gaze_excursion_to_next_vad_onset_mean_s'])
        audio['valid_intervals']=[[0.,5.]]
        r=summarize(t,g,events,audio,regions=[[0.,2.],[2.,5.]])[0]
        self.assertIsNone(r['features']['relative_gaze_excursion_to_next_vad_onset_mean_s'])

    def test_positive_hold_and_release_require_previous_movement(self):
        t,g=rows(n=60)
        for i,row in enumerate(t):
            if 15<=i<45:
                row['features']['head_angular_speed_deg_s']=0.
                row['features']['head_relative_shoulder_x']=.1
        prepared=rv.posture_tracks(t)
        events=rv._posture_events(prepared)
        holds=[e for e in events if e['type']=='relative_posture_hold_proxy' and not e['boundary_censored']]
        releases=[e for e in events if e['type']=='relative_posture_release_proxy' and not e['boundary_censored']]
        self.assertEqual(len(holds),1)
        self.assertEqual(len(releases),1)
        self.assertAlmostEqual(releases[0]['start'],4.5)
        self.assertEqual(holds[0]['rule_version'],rv.VERSION)

    def test_constant_flat_trajectory_cannot_manufacture_relative_hold(self):
        t,g=rows()
        for row in t:
            row['features']['head_angular_speed_deg_s']=0.
            row['features']['head_relative_shoulder_x']=0.
        prepared=rv.posture_tracks(t)
        self.assertTrue(all(r['states']['posture_relative_hold'] is None for r in prepared))
        self.assertFalse(rv._posture_events(prepared))

    def test_hold_state_resets_after_source_gap_and_nan(self):
        t,g=rows()
        for i in range(15,30):
            t[i]['features']['head_angular_speed_deg_s']=0.
            t[i]['features']['head_relative_shoulder_x']=.1
        t[23]['features']['head_angular_speed_deg_s']=math.nan
        for row in t[30:]:row['t']+=1.;row['end']+=1.
        p=rv.posture_tracks(t)
        self.assertIsNone(p[23]['states']['head_relative_hold'])
        self.assertIsNone(p[30]['states']['posture_relative_hold'])
        self.assertTrue(all(e['boundary_censored'] for e in rv._posture_events(p) if e['type']=='relative_posture_hold_proxy'))

    def test_observed_hand_denominator_is_independent_of_proximity_value(self):
        t,g=rows()
        before=summarize(t,g)[0]
        for row in t:row['states']['left_near_face']=True
        after=summarize(t,g)[0]
        key='projected_near_face_fraction'
        self.assertEqual(before['valid_fraction'][key],after['valid_fraction'][key])
        self.assertEqual(before['features'][key],0.)
        self.assertEqual(after['features'][key],1.)
        self.assertIsNone(after['features']['confirmed_self_touch_seconds'])

    def test_eye_quality_rejection_and_pupil_prerequisite(self):
        t,g=rows()
        for row in t[:11]:row['quality']['eyes_valid']=False;row['states']['bilateral_closed']=None
        r=summarize(t,g)[0]
        self.assertIsNone(r['features']['blink_completed_count'])
        self.assertIsNone(r['features']['pupil_baseline_corrected_change'])
        self.assertFalse(r['qualification']['pupil_baseline_corrected_change'])

    def test_exact_custom_grid_io_and_source_provenance(self):
        t,g=rows()
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);paths={}
            for key,name,data in [('tracks_file','t.jsonl.gz',t),('gaze_tracks_file','g.jsonl.gz',g),('events_file','e.jsonl.gz',[])]:
                paths[key]=str(root/name);write_jsonl(paths[key],data)
            receipt={'regions':[[0.,5.]],'visual_events':{**paths,'metadata':{'rule_version':'visual-events-1.2'}},'audio':{}}
            windows=[{'start':.25,'end':2.,'original':'a'},{'start':2.,'end':4.75,'original':'b'}]
            result=rv.derive_research_visual(receipt,root/'out',windows=windows)
            self.assertEqual(result['status'],'complete',result)
            generated=list(read_jsonl(result['windows_file']))
            self.assertEqual([(r['start'],r['end'],r['original']) for r in generated],[(.25,2.,'a'),(2.,4.75,'b')])
            self.assertEqual(set(result['metadata']['feature_families']),set(generated[0]['features']))
            self.assertTrue(all('sha256' in x for x in result['metadata']['source_artifacts'].values()))
            for info in result['metadata']['coverage'].values():
                if info['qualifying_windows']:self.assertEqual(info['completion_fraction_qualifying'],1.)

    def test_bad_intervals_and_outside_windows_are_rejected(self):
        t,g=rows();t[1]['t']=0.
        with self.assertRaises(ValueError):rv._slice(t,[[0.,5.]])
        with self.assertRaises(ValueError):rv._windows([{'start':0.,'end':6.}],[[0.,5.]],5.)
        with self.assertRaises(ValueError):rv._regions([[0.,5.],[4.,6.]])

    def test_source_clock_quarantine_recomputes_from_raw_gaze_without_crossing_history(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            raw=root/'gaze.jsonl.gz'
            write_jsonl(raw,[{'t':i/10,'end':(i+1)/10,'face_valid':True,'prediction_valid':True,
                             'gaze_yaw_deg':(40. if i<50 else 3.),'gaze_pitch_deg':6.} for i in range(150)])
            digest=sha256(raw)
            receipt={'source':{'sha256':'a'*64},'regions':[[0.,15.]],
                     'visual':{'status':'complete'},'openface':{'status':'ok','samples_file':str(raw)},
                     'audio':{'vad_status':'complete','valid_intervals':[[0.,15.]],'speech_intervals':[[6.,7.]]},
                     'source_timing_recovery':{'policy':'exact-duplicate-video-PTS-quarantine-v1',
                                              'source_sha256':'a'*64,'masked_visual_windows':[[0.,5.]]}}
            result=rv.derive_research_visual(receipt,root/'out',windows=[{'start':i,'end':i+5} for i in (0,5,10)])
            self.assertEqual(result['status'],'complete',result)
            generated=list(read_jsonl(result['windows_file']))
            self.assertTrue(all(value is None for value in generated[0]['features'].values()))
            self.assertFalse(any(generated[0]['qualification'].values()))
            self.assertEqual(generated[1]['features']['model_gaze_yaw_mean_deg'],3.)
            self.assertTrue(all(e['start']>=5 for e in read_jsonl(result['events_file'])))
            safe=list(read_jsonl(root/'out/timing_safe_visual_events/gaze_derived_tracks.jsonl.gz'))
            self.assertEqual(len(safe),100)
            self.assertIsNone(safe[0]['features']['gaze_angular_speed_deg_s'])
            self.assertTrue(result['metadata']['source_timing_recovery']['event_and_motion_references_recomputed'])
            self.assertEqual(sha256(raw),digest)

    def test_visual_clock_quarantine_cannot_be_rebound_to_another_source(self):
        with tempfile.TemporaryDirectory() as temporary:
            r=rv.derive_research_visual({'source':{'sha256':'a'*64},'regions':[[0,10]],
                                        'source_timing_recovery':{'policy':'exact-duplicate-video-PTS-quarantine-v1',
                                                                 'source_sha256':'b'*64,'masked_visual_windows':[[0,5]]}},Path(temporary))
            self.assertEqual(r['status'],'failed')
            self.assertIn('not bound',r['metadata']['error'])


if __name__=='__main__':unittest.main()
