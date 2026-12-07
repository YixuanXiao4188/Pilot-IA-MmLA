"""Synthetic rule controls, not claims about biological detection accuracy."""
import copy
import tempfile
from pathlib import Path
import unittest

from pilot_features.common import read_jsonl, write_jsonl
from pilot_features.visual_events import (EYES, HandTracker, aggregate_windows, build_events,
    closure_events, derive_visual, eye_state, eyelid_ear, reduce_visual)


def point(x, y):
    return {"x": x/640., "y": y/480., "z": 0., "visibility": 1., "presence": 1.}


def sample(t, *, left=False, right=False, valid=True, hand_x=None, pitch=0., yaw=0.):
    face = [point(320, 200) for _ in range(478)]
    for side, closed in (("left", left), ("right", right)):
        center = 380 if side == "left" else 260
        outer, inner, top1, bottom1, top2, bottom2 = EYES[side]
        face[outer], face[inner] = point(center-20, 200), point(center+20, 200)
        gap = 1.5 if closed else 6
        face[top1], face[bottom1] = point(center-5, 200-gap), point(center-5, 200+gap)
        face[top2], face[bottom2] = point(center+5, 200-gap), point(center+5, 200+gap)
    face[234], face[454], face[152] = point(200, 200), point(440, 200), point(320, 280)
    for index in (13,14,61,291,78,308): face[index]=point(320,240)
    pose=[point(320,300) for _ in range(33)]
    for i,xy in {11:(220,300),12:(420,300),13:(200,360),14:(440,360),15:(180,420),16:(460,420)}.items(): pose[i]=point(*xy)
    return {"t": round(t,6), "end": round(t+.1,6), "face_valid":valid, "head_pose_valid":valid,
            "head_pitch_deg":pitch if valid else None,"head_yaw_deg":yaw if valid else None,"head_roll_deg":0. if valid else None,
            "head_relative_shoulder_x":0.,"head_relative_shoulder_y":-.5,
            "shoulders_valid":True,"shoulder_width_pixels":200.,"shoulder_midpoint_pixels":[320.,300.],"shoulder_tilt_deg":0.,
            "image_width":640,"image_height":480,"face_count":1 if valid else 0,"pose_count":1,
            "face_landmarks":[face] if valid else [],"pose_landmarks":[pose],
            "face_blendshapes":[[{"category_name":"eyeBlinkLeft","score":.9 if left else .1},{"category_name":"eyeBlinkRight","score":.9 if right else .1}]],
            "hand_landmarks":[[point(hand_x,280) for _ in range(21)]] if hand_x is not None else [],
            "handedness":[[{"category_name":"Left","score":.99}]] if hand_x is not None else []}


class VisualEventTests(unittest.TestCase):
    def test_ear_corrects_non_square_pixel_axes(self):
        raw=sample(0)
        self.assertAlmostEqual(eyelid_ear(raw['face_landmarks'][0],'left',640,480),.3)
        raw=sample(0,left=True)
        self.assertAlmostEqual(eyelid_ear(raw['face_landmarks'][0],'left',640,480),.075)

    def test_contradictory_blink_score_geometry_is_missing(self):
        self.assertIsNone(eye_state(.9,.3,False))
        self.assertIsNone(eye_state(.1,.075,True))
        self.assertTrue(eye_state(.9,.075,False))
        self.assertFalse(eye_state(.1,.3,True))

    def test_zero_lid_aperture_with_distinct_eye_corners_is_valid_closed_eye(self):
        raw=[sample(i/10,left=i in (4,5),right=i in (4,5)) for i in range(10)]
        for row in raw[4:6]:
            for side in ('left','right'):
                _,_,top1,bottom1,top2,bottom2=EYES[side]
                row['face_landmarks'][0][bottom1]=copy.deepcopy(row['face_landmarks'][0][top1])
                row['face_landmarks'][0][bottom2]=copy.deepcopy(row['face_landmarks'][0][top2])
            self.assertEqual(eyelid_ear(row['face_landmarks'][0],'left',640,480),0)
        tracks=reduce_visual(raw,[[0,1]])
        self.assertTrue(tracks[4]['quality']['eyes_valid'])
        self.assertTrue(tracks[4]['states']['bilateral_closed'])
        blinks=[e for e in closure_events(tracks) if e['type']=='blink_candidate']
        self.assertEqual(len(blinks),1)
        self.assertFalse(blinks[0]['boundary_censored'])

    def test_missing_or_zero_width_eye_remains_missing_not_zero_aperture(self):
        for mode in ('zero_width','missing_landmark','nonfinite_landmark'):
            raw=sample(0,left=True,right=True)
            points=raw['face_landmarks'][0]
            corner1,corner2,top1,_,_,_=EYES['left']
            if mode=='zero_width':points[corner2]=copy.deepcopy(points[corner1])
            elif mode=='missing_landmark':points[top1]['x']=None
            else:points[top1]['x']=float('nan')
            self.assertIsNone(eyelid_ear(points,'left',640,480),mode)
            track=reduce_visual([raw],[[0,.1]])[0]
            self.assertIsNone(track['states']['left_eye_closed'],mode)
            self.assertFalse(track['quality']['eyes_valid'],mode)

    def test_real_case_near_zero_aperture_does_not_split_complete_blink(self):
        # Numeric counterexample from a source-verified closure. Landmarks here
        # remain synthetic, with the actual measured EAR/score trajectory.
        trace=[
            (32.79672,.2889272696,.0889748186,.3494489669,.0438650958),
            (32.83005,.1814510713,.3750015795,.2642046178,.2648195326),
            (32.86338,.0096260996,.7926822901,.0161833641,.6845428944),
            (32.89671,.0115135962,.8375503421,.0317010232,.7480624914),
            (32.93004,.0031388874,.8173426390,.0174170502,.6990975142),
            (32.96337,.0074395292,.7881301045,.0264184885,.7294046879),
            (32.99670,.0496377747,.6702767611,.0562535209,.6198618412),
            (33.03003,.0600965281,.6396437883,.1043158298,.5268449187),
            (33.06336,.1316592633,.4500982463,.1953650611,.3378473818),
            (33.09669,.1629311447,.3996588290,.1978923440,.3133499324),
            (33.13002,.2178202488,.2687398493,.2452600024,.2311525494),
            (33.16335,.2292814824,.2215604931,.2446715078,.1946373880),
        ]
        raw=[]
        for t,left_ear,left_score,right_ear,right_score in trace:
            row=sample(t);row['end']=round(t+.03333,6)
            for side,ear,score in (('left',left_ear,left_score),('right',right_ear,right_score)):
                center=380 if side=='left' else 260
                _,_,top1,bottom1,top2,bottom2=EYES[side]
                gap=ear*20 # width40px, EAR=(two vertical distances)/(2*width)
                face=row['face_landmarks'][0]
                face[top1],face[bottom1]=point(center-5,200-gap),point(center-5,200+gap)
                face[top2],face[bottom2]=point(center+5,200-gap),point(center+5,200+gap)
                for category in row['face_blendshapes'][0]:
                    if category['category_name']=='eyeBlink'+side.title():category['score']=score
            raw.append(row)
        events=closure_events(reduce_visual(raw,[[32.79672,33.19668]]))
        blinks=[e for e in events if e['type']=='blink_candidate']
        self.assertEqual(len(blinks),1)
        self.assertAlmostEqual(blinks[0]['start'],32.86338)
        self.assertAlmostEqual(blinks[0]['end'],33.13002)
        self.assertAlmostEqual(blinks[0]['duration_seconds'],.26664)
        self.assertFalse(blinks[0]['boundary_censored'])
        self.assertFalse(any(e['type']=='censored_bilateral_closed_interval' for e in events))

    def test_bookended_blink_crossing_window_counted_once(self):
        raw=[sample(i/10,left=i in (9,10),right=i in (9,10)) for i in range(20)]
        tracks=reduce_visual(raw,[[0,2]])
        events=closure_events(tracks)
        blink=[e for e in events if e['type']=='blink_candidate']
        self.assertEqual(len(blink),1)
        self.assertAlmostEqual(blink[0]['duration_seconds'],.2)
        windows=aggregate_windows(tracks,[],events,[[0,2]],1)
        self.assertEqual(windows[0]['features']['blink_candidate_count'],1)
        self.assertEqual(windows[1]['features']['blink_candidate_count'],0)
        self.assertAlmostEqual(windows[0]['features']['blink_candidate_rate_per_valid_minute'],60)

    def test_invalid_eye_frame_censors_instead_of_joining_blink(self):
        raw=[sample(i/10,left=i in (4,5,6),right=i in (4,5,6),valid=i!=5) for i in range(10)]
        events=closure_events(reduce_visual(raw,[[0,1]]))
        self.assertFalse(any(e['type']=='blink_candidate' for e in events))
        self.assertTrue(any(e['boundary_censored'] for e in events))

    def test_pts_gap_does_not_join_closed_intervals(self):
        raw=[sample(i/10,left=i in (4,6),right=i in (4,6)) for i in range(10) if i!=5]
        events=closure_events(reduce_visual(raw,[[0,1]]))
        self.assertFalse(any(e['type']=='blink_candidate' for e in events))

    def test_adjacent_review_regions_do_not_join_blink(self):
        raw=[sample(i/10,left=i in (4,5),right=i in (4,5)) for i in range(10)]
        events=closure_events(reduce_visual(raw,[[0,.5],[.5,1]]))
        self.assertFalse(any(e['type']=='blink_candidate' for e in events))

    def test_prolonged_closure_and_wink_are_distinct(self):
        raw=[sample(i/10,left=2<=i<=12,right=2<=i<=12) for i in range(20)]
        events=closure_events(reduce_visual(raw,[[0,2]]))
        self.assertEqual(sum(e['type']=='prolonged_eye_closure_candidate' for e in events),1)
        self.assertFalse(any(e['type']=='blink_candidate' for e in events))
        raw=[sample(i/10,left=i in (4,5)) for i in range(10)]
        events=closure_events(reduce_visual(raw,[[0,1]]))
        self.assertEqual(sum(e['type']=='left_wink_candidate' for e in events),1)
        self.assertFalse(any(e['type']=='blink_candidate' for e in events))

    def test_extreme_head_rotation_invalidates_eye_exposure(self):
        tracks=reduce_visual([sample(i/10,yaw=60) for i in range(10)],[[0,1]])
        window=aggregate_windows(tracks,[],[],[[0,1]],1)[0]
        self.assertEqual(window['features']['valid_bilateral_eye_exposure_seconds'],0)
        self.assertIsNone(window['features']['blink_candidate_count'])
        self.assertIsNone(window['features']['bilateral_eye_closed_fraction'])

    def test_missing_video_is_not_zero_blink_rate(self):
        window=aggregate_windows([],[],[],[[0,1]],1)[0]
        self.assertIsNone(window['features']['blink_candidate_count'])
        self.assertIsNone(window['features']['blink_candidate_rate_per_valid_minute'])
        self.assertEqual(set(window['valid_fraction']),set(window['features']))
        self.assertTrue(all(v==0 for v in window['valid_fraction'].values()))

    def test_source_grid_alignment_preserves_partial_reviewed_edges(self):
        rows=aggregate_windows([],[],[],[[.3,10.3]],5)
        self.assertEqual([(r['start'],r['end']) for r in rows],[(.3,5),(5,10),(10,10.3)])
        self.assertTrue(rows[0]['partial_window'])
        self.assertFalse(rows[1]['partial_window'])

    def test_invalid_quality_masks_even_finite_raw_angles_and_posture(self):
        raw=sample(0)
        raw['head_pose_valid']=False
        raw['shoulders_valid']=False
        track=reduce_visual([raw],[[0,.1]])[0]
        self.assertIsNone(track['features']['head_pitch_deg'])
        self.assertIsNone(track['features']['shoulder_tilt_deg'])
        self.assertIsNone(track['features']['head_relative_shoulder_x'])

    def test_head_excursion_return_and_nod_candidate(self):
        raw=[sample(i/10,pitch=20 if 25<=i<=29 else 0) for i in range(40)]
        events=build_events(reduce_visual(raw,[[0,4]]),[])
        self.assertTrue(any(e['type']=='head_excursion_candidate' and e.get('returned') for e in events))
        self.assertTrue(any(e['type']=='head_return_candidate' for e in events))
        self.assertTrue(any(e['type']=='nod_candidate' for e in events))

    def test_head_cycle_cannot_bridge_invalid_measurement(self):
        raw=[sample(i/10,pitch=20 if 25<=i<=29 else 0,valid=i!=28) for i in range(40)]
        events=build_events(reduce_visual(raw,[[0,4]]),[])
        self.assertFalse(any(e['type']=='nod_candidate' for e in events))

    def test_hand_motion_normalization_acceleration_and_gap_reset(self):
        raw=[sample(i/10,hand_x=300+i*2) for i in range(5)]
        tracks=reduce_visual(raw,[[0,.5]])
        hands=[r['hands'][0] for r in tracks]
        self.assertEqual(len({h['track_id'] for h in hands}),1)
        self.assertIsNone(hands[0]['speed'])
        self.assertAlmostEqual(hands[1]['speed'],.1)
        self.assertAlmostEqual(hands[2]['acceleration'],0,places=8)
        self.assertEqual(hands[1]['scale_basis'],'shoulder_width')
        raw=[sample(0,hand_x=300),sample(.2,hand_x=304)]
        hands=[r['hands'][0] for r in reduce_visual(raw,[[0,.3]])]
        self.assertNotEqual(hands[0]['track_id'],hands[1]['track_id'])
        self.assertIsNone(hands[1]['speed'])

    def test_duplicate_handedness_does_not_forge_consistent_tracks(self):
        raw=sample(0,hand_x=300)
        raw['hand_landmarks']*=2
        raw['handedness']*=2
        hands=reduce_visual([raw],[[0,.1]])[0]['hands']
        self.assertTrue(all(not h['valid'] and h['track_id'] is None for h in hands))

    def test_static_hand_at_chin_is_only_a_projected_support_candidate(self):
        rows=reduce_visual([sample(i/10,hand_x=320) for i in range(12)],[[0,1.2]])
        events=build_events(rows,[])
        support=[e for e in events if e['type']=='left_chin_support_projected_candidate']
        self.assertEqual(len(support),1)
        self.assertTrue(support[0]['candidate'])
        self.assertGreaterEqual(support[0]['duration_seconds'],.75)
        self.assertFalse(any('confirmed' in e['type'] for e in events))

    def test_image_scale_fallback_never_mixes_shoulder_speed_units(self):
        raw=[sample(i/10,hand_x=300+i*2) for i in range(3)]
        for r in raw: r['shoulders_valid']=False
        rows=reduce_visual(raw,[[0,.3]])
        self.assertAlmostEqual(rows[1]['hands'][0]['speed'],.025)
        self.assertEqual(rows[1]['hands'][0]['scale_basis'],'image_diagonal')
        self.assertIsNone(rows[1]['features']['left_hand_speed_shoulder_widths_s'])
        self.assertAlmostEqual(rows[1]['features']['left_hand_speed_image_diagonals_s'],.025)

    def test_full_derivation_writes_inspectable_tracks_events_and_windows(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            raw=root/'visual.jsonl.gz'
            write_jsonl(raw,[sample(i/10,left=i in (4,5),right=i in (4,5)) for i in range(10)])
            result=derive_visual({'status':'complete','samples_file':str(raw)},{'status':'unavailable'},root/'output',[[0,1]],window_seconds=1)
            self.assertEqual(result['status'],'complete',result)
            self.assertTrue(any(e['type']=='blink_candidate' for e in read_jsonl(result['events_file'])))
            self.assertEqual(len(list(read_jsonl(result['windows_file']))),1)
            self.assertEqual(len(list(read_jsonl(result['tracks_file']))),10)
            window=list(read_jsonl(result['windows_file']))[0]
            self.assertEqual(set(window['valid_fraction']),set(window['features']))
            for key,value in window['features'].items():
                if value is not None:self.assertGreater(window['valid_fraction'][key],0)
                else:self.assertIn(key,window['missing_reasons'])

    def test_gaze_excursion_shift_and_return_use_real_angle_trajectory_without_gaze_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);source=root/'gaze.jsonl.gz'
            gaze=[{'t':i/10,'end':(i+1)/10,'face_valid':True,'prediction_valid':True,
                   'gaze_yaw_deg':20 if 25<=i<=29 else 0,'gaze_pitch_deg':0} for i in range(40)]
            write_jsonl(source,gaze)
            result=derive_visual({}, {'status':'ok','samples_file':str(source)},root/'out',[[0,4]],window_seconds=1)
            events=list(read_jsonl(result['events_file']))
            self.assertTrue(any(e['type']=='gaze_excursion_candidate' and e.get('returned') for e in events))
            self.assertTrue(any(e['type']=='gaze_return_candidate' for e in events))
            self.assertTrue(any(e['type']=='coarse_gaze_shift_candidate' for e in events))
            tracks=list(read_jsonl(result['gaze_tracks_file']))
            self.assertAlmostEqual(tracks[25]['features']['gaze_angular_speed_deg_s'],200)
            self.assertIsNone(list(read_jsonl(result['windows_file']))[0]['features']['blink_candidate_count'])


if __name__=='__main__': unittest.main()
