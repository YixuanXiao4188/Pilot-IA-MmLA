import unittest
from pathlib import Path
import tempfile
from pilot_features.common import read_jsonl, write_jsonl
from pilot_features.gestures import classify_hand, summarize_gestures


class GestureRuleTests(unittest.TestCase):
    def test_named_gesture_requires_model_score_and_valid_geometry(self):
        categories=[{'category_name':'Thumb_Up','score':.9}]
        self.assertEqual(classify_hand(categories,True)['gesture'],'Thumb_Up')
        self.assertIsNone(classify_hand(categories,False)['gesture'])
        self.assertFalse(classify_hand(categories,False)['gesture_valid'])

    def test_none_low_confidence_unsupported_and_nonfinite_are_unknown(self):
        for name,score in [('None',.99),('Thumb_Up',.4),('writing',.99),('Open_Palm',float('nan'))]:
            result=classify_hand([{'category_name':name,'score':score}],True)
            self.assertFalse(result['gesture_valid'])
            self.assertIsNone(result['gesture'])

    def test_empty_detection_is_unknown_not_named_none(self):
        result=classify_hand([],False)
        self.assertFalse(result['gesture_valid'])
        self.assertIsNone(result['gesture'])
        self.assertIsNone(result['top_model_label'])

    def test_episode_crossing_source_grid_counted_once_and_gap_splits_tracks(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            rows=[]
            for i in range(20):
                known=8<=i<=12
                hand={'valid':True,'handedness':'right','track_id':'right_1','source_hand_index':0,
                      'gesture':'Thumb_Up' if known else 'Open_Palm','gesture_valid':True,'top_model_score':.9}
                rows.append({'t':i/10,'end':(i+1)/10,'hands':[hand],
                             'gesture_scores':[[{'category_name':hand['gesture'],'score':.9}]]})
            source=root/'raw.jsonl.gz';write_jsonl(source,rows)
            result=summarize_gestures({'status':'complete','samples_file':str(source)},root/'out',[[0,2]],window_seconds=1)
            windows=list(read_jsonl(result['windows_file']))
            self.assertEqual(windows[0]['features']['right_gesture_thumb_up_onset_count'],1)
            self.assertEqual(windows[1]['features']['right_gesture_thumb_up_onset_count'],0)
            self.assertEqual(windows[0]['features']['right_valid_hand_exposure_seconds'],1)
            events=[e for e in read_jsonl(result['events_file']) if e['label']=='Thumb_Up']
            self.assertEqual(len(events),1)
            self.assertAlmostEqual(events[0]['duration_seconds'],.5)

    def test_unknown_classification_is_not_zero_named_class_rate(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);source=root/'raw.jsonl.gz'
            rows=[{'t':i/10,'end':(i+1)/10,
                   'hands':[{'valid':True,'handedness':'left','track_id':'left_1','source_hand_index':0,
                             'gesture':None,'gesture_valid':False,'top_model_score':.4}],
                   'gesture_scores':[[{'category_name':'Thumb_Up','score':.4}]]} for i in range(10)]
            write_jsonl(source,rows)
            result=summarize_gestures({'status':'complete','samples_file':str(source)},root/'out',[[0,1]],window_seconds=1)
            row=list(read_jsonl(result['windows_file']))[0]
            self.assertEqual(row['features']['left_valid_hand_exposure_seconds'],1)
            self.assertEqual(row['features']['left_gesture_unknown_fraction_of_valid_hand'],1)
            self.assertIsNone(row['features']['left_gesture_thumb_up_onset_count'])
            self.assertEqual(set(row['valid_fraction']),set(row['features']))
            self.assertEqual(row['valid_fraction']['left_gesture_thumb_up_onset_count'],0)

    def test_source_grid_alignment_preserves_partial_edges(self):
        with tempfile.TemporaryDirectory() as directory:
            result=summarize_gestures({},Path(directory),[[.3,10.3]])
            rows=list(read_jsonl(result['windows_file']))
            self.assertEqual([(r['start'],r['end']) for r in rows],[(.3,5),(5,10),(10,10.3)])
            self.assertTrue(rows[0]['partial_window'])
            self.assertFalse(rows[1]['partial_window'])

    def test_static_gesture_at_clip_boundaries_has_no_observed_onset_rate(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);source=root/'raw.jsonl.gz'
            rows=[{'t':i/10,'end':(i+1)/10,
                   'hands':[{'valid':True,'handedness':'right','track_id':'right_1','source_hand_index':0,
                             'gesture':'Thumb_Up','gesture_valid':True,'top_model_score':.9}],
                   'gesture_scores':[[{'category_name':'Thumb_Up','score':.9}]]} for i in range(10)]
            write_jsonl(source,rows)
            result=summarize_gestures({'status':'complete','samples_file':str(source)},root/'out',[[0,1]],window_seconds=1)
            window=list(read_jsonl(result['windows_file']))[0]
            f=window['features']
            self.assertEqual(f['right_gesture_thumb_up_observed_segment_count'],1)
            self.assertEqual(f['right_gesture_thumb_up_onset_count'],0)
            self.assertEqual(f['right_gesture_thumb_up_onset_rate_per_valid_minute'],0)
            self.assertEqual(f['right_gesture_thumb_up_left_censored_segment_count'],1)
            self.assertEqual(f['right_gesture_thumb_up_right_censored_segment_count'],1)
            self.assertIsNone(f['right_gesture_thumb_up_complete_episode_duration_mean_seconds'])
            self.assertEqual(set(window['valid_fraction']),set(f))
            for key,value in f.items():
                self.assertGreater(window['valid_fraction'][key],0 if value is not None else -1)
                if value is None:self.assertIn(key,window['missing_reasons'])


if __name__=='__main__': unittest.main()
