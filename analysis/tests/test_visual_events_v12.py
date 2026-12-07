"""Draft-rule controls; load the ignored v1.2 file without production edits."""
import importlib.util
from pathlib import Path
import sys
import unittest

from pilot_features import visual_events as production


DRAFT=Path(__file__).resolve().parents[2]/'.local-data/extraction-audit/397_MMLA-visual-review/visual_events-v1.2.py'
if production.RULE_VERSION=='visual-events-1.2':
    v12=production
else:
    SPEC=importlib.util.spec_from_file_location('pilot_features.visual_events_v12_draft',DRAFT)
    v12=importlib.util.module_from_spec(SPEC)
    sys.modules[SPEC.name]=v12
    SPEC.loader.exec_module(v12)


def tracks(pairs,step=.03333):
    rows=[]
    for i,(left,right) in enumerate(pairs):
        valid=type(left) is bool and type(right) is bool
        rows.append({'t':round(i*step,6),'end':round((i+1)*step,6),'region_id':0,
                     'quality':{'eyes_valid':valid},'states':{
                      'left_eye_closed':left,'right_eye_closed':right,
                      'both_eyes_open':not left and not right if valid else None,
                      'bilateral_closed':left and right if valid else None,
                      'left_wink':left and not right if valid else None,
                      'right_wink':right and not left if valid else None}})
    return rows


OPEN=(False,False)
BOTH=(True,True)
LEFT=(True,False)
RIGHT=(False,True)
MISSING=(None,None)


def blinks(rows):return [e for e in v12.closure_events(rows) if e['type']=='blink_candidate']


class DraftBlinkV12Tests(unittest.TestCase):
    def test_existing_complete_blink_bounds_preserved(self):
        rows=tracks([OPEN]+[BOTH]*4+[OPEN])
        after=blinks(rows)
        self.assertEqual([(e['start'],e['end']) for e in after],[(.03333,.16665)])
        self.assertEqual(after[0]['rule_version'],'visual-events-1.2')

    def test_asynchronous_observed_lids_form_one_complete_episode(self):
        rows=tracks([OPEN,LEFT,BOTH,BOTH,RIGHT,OPEN])
        events=blinks(rows)
        self.assertEqual(len(events),1)
        event=events[0]
        self.assertAlmostEqual(event['start'],.03333)
        self.assertAlmostEqual(event['end'],.16665)
        self.assertAlmostEqual(event['onset_unilateral_seconds'],.03333)
        self.assertAlmostEqual(event['offset_unilateral_seconds'],.03333)
        self.assertFalse(event['boundary_censored'])

    def test_pure_long_wink_is_not_blink(self):
        rows=tracks([OPEN]+[LEFT]*12+[OPEN])
        events=v12.closure_events(rows)
        self.assertFalse(any(e['type']=='blink_candidate' for e in events))
        self.assertEqual(sum(e['type']=='left_wink_candidate' for e in events),1)

    def test_long_unilateral_flank_rejects_blink_even_with_bilateral_core(self):
        rows=tracks([OPEN]+[LEFT]*5+[BOTH]*3+[OPEN])
        events=v12.closure_events(rows)
        self.assertFalse(blinks(rows))
        censored=[e for e in events if e['type']=='censored_bilateral_closed_interval']
        self.assertEqual(len(censored),1)
        self.assertEqual(censored[0]['censor_reason'],'unilateral_transition_exceeds_100ms')

    def test_missing_eye_state_is_never_bridged(self):
        rows=tracks([OPEN,LEFT,BOTH,BOTH,MISSING,BOTH,BOTH,RIGHT,OPEN])
        self.assertFalse(blinks(rows))
        events=v12.closure_events(rows)
        self.assertEqual(sum(e['type']=='censored_bilateral_closed_interval' for e in events),2)

    def test_source_gap_is_never_bridged(self):
        rows=tracks([OPEN,LEFT,BOTH,BOTH,RIGHT,OPEN])
        for row in rows[4:]:row['t']+=1.;row['end']+=1.
        self.assertFalse(blinks(rows))

    def test_region_boundary_is_never_bridged(self):
        rows=tracks([OPEN,LEFT,BOTH,BOTH,RIGHT,OPEN])
        for row in rows[3:]:row['region_id']=1
        self.assertFalse(blinks(rows))

    def test_multiple_bilateral_cores_inside_one_observed_episode_count_once(self):
        rows=tracks([OPEN,LEFT,BOTH,BOTH,LEFT,BOTH,RIGHT,OPEN])
        events=blinks(rows)
        self.assertEqual(len(events),1)
        self.assertEqual(events[0]['bilateral_core_count'],2)
        self.assertEqual(len(events[0]['bilateral_core_intervals']),2)
        self.assertAlmostEqual(events[0]['duration_seconds'],.19998)

    def test_long_internal_unilateral_gap_does_not_merge_cores(self):
        rows=tracks([OPEN]+[BOTH]*3+[LEFT]*4+[BOTH]*3+[OPEN])
        self.assertFalse(blinks(rows))
        self.assertEqual(sum(e['type']=='censored_bilateral_closed_interval' for e in v12.closure_events(rows)),2)

    def test_any_observed_both_open_cell_keeps_distinct_blinks_separate(self):
        rows=tracks([OPEN]+[BOTH]*3+[OPEN]+[BOTH]*3+[OPEN])
        events=blinks(rows)
        self.assertEqual(len(events),2)
        self.assertLess(events[0]['end'],events[1]['start'])

    def test_100ms_transition_boundary_is_explicit(self):
        self.assertEqual(len(blinks(tracks([OPEN]+[LEFT]*4+[BOTH]*3+[RIGHT]*4+[OPEN],step=.025))),1)
        self.assertEqual(len(blinks(tracks([OPEN]+[LEFT]*5+[BOTH]*3+[RIGHT]*4+[OPEN],step=.025))),0)

    def test_alternating_winks_without_bilateral_core_never_become_blink(self):
        self.assertFalse(blinks(tracks([OPEN,LEFT,RIGHT,LEFT,RIGHT,OPEN])))

    def test_clip_boundary_closed_state_stays_censored(self):
        self.assertFalse(blinks(tracks([BOTH,BOTH,BOTH,RIGHT,OPEN])))

    def test_duration_gate_uses_observed_full_episode(self):
        rows=tracks([OPEN]+[LEFT]*3+[BOTH]*22+[RIGHT]*3+[OPEN])
        self.assertFalse(blinks(rows)) # Full episode>.8s despite shorter core.


if __name__=='__main__':unittest.main()
