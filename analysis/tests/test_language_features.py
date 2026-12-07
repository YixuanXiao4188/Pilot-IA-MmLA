from pathlib import Path
import tempfile
import unittest

from pilot_features.common import read_jsonl,write_jsonl
from pilot_features.language_features import derive_language


class LanguageFeatureTests(unittest.TestCase):
    def setUp(self):
        self.temporary=tempfile.TemporaryDirectory();self.addCleanup(self.temporary.cleanup)
        self.root=Path(self.temporary.name)

    def derive(self,words,*,regions=None,speech=None,asr_status="complete",vad_status="complete"):
        path=self.root/"words.jsonl.gz";write_jsonl(path,words)
        result=derive_language({"words_file":str(path),"asr_status":asr_status,"vad_status":vad_status,
                                "valid_intervals":[[0,10]],"speech_intervals":speech if speech is not None else [[0,10]]},
                               self.root/"derived",regions or [[0,5]])
        return result,list(read_jsonl(result["windows_file"])),list(read_jsonl(result["events_file"])),list(read_jsonl(result["tracks_file"]))

    def test_filler_duration_silence_repeat_cues_and_content_onset_are_candidates(self):
        text=["um","I","think","I","think","Cluely","suggested","25","maybe","I","don't","know"]
        times=[(.6,.8),(1,1.1),(1.2,1.4),(1.5,1.6),(1.7,1.9),(2,2.3),(2.4,2.7),(2.8,3),(3.1,3.2),(3.3,3.4),(3.5,3.6),(3.7,3.8)]
        words=[{"start":a,"end":b,"word":" "+word,"probability":.9} for word,(a,b) in zip(text,times)]
        result,rows,events,tracks=self.derive(words,speech=[[.5,4]])
        self.assertEqual(result["status"],"complete",result["warnings"])
        filler=next(event for event in events if event["type"]=="filled_pause_candidate")
        self.assertAlmostEqual(filler["aligned_duration_s"],.2)
        self.assertAlmostEqual(filler["preceding_silence_s"],.5)
        self.assertEqual(filler["status"],"computed_candidate")
        self.assertTrue(any(event["type"]=="repeated_ngram_candidate" and event["ngram_tokens"]==2 for event in events))
        self.assertTrue(any(event["type"]=="source_admission_cue" for event in events))
        self.assertTrue(any(event["type"]=="nonanswer_cue" for event in events))
        onset=next(event for event in events if event["type"]=="heuristic_first_content_token")
        self.assertEqual(onset["start"],2)
        self.assertEqual(next(token for token in tracks if token["token"]=="25")["word"]," 25")
        self.assertAlmostEqual(rows[0]["features"]["recognized_tokens_per_elapsed_minute"],144)

    def test_cues_and_repeats_do_not_cross_touching_regions(self):
        words=[{"start":4.7,"end":4.8,"word":" I"},{"start":5.1,"end":5.2,"word":" think"},
               {"start":5.3,"end":5.4,"word":" I"}]
        result,rows,events,_=self.derive(words,regions=[[0,5],[5,10]])
        self.assertEqual(result["status"],"complete")
        self.assertFalse(any(event["type"]=="hedge_cue" for event in events))
        self.assertFalse(any(event["type"]=="immediate_repeat_candidate" for event in events))
        self.assertEqual(len(rows),2)

    def test_missing_asr_never_becomes_zero_event_rate(self):
        result,rows,events,tracks=self.derive([],asr_status="insufficient_speech")
        self.assertEqual(result["status"],"unavailable")
        self.assertEqual(rows,[]);self.assertEqual(events,[]);self.assertEqual(tracks,[])

    def test_partly_untimed_draft_preserves_positive_candidates_but_not_normalized_absence(self):
        words=[{"start":1,"end":1.3,"word":" um"}]
        result,rows,events,_=self.derive(words,asr_status="complete_with_untimed_words")
        self.assertEqual(result["status"],"partial")
        self.assertTrue(any(event["type"]=="filled_pause_candidate" for event in events))
        self.assertTrue(all(value is None for value in rows[0]["features"].values()))

    def test_vad_failure_leaves_speech_rate_unknown_but_raw_draft_cues_available(self):
        result,rows,events,_=self.derive([{"start":1,"end":1.2,"word":" maybe"}],vad_status="unavailable")
        self.assertEqual(result["status"],"partial")
        self.assertIsNone(rows[0]["features"]["recognized_tokens_per_detected_speech_minute"])
        self.assertIsNotNone(rows[0]["features"]["hedge_cue_rate_per_minute"])

    def test_lexical_diversity_and_mattr_are_defined_only_with_opportunity(self):
        words=[{"start":.1+i*.2,"end":.2+i*.2,"word":" "+("yes" if i%2 else "no")} for i in range(20)]
        _,rows,_,_=self.derive(words)
        self.assertAlmostEqual(rows[0]["features"]["type_token_ratio"],.1)
        self.assertAlmostEqual(rows[0]["features"]["moving_average_type_token_ratio20"],.1)
        self.assertEqual(rows[0]["features"]["hapax_token_fraction"],0)
        _,rows,_,_=self.derive(words[:4])
        self.assertIsNone(rows[0]["features"]["moving_average_type_token_ratio20"])

    def test_word_crossing_source_region_boundary_is_not_silently_assigned(self):
        result,rows,_,_=self.derive([{"start":4.9,"end":5.1,"word":" maybe"}],regions=[[0,5],[5,10]])
        self.assertEqual(result["status"],"partial")
        self.assertEqual(result["metadata"]["boundary_ambiguous_word_count"],1)
        self.assertIsNone(rows[0]["features"]["hedge_cue_rate_per_minute"])


if __name__=="__main__":unittest.main()
