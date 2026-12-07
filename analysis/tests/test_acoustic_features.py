import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.io import wavfile

from pilot_features.acoustic_features import derive_acoustics
from pilot_features.common import read_jsonl


class AcousticFeatureTests(unittest.TestCase):
    def setUp(self):
        self.temporary=tempfile.TemporaryDirectory();self.addCleanup(self.temporary.cleanup)
        self.root=Path(self.temporary.name)

    def extract(self,signal,speech=None,valid=None,regions=None,vad_status="complete"):
        sample_rate=16000;seconds=len(signal)/sample_rate
        source=self.root/"sound.wav";wavfile.write(source,sample_rate,np.asarray(signal,dtype=np.float32))
        audio={"status":"complete","vad_status":vad_status,"valid_intervals":valid or [[0,seconds]],
               "speech_intervals":speech if speech is not None else [[0,seconds]]}
        result=derive_acoustics(source,audio,self.root/"derived",regions or [[0,seconds]])
        return result,list(read_jsonl(result["windows_file"])),list(read_jsonl(result["events_file"])),list(read_jsonl(result["tracks_file"]))

    def test_real_periodic_tone_pitch_spectrum_perturbation_and_candidate(self):
        time=np.arange(80000)/16000
        result,rows,events,tracks=self.extract(.2*np.sin(2*np.pi*200*time))
        self.assertEqual(result["status"],"complete",result["warnings"])
        values=rows[0]["features"]
        self.assertAlmostEqual(values["rms_mean"],.2/math.sqrt(2),delta=.002)
        self.assertAlmostEqual(values["spectral_centroid_hz_median"],200,delta=5)
        self.assertLess(abs(values["f0_slope_semitones_per_second"]),.01)
        self.assertLess(values["jitter_local"],.001)
        self.assertLess(values["shimmer_local"],.001)
        self.assertGreater(values["hnr_median_db"],20)
        candidates=[event for event in events if event["type"]=="stable_voicing_prolongation_candidate"]
        self.assertTrue(candidates)
        self.assertEqual(candidates[0]["status"],"computed_candidate")
        self.assertFalse(result["metadata"]["measurement_accuracy_verified"])

    def test_exponential_chirp_has_known_semitone_slope_and_terminal_rise(self):
        time=np.arange(80000)/16000
        phase=2*np.pi*180*5/math.log(2)*(2**(time/5)-1)
        result,rows,events,_=self.extract(.2*np.sin(phase))
        self.assertEqual(result["status"],"complete",result["warnings"])
        self.assertAlmostEqual(rows[0]["features"]["f0_slope_semitones_per_second"],2.4,delta=.08)
        utterance=next(event for event in events if event["type"]=="speech_utterance")
        self.assertGreater(utterance["terminal_f0_slope_semitones_per_second"],2)
        self.assertFalse(any(event["type"]=="stable_voicing_prolongation_candidate" for event in events))

    def test_rms_variation_tracks_known_amplitude_change(self):
        time=np.arange(80000)/16000
        amplitude=np.where(time<2.5,.1,.3)
        _,rows,_,_=self.extract(amplitude*np.sin(2*np.pi*200*time))
        self.assertAlmostEqual(rows[0]["features"]["rms_range"],.2/math.sqrt(2),delta=.003)
        self.assertAlmostEqual(rows[0]["features"]["rms_coefficient_of_variation"],.5,delta=.02)

    def test_silence_never_acquires_voiced_or_spectral_power_features(self):
        _,rows,events,_=self.extract(np.zeros(80000),speech=[])
        self.assertEqual(rows[0]["features"]["rms_mean"],0)
        for name in ("f0_range_semitones","hnr_median_db","jitter_local","shimmer_local","spectral_centroid_hz_median"):
            self.assertIsNone(rows[0]["features"][name],name)
        self.assertFalse(events)

    def test_failed_vad_keeps_speech_only_values_missing(self):
        time=np.arange(80000)/16000
        result,rows,_,_=self.extract(.2*np.sin(2*np.pi*200*time),vad_status="unavailable")
        self.assertEqual(result["status"],"partial")
        self.assertIsNotNone(rows[0]["features"]["rms_mean"])
        self.assertIsNone(rows[0]["features"]["utterance_rate_per_minute"])
        self.assertIsNone(rows[0]["features"]["stable_voicing_candidate_rate_per_minute"])

    def test_invalid_audio_gap_and_touching_response_boundary_do_not_merge_candidates(self):
        time=np.arange(80000)/16000;signal=(.2*np.sin(2*np.pi*200*time)).astype(np.float32)
        valid=[[0,2],[3,5]]
        with patch("pilot_features.media.read_audio",return_value=(signal,16000,valid)):
            result,rows,events,tracks=self.extract(signal,speech=[[0,2],[3,5]])
        self.assertTrue(all(row["end"]<=2+1e-6 or row["t"]>=3-1e-6 for row in tracks))
        candidates=[event for event in events if event["type"]=="stable_voicing_prolongation_candidate"]
        self.assertTrue(all(event["end"]<=2+1e-6 or event["start"]>=3-1e-6 for event in candidates))
        _,_,events,_=self.extract(signal,regions=[[0,2.5],[2.5,5]])
        candidates=[event for event in events if event["type"]=="stable_voicing_prolongation_candidate"]
        self.assertTrue(all(event["end"]<=2.5+1e-6 or event["start"]>=2.5-1e-6 for event in candidates))

    def test_internal_pause_remains_one_event_across_window_edge(self):
        time=np.arange(160000)/16000
        signal=.2*np.sin(2*np.pi*200*time)
        signal[(time>=4.8)&(time<5.4)]=0
        _,_,events,_=self.extract(signal,speech=[[0,4.8],[5.4,10]])
        pauses=[event for event in events if event["type"]=="internal_pause"]
        self.assertEqual(len(pauses),1)
        self.assertAlmostEqual(pauses[0]["duration_s"],.6)

    def test_long_invalid_gap_keeps_raw_voiced_evidence_but_masks_secondary_windows(self):
        time=np.arange(80000)/16000
        signal=(.2*np.sin(2*np.pi*200*time)).astype(np.float32)
        with patch("pilot_features.media.read_audio",return_value=(signal,16000,[[0,.7]])):
            result,rows,events,tracks=self.extract(signal,speech=[[0,.7]])
        self.assertTrue(any(row["f0_hz"] is not None and row["speech_voiced"] for row in tracks))
        self.assertEqual(rows[0]["exposure_seconds"]["source"],.7)
        self.assertGreater(rows[0]["exposure_seconds"]["speech_voiced"],.5)
        for name in ("f0_range_semitones","f0_slope_semitones_per_second","hnr_median_db",
                     "f1_median_hz","f2_median_hz","f3_median_hz","jitter_local","shimmer_local"):
            self.assertIsNone(rows[0]["features"][name],name)
            self.assertEqual(rows[0]["missing_reasons"][name],"less_than_80_percent_valid_audio_source")
        self.assertTrue(any(event["type"]=="speech_utterance" for event in events))


if __name__=="__main__":unittest.main()
