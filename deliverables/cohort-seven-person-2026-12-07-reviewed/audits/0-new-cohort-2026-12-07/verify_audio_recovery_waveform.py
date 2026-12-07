#!/usr/bin/env python3
"""One actual-source waveform control; no ASR/VAD/NN or source mutation."""
from datetime import datetime, timezone
import hashlib,json
from pathlib import Path
import av
import numpy as np
from pilot_features.exports import ExportSource
from pilot_features.media import read_audio

BASE=Path(__file__).resolve().parent
SOURCE=Path('/Users/yixuanxiao/Downloads/InterviewPilot-P01-A7466238-72DA-4E98-80C7-80AE13A8A9FC.zip')
RELATIVE='recordings/interview-B480614D-2852-430A-89F9-89CD0E0B1525.mov'

def main():
    controls=json.loads((BASE/'audio-recovery-controls.json').read_text());proof=controls['proof'];chunks=[]
    with ExportSource(SOURCE) as source:
        with source.media_path(RELATIVE,BASE/'.pts-diagnosis-cache') as path:
            waveform,sr,valid=read_audio(path,16000)
            with av.open(str(path)) as container:
                origin=(container.start_time or 0)/av.time_base;r=av.AudioResampler(format='fltp',layout='mono',rate=16000)
                for frame in container.decode(container.streams.audio[0]):
                    for out in r.resample(frame):chunks.append((round((float(out.pts*out.time_base)-origin)*16000),out.to_ndarray().reshape(-1).astype(np.float32)))
                for out in r.resample(None):chunks.append((round((float(out.pts*out.time_base)-origin)*16000),out.to_ndarray().reshape(-1).astype(np.float32)))
    size=max(a+len(data) for a,data in chunks);original=np.zeros(size,dtype=np.float32)
    for a,data in chunks:original[a:a+len(data)]=data
    masks=proof['invalid_sample_ranges'];zero=all(np.all(waveform[a:b]==0) for a,b in masks)
    excluded=all(not any(max(a/sr,x)<min(b/sr,y) for x,y in valid) for a,b in masks)
    after=np.array_equal(original[32000:],waveform[32000:])
    all_unmasked=np.ones(size,dtype=bool)
    for a,b in masks:all_unmasked[a:b]=False
    remaining=np.array_equal(original[all_unmasked],waveform[all_unmasked])
    checks={'sample_count':len(waveform)==proof['sample_count']==size,'guarded_samples_zero':bool(zero),
            'guarded_samples_excluded_from_valid_exposure':bool(excluded),'valid_intervals_match_source_bound_proof':valid==proof['valid_intervals'],
            'all_samples_after2s_bitwise_unchanged':bool(after),'all_unmasked_samples_bitwise_unchanged':bool(remaining),
            'guarded_sample_count':sum(b-a for a,b in masks)==2656}
    output={'status':'pass' if all(checks.values()) else 'FAIL','created_utc':datetime.now(timezone.utc).isoformat(),
            'source_sha256':proof['source_sha256'],'audio_code_fingerprint':controls['audio_code_fingerprint'],
            'checks':checks,'invalid_sample_ranges':masks,'sample_count':size,'guarded_samples':sum(b-a for a,b in masks),
            'samples_after2s_bitwise_compared':size-32000,'whole_original_chunks_after2s_compared':sum(len(x) for a,x in chunks if a>=32000),
            'first5s_valid_fraction':sum(max(0,min(5,b)-max(0,a)) for a,b in valid)/5,
            'recovered_waveform_sha256':hashlib.sha256(memoryview(waveform)).hexdigest(),
            'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'scope':'Original source decoded/resampled and frozen recovery waveform independently compared; no ASR/VAD/NN, source rewrite or time shift.'}
    (BASE/'audio-recovery-independent-waveform.json').write_text(json.dumps(output,indent=2)+'\n');print(json.dumps(output,indent=2))
    if output['status']!='pass':raise SystemExit(1)

if __name__=='__main__':main()
