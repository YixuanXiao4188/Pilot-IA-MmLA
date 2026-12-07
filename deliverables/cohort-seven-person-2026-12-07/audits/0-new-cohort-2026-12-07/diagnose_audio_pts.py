#!/usr/bin/env python3
"""Inspect AAC/frame and resampled spans; no repair, ASR, VAD or media rewrite."""
from datetime import datetime, timezone
from fractions import Fraction
import gzip
import hashlib
import json
from pathlib import Path
import time
import av
import numpy as np
from pilot_features.exports import ExportSource

BASE=Path(__file__).resolve().parent
ARCHIVE=Path('/Users/yixuanxiao/Downloads/InterviewPilot-P01-A7466238-72DA-4E98-80C7-80AE13A8A9FC.zip')
RELATIVE='recordings/interview-B480614D-2852-430A-89F9-89CD0E0B1525.mov'


def main():
    tick=time.monotonic();started=datetime.now(timezone.utc).isoformat()
    native=[];resampled=[];overlaps=[];errors=[];previous_end=None;previous_data=None
    before=(ARCHIVE.stat().st_size,ARCHIVE.stat().st_mtime_ns)
    with ExportSource(ARCHIVE) as source:
        with source.media_path(RELATIVE,BASE/'.pts-diagnosis-cache') as media:
            with av.open(str(media)) as container:
                origin=Fraction(container.start_time or 0,av.time_base)
                stream=container.streams.audio[0];resampler=av.AudioResampler(format='fltp',layout='mono',rate=16000)
                def consume(out,index):
                    nonlocal previous_end,previous_data
                    t=Fraction(out.pts)*out.time_base-origin;data=out.to_ndarray().reshape(-1).astype(np.float32);start=round(float(t)*16000)
                    if start<0:data=data[-start:];start=0
                    row={'resampled_index':len(resampled),'emitted_from_input_frame':index,'pts':out.pts,'time_base':str(out.time_base),
                         'source_t':float(t),'sample_rate':out.sample_rate,'samples':len(data),'start_sample_index':start,'end_sample_index':start+len(data)}
                    if previous_end is not None:
                        row['delta_from_previous_end_samples']=start-previous_end
                        if start<previous_end-1:
                            count=previous_end-start;event={'current':dict(row),'previous':dict(resampled[-1]),'overlap_samples_16k':count,
                                                          'overlap_source_interval':[start/16000,previous_end/16000]}
                            if previous_data is not None and count<=len(previous_data) and count<=len(data):
                                a=previous_data[-count:];b=data[:count];event.update(overlap_samples_equal=bool(np.array_equal(a,b)),overlap_mean_absolute_amplitude_difference=float(np.mean(np.abs(a-b))))
                            overlaps.append(event);print(json.dumps({'resampled_overlap':event}),flush=True)
                    resampled.append(row);previous_end=start+len(data);previous_data=data
                for index,frame in enumerate(container.decode(stream)):
                    t=Fraction(frame.pts)*frame.time_base-origin
                    row={'input_frame_index':index,'pts':frame.pts,'dts':frame.dts,'time_base':str(frame.time_base),'source_t':float(t),
                         'samples':frame.samples,'sample_rate':frame.sample_rate,'source_end':float(t+Fraction(frame.samples,frame.sample_rate))}
                    if native:row['delta_from_previous_end_samples_native']=float((t-Fraction(native[-1]['source_end_fraction']))*frame.sample_rate)
                    row['source_end_fraction']=str(t+Fraction(frame.samples,frame.sample_rate));native.append(row)
                    try:
                        for out in resampler.resample(frame):consume(out,index)
                    except Exception as exc:errors.append({'input_frame_index':index,'error':type(exc).__name__+':'+str(exc)})
                try:
                    for out in resampler.resample(None):consume(out,'flush')
                except Exception as exc:errors.append({'input_frame_index':'flush','error':type(exc).__name__+':'+str(exc)})
    for event in overlaps:
        i=event['current']['resampled_index'];event['resampled_neighborhood']=resampled[max(0,i-2):i+3]
        j=event['current']['emitted_from_input_frame']
        if isinstance(j,int):event['native_neighborhood']=native[max(0,j-2):j+3]
    paths={}
    for kind,rows in [('native',native),('resampled',resampled)]:
        p=BASE/f'P01-B480614D-audio-{kind}-pts.jsonl.gz'
        with gzip.open(p,'wt') as f:
            for row in rows:f.write(json.dumps(row)+'\n')
        paths[kind]={'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
    output={'status':'diagnosis_complete_no_repair','started_utc':started,'completed_utc':datetime.now(timezone.utc).isoformat(),'elapsed_seconds':time.monotonic()-tick,
            'source_relative_file':RELATIVE,'source_sha256':'f9de768c55008be3a9c16483044c6e2c62b2b6cc70700a7ab8731ed90c8b2ad2',
            'archive_size_mtime_unchanged':before==(ARCHIVE.stat().st_size,ARCHIVE.stat().st_mtime_ns),
            'native_frame_count':len(native),'native_nonpositive_start_deltas':sum(b['source_t']<=a['source_t'] for a,b in zip(native,native[1:])),
            'native_overlapping_span_count':sum(r.get('delta_from_previous_end_samples_native',0)<-1 for r in native),
            'resampled_frame_count':len(resampled),'resampled_overlap_count':len(overlaps),'overlaps':overlaps,'resampling_errors':errors,'metadata_files':paths,
            'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'limitations':['Original source bytes, receipt flags and data were not modified.','No ASR/VAD/NN or corrected waveform was produced.','Monotonic frame starts do not establish nonoverlapping sample exposure.']}
    (BASE/'P01-B480614D-audio-pts-diagnosis.json').write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps({k:output[k] for k in ['status','elapsed_seconds','native_frame_count','native_nonpositive_start_deltas','native_overlapping_span_count','resampled_frame_count','resampled_overlap_count','resampling_errors']},indent=2),flush=True)


if __name__=='__main__':main()
