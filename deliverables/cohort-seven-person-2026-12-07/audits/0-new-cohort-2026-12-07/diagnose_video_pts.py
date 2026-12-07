#!/usr/bin/env python3
"""One-clip original-source decode diagnosis; never edits source or runs models."""
from collections import Counter
from datetime import datetime, timezone
from fractions import Fraction
import gzip
import hashlib
import json
from pathlib import Path
import time

import av
from pilot_features.exports import ExportSource

BASE = Path(__file__).resolve().parent
ARCHIVE = Path('/Users/yixuanxiao/Downloads/InterviewPilot-P01-A7466238-72DA-4E98-80C7-80AE13A8A9FC.zip')
RELATIVE = 'recordings/interview-B480614D-2852-430A-89F9-89CD0E0B1525.mov'


def hashed_pixels(rgb):
    return hashlib.sha256(memoryview(rgb)).hexdigest()


def main():
    started = datetime.now(timezone.utc).isoformat();tick = time.monotonic()
    rows = [];anomalies = [];shapes = Counter();previous_rgb = None;rgb_count = 0
    before = (ARCHIVE.stat().st_size, ARCHIVE.stat().st_mtime_ns)
    source_audit = BASE.parents[1] / 'results/new-cohort-2026-12-07/P01/audit.json'
    prior = json.loads(source_audit.read_text())
    source_proof = next(x for x in prior['files'] if x['path'] == RELATIVE)
    with ExportSource(ARCHIVE) as source:
        manifest = source.json('manifest.json');declared = manifest['files'][RELATIVE]
        with source.media_path(RELATIVE, BASE / '.pts-diagnosis-cache') as media:
            with av.open(str(media)) as container:
                origin = Fraction(container.start_time or 0, av.time_base)
                stream = container.streams.video[0]
                stream_info = {'index':stream.index, 'codec':stream.codec_context.name,
                    'time_base':str(stream.time_base), 'start_time':stream.start_time, 'duration':stream.duration,
                    'frames_declared':stream.frames, 'average_rate':str(stream.average_rate),
                    'container_duration_seconds':container.duration/av.time_base if container.duration is not None else None,
                    'container_origin_seconds':float(origin)}
                for packet_index, packet in enumerate(container.demux(stream)):
                    packet_record = {'demux_packet_index':packet_index, 'pts':packet.pts,'dts':packet.dts,
                        'duration':packet.duration,'time_base':str(packet.time_base),'size':packet.size,
                        'position':packet.pos,'is_keyframe':packet.is_keyframe}
                    for frame in packet.decode():
                        timestamp = Fraction(frame.pts)*frame.time_base-origin
                        row = {'frame_index_zero_based':len(rows), 'pts':frame.pts,'dts':frame.dts,
                            'duration':getattr(frame,'duration',None),'time_base':str(frame.time_base),
                            'source_t_fraction':str(timestamp),'source_t':float(timestamp),
                            'width':frame.width,'height':frame.height,'key_frame':frame.key_frame,
                            'decoder_emission_packet':packet_record}
                        rgb = frame.to_ndarray(format='rgb24');rgb_count += 1;shapes[str(tuple(rgb.shape))] += 1
                        if rows:
                            delta = timestamp-Fraction(rows[-1]['source_t_fraction'])
                            row['previous_delta_fraction'] = str(delta);row['previous_delta_seconds'] = float(delta)
                            if delta <= 0:
                                event = {'kind':'exact_duplicate_timestamp' if delta == 0 else 'timestamp_reversal',
                                    'delta_fraction':str(delta),'delta_seconds':float(delta),
                                    'previous':dict(rows[-1]),'current':dict(row),
                                    'previous_rgb_sha256':hashed_pixels(previous_rgb),'current_rgb_sha256':hashed_pixels(rgb),
                                    'rgb_pixels_identical':bool((previous_rgb == rgb).all()),
                                    'adjacent_rgb_mean_absolute_difference':float(abs(previous_rgb.astype('float32')-rgb.astype('float32')).mean())}
                                anomalies.append(event)
                                print(json.dumps({'anomaly':event},ensure_ascii=False),flush=True)
                        rows.append(row);previous_rgb = rgb
    for event in anomalies:
        i = event['current']['frame_index_zero_based']
        event['neighborhood'] = rows[max(0,i-3):min(len(rows),i+4)]
    path = BASE / 'P01-B480614D-decoded-video-pts.jsonl.gz'
    with gzip.open(path,'wt',encoding='utf-8') as stream:
        for row in rows:stream.write(json.dumps(row,allow_nan=False)+'\n')
    output = {'status':'diagnosis_complete_source_audit_still_failed','started_utc':started,
        'completed_utc':datetime.now(timezone.utc).isoformat(),'elapsed_seconds':time.monotonic()-tick,
        'source_relative_file':RELATIVE,'participant_uuid_prefix':'P01','source_manifest_declaration':declared,
        'prior_full_file_hash_proof':source_proof,'no_new_media_hash_requested':True,
        'archive_size_mtime_unchanged':before==(ARCHIVE.stat().st_size,ARCHIVE.stat().st_mtime_ns),
        'stream':stream_info,'decoded_video_frames':len(rows),'RGB_conversion_successes':rgb_count,
        'RGB_shapes':dict(shapes),'first_t':rows[0]['source_t'] if rows else None,'last_t':rows[-1]['source_t'] if rows else None,
        'nonpositive_adjacent_deltas':len(anomalies),'anomalies':anomalies,
        'largest_positive_gap_seconds':max((r.get('previous_delta_seconds',0) for r in rows),default=0),
        'raw_metadata_file':str(path),'raw_metadata_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
        'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'versions':{'av':av.__version__},
        'limitations':['Original archive/media and audit status were not edited or repaired.',
            'Decoder-emission packet metadata identifies the packet being decoded when a frame was emitted; with reordering this is not necessarily that display frame\'s originating packet.',
            'RGB conversion/pixel comparison tests physical decodability and duplicate frame content, not facial/event measurement accuracy.',
            'No timestamp interpolation, NN inference, participant identity or cognitive interpretation was performed.']}
    (BASE/'P01-B480614D-pts-diagnosis.json').write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:output[k] for k in ['status','elapsed_seconds','decoded_video_frames','RGB_conversion_successes','nonpositive_adjacent_deltas','largest_positive_gap_seconds']},indent=2),flush=True)


if __name__ == '__main__':main()
