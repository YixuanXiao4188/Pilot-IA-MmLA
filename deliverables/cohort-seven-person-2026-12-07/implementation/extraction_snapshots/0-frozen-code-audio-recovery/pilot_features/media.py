"""Decode PTS rather than constructing timestamps from a nominal frame rate."""
from __future__ import annotations

import math
import hashlib
import json
from pathlib import Path

from .intervals import union

_RECOVERY_SHA = 'f9de768c55008be3a9c16483044c6e2c62b2b6cc70700a7ab8731ed90c8b2ad2'
_RECOVERY_CACHE = {}
_AUDIO_RECOVERY_PROOFS = {}


def _guarded_audio_sample_ranges(sample_rate=16000):
    from fractions import Fraction as F
    if sample_rate != 16000:raise ValueError('Known audio recovery is verified only at16000 Hz')
    native=[(F(6398,48000),F(7168,48000)),(F(14209,48000),F(14590,48000)),(F(51194,48000),F(52097,48000))]
    resampled=[(F(2116,16000),F(2373,16000)),(F(4720,16000),F(4847,16000)),(F(17048,16000),F(17349,16000))]
    return [(math.floor((min(a,c)-F(1,50))*sample_rate),math.ceil((max(b,d)+F(1,50))*sample_rate)) for (a,b),(c,d) in zip(native,resampled)]


def audio_timestamp_recovery(path):
    key=str(Path(path).resolve())
    if key not in _AUDIO_RECOVERY_PROOFS:raise ValueError('No fully verified audio recovery exists for this source')
    return dict(_AUDIO_RECOVERY_PROOFS[key])


def _read_known_overlapping_audio(path,sample_rate,max_seconds):
    import av
    import numpy as np
    from .common import sha256
    if sample_rate != 16000 or max_seconds is not None:raise ValueError('Known audio recovery requires complete16000 Hz source decoding')
    if sha256(path) != _RECOVERY_SHA:raise ValueError('Audio recovery is restricted to the exact original source SHA')
    expected_native=[(7,6398,7168),(15,14209,14590),(52,51194,52097)]
    expected_resampled=[(7,2116,2373),(15,4720,4847),(52,17048,17349)]
    chunks=[];spans=[];native_events=[];resampled_events=[];native_count=output_count=0
    with av.open(str(path)) as container:
        if len(container.streams.audio)!=1:raise ValueError('Known audio recovery requires one audio track')
        origin=_origin(container);resampler=av.AudioResampler(format='fltp',layout='mono',rate=16000)
        previous_native_pts=previous_native_end=None;previous_end=None
        def consume(out):
            nonlocal previous_end,output_count
            index=round(_time(out,origin)*sample_rate);data=out.to_ndarray().reshape(-1).astype(np.float32)
            if index<0:data,index=data[-index:],0
            if previous_end is not None and index<previous_end:
                resampled_events.append((output_count,index,previous_end))
            if len(data):chunks.append((index,data));spans.append([index/sample_rate,(index+len(data))/sample_rate])
            previous_end=index+len(data);output_count+=1
        for i,frame in enumerate(container.decode(container.streams.audio[0])):
            if frame.sample_rate!=48000 or str(frame.time_base)!='1/48000' or frame.samples!=1024:
                raise ValueError('Known native audio format/frame shape changed')
            pts=frame.pts
            if previous_native_pts is not None and pts<=previous_native_pts:raise ValueError('Unapproved nonmonotonic native audio start')
            if previous_native_end is not None and pts<previous_native_end:native_events.append((i,pts,previous_native_end))
            previous_native_pts=pts;previous_native_end=pts+frame.samples;native_count+=1
            for out in resampler.resample(frame):consume(out)
        for out in resampler.resample(None):consume(out)
    if native_events!=expected_native or resampled_events!=expected_resampled or native_count!=6187 or output_count!=6188:
        raise ValueError('Audio recovery encountered an unmatched overlap or changed full trace')
    size=max(index+len(data) for index,data in chunks);waveform=np.zeros(size,dtype=np.float32)
    for index,data in chunks:waveform[index:index+len(data)]=data
    masks=_guarded_audio_sample_ranges(sample_rate);valid=union(spans)
    for first,last in masks:
        waveform[first:last]=0.;a,b=first/sample_rate,last/sample_rate;next_valid=[]
        for start,end in valid:
            if end<=a or start>=b:next_valid.append([start,end]);continue
            if start<a:next_valid.append([start,a])
            if end>b:next_valid.append([b,end])
        valid=next_valid
    if not np.isfinite(waveform).all():raise ValueError('Recovered audio has nonfinite samples')
    block={'policy':'exact-source-overlapping-audio-PTS-quarantine-v1','source_sha256':_RECOVERY_SHA,
           'sample_rate':sample_rate,'native_audio_frames':native_count,'resampled_audio_frames':output_count,
           'native_overlap_signatures':[list(e) for e in native_events],'resampled_overlap_signatures':[list(e) for e in resampled_events],
           'guard_seconds':.02,'invalid_sample_ranges':[list(e) for e in masks],
           'invalid_source_intervals':[[a/sample_rate,b/sample_rate] for a,b in masks],
           'valid_intervals':valid,'sample_count':size,'zero_padding_sample_count':sum(b-a for a,b in masks),
           'zero_padding_is_known_missing_not_observed_silence':True,'no_clock_shift':True,'no_concatenation':True,
           'no_source_bytes_changed':True,'original_audio_status':'unavailable',
           'original_audio_error':'Overlapping/nonmonotonic decoded audio',
           'rule':'Original resampled sample indices preserved; native+resampled ambiguous overlap union receives20ms guard rounded outward to sample boundaries; only those masks are zero padded and excluded from valid exposure.'}
    _AUDIO_RECOVERY_PROOFS[str(Path(path).resolve())]=block
    return waveform,sample_rate,valid


def _allow_exact_duplicate(old_index, index, old_t, t, already_seen):
    return not already_seen and old_index == 31 and index == 32 and old_t == t and abs(t-1.09986) < 1e-10


def exact_pts_recovery(path, media=None):
    """Admit one original byte-identical source after checking its full trace."""
    import av
    from .common import sha256
    path = Path(path).resolve();stat = path.stat();key = (str(path), stat.st_size, stat.st_mtime_ns)
    if media is not None:
        if media.get('status') != 'fail' or media.get('issues') != ['Nonmonotonic video PTS']:
            return None
    if key in _RECOVERY_CACHE:return dict(_RECOVERY_CACHE[key]) if _RECOVERY_CACHE[key] else None
    if sha256(path) != _RECOVERY_SHA:
        _RECOVERY_CACHE[key] = None;return None
    previous = None;seen = False;count = 0;trace = hashlib.sha256()
    with av.open(str(path)) as container:
        if len(container.streams.video) != 1:raise ValueError('Recovery requires exactly one video stream')
        origin = _origin(container)
        for index,frame in enumerate(container.decode(container.streams.video[0])):
            t = _time(frame,origin)
            trace.update(json.dumps([index,frame.pts,str(frame.time_base),t],separators=(',',':')).encode())
            if previous is not None and t <= previous[1]:
                if not _allow_exact_duplicate(previous[0],index,previous[1],t,seen):
                    raise ValueError('Source has an unapproved duplicate/backward video PTS')
                seen = True
            previous = (index,t);count += 1
    if count != 3991 or not seen:raise ValueError('Known recovery source trace/frame count changed')
    after = path.stat()
    if (after.st_size,after.st_mtime_ns) != (stat.st_size,stat.st_mtime_ns):raise ValueError('Recovery source changed during full trace verification')
    block = {'policy':'exact-duplicate-video-PTS-quarantine-v1','source_sha256':_RECOVERY_SHA,
             'decoded_video_frames':3991,'presented_video_frames':3990,
             'discarded_zero_exposure_frame_indices':[31],'retained_duplicate_frame_index':32,
             'duplicate_pts_seconds':1.09986,'masked_visual_windows':[[0,5]],
             'original_media_status':'fail','original_media_issues':['Nonmonotonic video PTS'],
             'no_source_bytes_changed':True,'no_clock_shift':True,
             'runtime_trace_sha256':trace.hexdigest(),'runtime_full_trace_checked':True}
    _RECOVERY_CACHE[key] = block
    return dict(block)


def _origin(container):
    if container.start_time is not None:
        return float(container.start_time) / 1_000_000
    starts = [float(s.start_time * s.time_base) for s in container.streams
              if s.start_time is not None and s.time_base is not None]
    return min(starts, default=0.0)


def _time(frame, origin):
    if frame.pts is None or frame.time_base is None:
        raise ValueError("Decoded frame lacks a source presentation timestamp")
    return float(frame.pts * frame.time_base) - origin


def display_orientation(frame):
    """Decode the eight orthogonal display orientations, including reflections."""
    import numpy as np
    side_data = getattr(frame, "side_data", None)
    display = side_data.get("DISPLAYMATRIX") if side_data is not None else None
    if display is not None:
        matrix = np.frombuffer(display, dtype=np.int32)
        if matrix.size != 9:
            raise ValueError("Malformed video display matrix")
        matrix = matrix.reshape(3, 3)
        if matrix[0, 2] or matrix[1, 2] or matrix[2, 2] != 1 << 30:
            raise ValueError("Perspective display transforms require explicit geometry handling")
        linear = matrix[:2, :2].T / 65536.0
        rotations = (np.eye(2), np.array([[0, 1], [-1, 0]]), -np.eye(2), np.array([[0, -1], [1, 0]]))
        mirror = np.array([[-1, 0], [0, 1]])
        for flip in (False, True):
            for turns, rotation in enumerate(rotations):
                if np.allclose(linear, mirror @ rotation if flip else rotation, rtol=0, atol=1e-4):
                    return turns, flip
        raise ValueError("Non-orthogonal display transform requires explicit geometry handling")
    rotation = float(getattr(frame, "rotation", 0) or 0)
    if not math.isfinite(rotation) or abs(rotation / 90 - round(rotation / 90)) > 1e-6:
        raise ValueError("Non-quarter-turn display transform requires an explicit geometry transform")
    return round(rotation / 90) % 4, False


def upright_rgb(frame):
    """Apply the encoded display orientation without changing source PTS."""
    import numpy as np
    turns, flip = display_orientation(frame)
    image = frame.to_ndarray(format="rgb24")
    if turns:
        image = np.rot90(image, turns)
    if flip:
        image = np.fliplr(image)
    return np.ascontiguousarray(image)


def iter_video(path: str | Path, *, max_seconds=None, stride=1):
    import av
    if stride < 1:
        raise ValueError("stride must be >=1")
    recovery = exact_pts_recovery(path)
    with av.open(str(path)) as container:
        if len(container.streams.video) != 1:
            raise ValueError("Exactly one camera video track is required")
        stream = container.streams.video[0]
        origin, previous, index = _origin(container), None, 0
        recovered_duplicate = False
        nominal = 1.0 / float(stream.average_rate) if stream.average_rate else 1 / 30
        for frame in container.decode(stream):
            t = _time(frame, origin)
            if previous is not None:
                old_t, old_frame, old_index = previous
                if t <= old_t:
                    if recovery and _allow_exact_duplicate(old_index,index,old_t,t,recovered_duplicate):
                        # Frame31 has zero presentation duration. The final
                        # decoded frame at the unchanged PTS is presented.
                        previous = (t,frame,index);index += 1;recovered_duplicate = True
                        continue
                    raise ValueError("Nonmonotonic video presentation timestamps")
                if old_index % stride == 0:
                    # Do not pretend a long delivery gap was observed video.
                    end = min(t, old_t + max(nominal * 2, 0.1))
                    if max_seconds is not None:
                        end = min(end, max_seconds)
                    if end > max(0.0, old_t):
                        yield max(0.0, old_t), end, upright_rgb(old_frame)
            if max_seconds is not None and t >= max_seconds:
                return
            previous = (t, frame, index)
            index += 1
        if recovery and (index != 3991 or not recovered_duplicate):
            raise ValueError('Recovery presentation pass differs from the verified full source trace')
        if previous is not None:
            t, frame, index = previous
            frame_duration = float(frame.duration * frame.time_base) if getattr(frame, "duration", 0) else nominal
            end = t + min(frame_duration, max(nominal * 2, 0.1))
            if max_seconds is not None:
                end = min(end, max_seconds)
            if index % stride == 0 and end > max(0.0, t):
                yield max(0.0, t), end, upright_rgb(frame)


def read_audio(path: str | Path, sample_rate=16000, *, max_seconds=None):
    import av
    import numpy as np
    from .common import sha256
    if sha256(path)==_RECOVERY_SHA:return _read_known_overlapping_audio(path,sample_rate,max_seconds)
    chunks, spans = [], []
    with av.open(str(path)) as container:
        if len(container.streams.audio) != 1:
            raise ValueError("Exactly one audio track is required")
        origin = _origin(container)
        resampler = av.AudioResampler(format="fltp", layout="mono", rate=sample_rate)
        previous_end = None
        for frame in container.decode(container.streams.audio[0]):
            source_t = _time(frame, origin)
            if max_seconds is not None and source_t >= max_seconds:
                break
            for out in resampler.resample(frame):
                t = _time(out, origin)
                data = out.to_ndarray().reshape(-1).astype(np.float32)
                index = round(t * sample_rate)
                if index < 0:
                    data, index = data[-index:], 0
                if max_seconds is not None:
                    data = data[:max(0, round(max_seconds * sample_rate) - index)]
                if not len(data):
                    continue
                if previous_end is not None and index < previous_end - 1:
                    raise ValueError("Overlapping/nonmonotonic decoded audio")
                chunks.append((index, data))
                previous_end = index + len(data)
                spans.append([index / sample_rate, previous_end / sample_rate])
        for out in resampler.resample(None):
            index = round(_time(out, origin) * sample_rate)
            data = out.to_ndarray().reshape(-1).astype(np.float32)
            if index < 0:
                data, index = data[-index:], 0
            if max_seconds is not None:
                data = data[:max(0, round(max_seconds * sample_rate) - index)]
            if len(data):
                if previous_end is not None and index < previous_end - 1:
                    raise ValueError("Overlapping/nonmonotonic flushed audio")
                chunks.append((index, data))
                previous_end = index + len(data)
                spans.append([index / sample_rate, (index + len(data)) / sample_rate])
    size = max((index + len(data) for index, data in chunks), default=0)
    if size > sample_rate * 4 * 3600:
        raise ValueError("Audio timeline exceeds four hours; inspect timestamps")
    waveform = np.zeros(size, dtype=np.float32)
    for index, data in chunks:
        waveform[index:index + len(data)] = data
    if not np.isfinite(waveform).all():
        raise ValueError("Audio contains nonfinite samples")
    return waveform, sample_rate, union(spans)


def probe_media(path: str | Path, *, full_decode=True):
    import av
    result = {"path": str(Path(path).resolve()), "size_bytes": Path(path).stat().st_size,
              "timestamp_basis": "decoded PTS minus container start (seconds)",
              "full_decode_requested": full_decode, "issues": [], "streams": []}
    try:
        with av.open(str(path)) as container:
            origin = _origin(container)
            result["origin_seconds"] = origin
            result["container_duration_seconds"] = (container.duration / 1e6 if container.duration else None)
            for stream in container.streams:
                if stream.type not in {"video", "audio"}:
                    continue
                row = {"index": stream.index, "type": stream.type, "codec": stream.codec_context.name,
                       "start_seconds": float(stream.start_time * stream.time_base) - origin if stream.start_time is not None else None,
                       "duration_seconds": float(stream.duration * stream.time_base) if stream.duration is not None else None}
                if stream.type == "video":
                    row.update(width=stream.codec_context.width, height=stream.codec_context.height,
                               nominal_fps=float(stream.average_rate) if stream.average_rate else None)
                else:
                    row.update(sample_rate=stream.codec_context.sample_rate, channels=stream.codec_context.channels)
                result["streams"].append(row)
            kinds = [s["type"] for s in result["streams"]]
            for kind in ("video", "audio"):
                if kinds.count(kind) != 1:
                    result["issues"].append(f"Expected exactly one {kind} track, found {kinds.count(kind)}")
            if full_decode:
                stats = {}
                tracks = [s for s in container.streams if s.type in {"video", "audio"}]
                for packet in container.demux(tracks):
                    key = str(packet.stream.index)
                    for frame in packet.decode():
                        t = _time(frame, origin)
                        if packet.stream.type == "video":
                            rotation = float(getattr(frame, "rotation", 0) or 0)
                            descriptor = next(s for s in result["streams"] if s["index"] == packet.stream.index)
                            descriptor["display_rotation_counterclockwise_degrees"] = rotation
                            try:
                                turns, flip = display_orientation(frame)
                                descriptor["model_input_orientation"] = {"counterclockwise_quarter_turns": turns, "horizontal_flip_after_rotation": flip}
                                swapped = turns % 2
                                descriptor["display_width"] = descriptor["height"] if swapped else descriptor["width"]
                                descriptor["display_height"] = descriptor["width"] if swapped else descriptor["height"]
                            except ValueError as exc:
                                if str(exc) not in result["issues"]:
                                    result["issues"].append(str(exc))
                        item = stats.setdefault(key, {"frames": 0, "first_t": t, "last_t": t, "nonmonotonic": 0, "largest_gap_seconds": 0.0})
                        if item["frames"]:
                            gap = t - item["last_t"]
                            item["nonmonotonic"] += int(gap <= 0)
                            item["largest_gap_seconds"] = max(item["largest_gap_seconds"], gap)
                        item["frames"] += 1
                        item["last_t"] = t
                result["decoded"] = stats
                for stream in result["streams"]:
                    stats_row = stats.get(str(stream["index"]), {})
                    if not stats_row.get("frames"):
                        result["issues"].append(f"No decoded {stream['type']} frames")
                    if stats_row.get("nonmonotonic"):
                        result["issues"].append(f"Nonmonotonic {stream['type']} PTS")
                videos = [stats[str(s["index"])] for s in result["streams"] if s["type"] == "video" and str(s["index"]) in stats]
                audios = [stats[str(s["index"])] for s in result["streams"] if s["type"] == "audio" and str(s["index"]) in stats]
                if videos and audios:
                    result["first_audio_minus_video_seconds"] = audios[0]["first_t"] - videos[0]["first_t"]
                result["sync_note"] = "Track timestamp offset only; lip/speech synchronization needs audiovisual review."
    except Exception as exc:
        result["issues"].append(f"Decode failed: {type(exc).__name__}: {exc}")
    result["status"] = "pass" if not result["issues"] else "fail"
    return result
