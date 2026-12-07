"""Extended source-clock acoustic measurements; all levels are uncalibrated.

Pitch/formants/perturbation are estimator outputs, not clinical assessments.
Sustained-voicing candidates do not establish phonetic prolongation or thought.
"""
from __future__ import annotations

import math
from pathlib import Path

from .common import write_json, write_jsonl
from .intervals import duration, intersect, internal_pauses, union, windows

STEP = .01
PITCH_FLOOR = 60.0
PITCH_CEILING = 500.0
FORMANT_CEILING = 5500.0
MIN_VALID = .8
MIN_VOICED = .5
SPECTRAL_FIELDS = ("spectral_centroid_hz", "spectral_bandwidth_hz", "spectral_rolloff85_hz",
                   "spectral_flatness", "spectral_entropy", "zero_crossing_rate")
WINDOW_FEATURES = (
    "rms_mean", "rms_std", "rms_iqr", "rms_range", "rms_coefficient_of_variation",
    "rms_dbfs_range", "f0_range_semitones", "f0_slope_semitones_per_second",
    "hnr_median_db", "f1_median_hz", "f2_median_hz", "f3_median_hz",
    "jitter_local", "shimmer_local", "terminal_f0_slope_median_semitones_per_second",
    "utterance_rate_per_minute", "internal_pause_rate_per_minute", "internal_pause_duration_median_s",
    "stable_voicing_candidate_rate_per_minute", *[f"{key}_median" for key in SPECTRAL_FIELDS],
)


def _finite(value):
    return isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value)


def _number(value, *, positive=False):
    try:
        value = float(value)
        return value if math.isfinite(value) and (not positive or value > 0) else None
    except (TypeError, ValueError):
        return None


def _spans(regions):
    output = []
    for a, b in sorted(regions):
        if not _finite(a) or not _finite(b) or a < 0 or b <= a:
            raise ValueError("Regions must have finite nonnegative source times and positive duration")
        if output and a < output[-1][1] - 1e-9:
            output[-1][1] = max(output[-1][1], float(b))
        else:
            output.append([float(a), float(b)])
    return output


def _stat(values, kind="median"):
    import numpy as np
    values = [float(value) for value in values if _finite(value)]
    if not values:
        return None
    if kind == "median": return float(np.median(values))
    if kind == "mean": return float(np.mean(values))
    if kind == "std": return float(np.std(values))
    if kind == "range": return max(values) - min(values)
    if kind == "iqr":
        lower, upper = np.quantile(values, [.25, .75], method="linear")
        return float(upper - lower)
    raise ValueError(kind)


def _slope(rows):
    import numpy as np
    if len(rows) < 3:
        return None
    times = np.asarray([(row["t"] + row["end"]) / 2 for row in rows])
    if float(times[-1] - times[0]) < .2 - 1e-9:
        return None
    pitch = np.asarray([12 * math.log2(row["f0_hz"]) for row in rows])
    centered = times - times.mean()
    denominator = float(np.dot(centered, centered))
    return float(np.dot(centered, pitch - pitch.mean()) / denominator) if denominator else None


def _spectral(samples, sample_rate):
    import numpy as np
    samples = np.asarray(samples, dtype=np.float64)
    zcr = float(np.mean(np.signbit(samples[1:]) != np.signbit(samples[:-1]))) if len(samples) > 1 else None
    empty = {key: None for key in SPECTRAL_FIELDS}
    empty["zero_crossing_rate"] = zcr
    if len(samples) < round(.02 * sample_rate):
        return empty
    samples = samples - samples.mean()
    power = np.abs(np.fft.rfft(samples * np.hanning(len(samples)), n=max(512, 2 ** math.ceil(math.log2(len(samples)))))) ** 2
    total = float(power.sum())
    if total <= 1e-16:
        return empty
    frequencies = np.fft.rfftfreq((len(power) - 1) * 2, 1 / sample_rate)
    distribution = power / total
    centroid = float(np.sum(distribution * frequencies))
    floor = max(float(power.max()) * 1e-12, 1e-30)
    return {"spectral_centroid_hz": centroid,
            "spectral_bandwidth_hz": float(np.sqrt(np.sum(distribution * (frequencies - centroid) ** 2))),
            "spectral_rolloff85_hz": float(frequencies[min(len(frequencies) - 1, np.searchsorted(np.cumsum(distribution), .85))]),
            "spectral_flatness": float(np.exp(np.mean(np.log(np.maximum(power, floor)))) / np.mean(np.maximum(power, floor))),
            "spectral_entropy": float(-np.sum(distribution * np.log2(np.maximum(distribution, 1e-30))) / math.log2(len(distribution))),
            "zero_crossing_rate": zcr}


def _continuous_voiced_runs(rows):
    output, active = [], []
    for row in rows:
        good = row.get("speech_voiced") and _finite(row.get("f0_hz")) and row["f0_hz"] > 0
        if not good or (active and (abs(row["t"] - active[-1]["end"]) > 1e-6
                                   or row.get("region_index")!=active[-1].get("region_index"))):
            if active: output.append(active)
            active = []
        if good: active.append(row)
    if active: output.append(active)
    return output


def _perturbation(waveform, sample_rate, start, end):
    """Praat local perturbation of one contiguous voiced interval."""
    import parselmouth
    from parselmouth.praat import call
    if end - start < MIN_VOICED - 1e-9:
        return {"jitter_local": None, "shimmer_local": None}
    first, last = math.ceil(start * sample_rate), math.floor(end * sample_rate)
    sound = parselmouth.Sound(waveform[first:last], sampling_frequency=sample_rate)
    points = call(sound, "To PointProcess (periodic, cc)", PITCH_FLOOR, PITCH_CEILING)
    jitter = _number(call(points, "Get jitter (local)", 0, 0, 1/PITCH_CEILING, 1/PITCH_FLOOR, 1.3))
    shimmer = _number(call([sound, points], "Get shimmer (local)", 0, 0, 1/PITCH_CEILING, 1/PITCH_FLOOR, 1.3, 1.6))
    return {"jitter_local": jitter if jitter is not None and 0 <= jitter <= 1 else None,
            "shimmer_local": shimmer if shimmer is not None and 0 <= shimmer <= 1 else None}


def _tracks(waveform, sample_rate, valid, speech, warnings):
    import numpy as np
    import parselmouth
    rows = []
    for start, end in valid:
        first, last = math.ceil(start * sample_rate - 1e-7), math.floor(end * sample_rate + 1e-7)
        signal = waveform[first:last]
        if not len(signal): continue
        offset, seconds = first / sample_rate, len(signal) / sample_rate
        sound = parselmouth.Sound(np.asarray(signal, dtype=np.float64), sampling_frequency=sample_rate)
        pitch = harmonicity = formants = None
        if seconds >= .06:
            for name, function in (
                ("pitch", lambda: sound.to_pitch_ac(time_step=STEP, pitch_floor=PITCH_FLOOR, pitch_ceiling=PITCH_CEILING)),
                ("harmonicity", lambda: sound.to_harmonicity_cc(time_step=STEP, minimum_pitch=PITCH_FLOOR, silence_threshold=.1, periods_per_window=1)),
                ("formants", lambda: sound.to_formant_burg(time_step=STEP, max_number_of_formants=5, maximum_formant=FORMANT_CEILING,
                                                         window_length=.025, pre_emphasis_from=50)),
            ):
                try:
                    result = function()
                    if name == "pitch": pitch = result
                    elif name == "harmonicity": harmonicity = result
                    else: formants = result
                except parselmouth.PraatError as exc:
                    warnings.append(f"{name} unavailable on [{start},{end}]: {exc}")
        for index in range(math.ceil(seconds / STEP - 1e-9)):
            local_start, local_end = index * STEP, min(seconds, (index + 1) * STEP)
            middle = (local_start + local_end) / 2
            f0 = _number(pitch.get_value_at_time(middle), positive=True) if pitch is not None else None
            source_start, source_end = offset + local_start, offset + local_end
            speech_overlap = duration(intersect([[source_start, source_end]], speech))
            speech_voiced = f0 is not None and speech_overlap >= (source_end-source_start) * .8 - 1e-9
            rms = _number(sound.get_root_mean_square(from_time=local_start, to_time=local_end))
            hnr = _number(harmonicity.get_value(time=middle)) if harmonicity is not None and speech_voiced else None
            if hnr is not None and hnr <= -100: hnr = None
            row = {"t": source_start, "end": source_end, "f0_hz": f0, "voiced": f0 is not None,
                   "speech_voiced": bool(speech_voiced), "rms": rms,
                   "rms_dbfs": 20*math.log10(max(rms, 1e-12)) if rms is not None else None, "hnr_db": hnr}
            for number in range(1, 4):
                value = _number(formants.get_value_at_time(number, middle), positive=True) if formants is not None and speech_voiced else None
                row[f"f{number}_hz"] = value if value is not None and value < FORMANT_CEILING else None
            # A 25ms centered spectral frame is omitted at a source-gap boundary.
            center_index = round(middle * sample_rate)
            half = round(.0125 * sample_rate)
            spectral = signal[center_index-half:center_index+half] if center_index >= half and center_index+half <= len(signal) else []
            row.update(_spectral(spectral, sample_rate))
            rows.append(row)
    return rows


def derive_acoustics(media_path: Path, audio_result: dict, out_dir: Path, regions: list, *,
                     window_seconds=5, max_seconds=None) -> dict:
    """Write extended tracks, windows and auditable speech/voicing candidates."""
    from .media import read_audio
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {name: out_dir / f"acoustic_{name}.jsonl.gz" for name in ("windows", "events", "tracks")}
    warnings = ["Levels, HNR, formants, jitter and shimmer are uncalibrated estimates, not clinical measures.",
                "Automatic speech includes recorded prompts/background voices unless response masks exclude them.",
                "Stable-voicing candidates require listener confirmation and are not confirmed phonetic prolongations."]
    metadata = {"schema_version": 1, "measurement_accuracy_verified": False, "modeling_ready": False,
                "window_features": list(WINDOW_FEATURES), "step_s": STEP, "pitch_floor_hz": PITCH_FLOOR,
                "pitch_ceiling_hz": PITCH_CEILING, "formant_ceiling_hz": FORMANT_CEILING,
                "formant_method": "Praat Burg, 5 formants, 25ms window, 50Hz pre-emphasis",
                "spectral_method": "25ms Hann/DC-removed power FFT, 10ms source cells; centroid/bandwidth/85%-rolloff/flatness/normalized entropy/ZCR",
                "spectral_units": "Centroid/bandwidth/rolloff in Hz; flatness and normalized entropy unitless; ZCR is adjacent-sample sign-change fraction, not crossings/second",
                "perturbation_units": "Local jitter and shimmer are relative fractions, not percent or clinical diagnoses",
                "rms_units": "linear full-scale; 20log10(RMS) dBFS floor -240, not calibrated sound pressure",
                "slope_method": "OLS of 12log2(F0/1Hz) versus source time; >=0.5s voiced for windows, >=0.2s voiced span for terminal slope",
                "terminal_rule": "Last 0.5s of each VAD speech segment; >=0.2s valid voiced exposure and >=3 frames; numeric slope only",
                "perturbation_rule": "Longest contiguous speech-voiced run >=0.5s in each window; Praat local jitter/shimmer, periods1/500..1/60s, max period factor1.3, max amplitude factor1.6",
                "prolongation_candidate_rule": "Contiguous speech-voiced run >=0.5s, F0 semitone IQR<=1 and RMS coefficient of variation<=0.5; sustained voicing does not establish linguistic prolongation",
                "minimum_valid_fraction": MIN_VALID, "minimum_speech_voiced_s": MIN_VOICED,
                "secondary_window_eligibility": "Every secondary acoustic window needs >=80% valid source audio; voiced summaries additionally need >=0.5s valid speech-voiced exposure. RMS/spectral summaries also need >=80% feature-specific exposure. Raw tracks/events remain available below window gates. This conservative secondary rule does not change the compact primary F0 exception.",
                "event_window_assignment": "Speech/pause/prolongation rates use event onset; terminal slope summaries use utterance end; raw cross-window events remain intact",
                "response_regions": regions, "source_media": str(Path(media_path)), "max_seconds": max_seconds}
    result = {"status": "unavailable", **{name+"_file": str(path) for name,path in paths.items()}, "metadata": metadata, "warnings": warnings}
    for path in paths.values(): write_jsonl(path, [])
    try:
        regions = _spans(regions)
        waveform, sample_rate, decoded_valid = read_audio(Path(media_path), sample_rate=16000, max_seconds=max_seconds)
        valid = intersect(decoded_valid, regions)
        if not valid: raise ValueError("No valid decoded audio in response regions")
        vad_ok = audio_result.get("vad_status") == "complete"
        speech = intersect(audio_result.get("speech_intervals", []), valid) if vad_ok else []
        if not vad_ok: warnings.append("VAD is unavailable: speech-only features and speech event absence are unknown.")
        rows = []
        for region_index,region in enumerate(regions):
            region_rows=_tracks(waveform,sample_rate,intersect(decoded_valid,[region]),speech,warnings)
            for row in region_rows:row["region_index"]=region_index
            rows.extend(region_rows)
        events = []
        pauses = [pause for region in regions for pause in internal_pauses(speech, valid, [region], minimum=.5)] if vad_ok else []
        for start, end in pauses:
            events.append({"type": "internal_pause", "start": start, "end": end, "duration_s": end-start,
                           "evidence": "unpadded Silero speech gap, fully valid audio", "status": "computed_measurement"})
        for region_index, region in enumerate(regions):
            utterances = intersect(speech, [region])
            if utterances:
                events.append({"type": "first_vocalization", "start": utterances[0][0], "end": utterances[0][0],
                               "latency_from_response_region_s": utterances[0][0]-region[0], "region_index": region_index,
                               "status": "computed_measurement", "evidence": "first Silero interval; not substantive answer onset or exact prompt latency"})
            for start, end in utterances:
                selected = [row for row in rows if row["speech_voiced"] and row["t"] >= start and row["end"] <= end+1e-9]
                voiced_seconds = duration([[row["t"], row["end"]] for row in selected])
                terminal = [row for row in selected if row["t"] >= max(start, end-.5)-1e-9]
                terminal_seconds = duration([[row["t"], row["end"]] for row in terminal])
                events.append({"type": "speech_utterance", "start": start, "end": end, "duration_s": end-start,
                               "region_index": region_index, "status": "computed_measurement", "evidence": "Silero contiguous segment, not grammatical utterance",
                               "voiced_exposure_s": voiced_seconds,
                               "f0_slope_semitones_per_second": _slope(selected) if voiced_seconds>=MIN_VOICED-1e-9 else None,
                               "terminal_f0_slope_semitones_per_second": _slope(terminal) if terminal_seconds>=.2-1e-9 else None})
        runs = _continuous_voiced_runs(rows)
        for run in runs:
            start, end = run[0]["t"], run[-1]["end"]
            rms_values = [row["rms"] for row in run if row["rms"] is not None]
            mean, spread = _stat(rms_values,"mean"), _stat(rms_values,"std")
            cv = spread/mean if mean is not None and mean>1e-12 else None
            iqr = _stat([12*math.log2(row["f0_hz"]) for row in run],"iqr")
            if end-start >= .5-1e-9 and iqr is not None and iqr<=1 and cv is not None and cv<=.5:
                events.append({"type": "stable_voicing_prolongation_candidate", "start": start,"end":end,"duration_s":end-start,
                               "pitch_iqr_semitones":iqr,"rms_cv":cv,"status":"computed_candidate",
                               "evidence":"stable voiced acoustic run; lexical/phonetic interpretation unverified"})
        window_rows = []
        for region in regions:
            for start,end in windows([region],window_seconds):
                window=[[start,end]]
                selected=[row for row in rows if row["end"]>start and row["t"]<end]
                exposure=duration(intersect(valid,window))
                speech_seconds=duration(intersect(speech,window))
                voiced=[row for row in selected if row["speech_voiced"]]
                voiced_seconds=duration(intersect([[row["t"],row["end"]] for row in voiced],intersect(speech,window)))
                output={"start":start,"end":end,"features":{},"valid_fraction":{},"missing_reasons":{}}
                def add(name,value,coverage=exposure,reason=None,voiced_gate=False):
                    fraction=min(1.,coverage/(end-start))
                    if reason is None and exposure/(end-start)<MIN_VALID-1e-9:
                        reason="less_than_80_percent_valid_audio_source"
                    if reason is None and (coverage < MIN_VOICED-1e-9 if voiced_gate else fraction < MIN_VALID-1e-9):
                        reason="insufficient_voiced_exposure" if voiced_gate else "less_than_80_percent_valid_source"
                    if reason is None and value is None: reason="no_valid_opportunity"
                    output["features"][name]=float(value) if reason is None and _finite(value) else None
                    output["valid_fraction"][name]=fraction
                    if output["features"][name] is None: output["missing_reasons"][name]=reason or "nonfinite_estimate"
                rms=[row["rms"] for row in selected]
                rms_mean,rms_std=_stat(rms,"mean"),_stat(rms,"std")
                for name,value in (("rms_mean",rms_mean),("rms_std",rms_std),("rms_iqr",_stat(rms,"iqr")),
                                   ("rms_range",_stat(rms,"range")),("rms_coefficient_of_variation",rms_std/rms_mean if rms_mean and rms_mean>1e-12 else None),
                                   ("rms_dbfs_range",_stat([row["rms_dbfs"] for row in selected],"range"))): add(name,value)
                speech_reason=None if vad_ok else "VAD_unavailable"
                add("f0_range_semitones",_stat([12*math.log2(row["f0_hz"]) for row in voiced],"range"),voiced_seconds,speech_reason,True)
                add("f0_slope_semitones_per_second",_slope(voiced),voiced_seconds,speech_reason,True)
                for key,name in (("hnr_db","hnr_median_db"),("f1_hz","f1_median_hz"),("f2_hz","f2_median_hz"),("f3_hz","f3_median_hz")):
                    usable=[row for row in voiced if row[key] is not None]
                    observed=duration(intersect([[row["t"],row["end"]] for row in usable],intersect(speech,window)))
                    add(name,_stat([row[key] for row in usable]),observed,speech_reason,True)
                candidates=[run for run in _continuous_voiced_runs(selected) if min(end,run[-1]["end"])-max(start,run[0]["t"])>=.5-1e-9]
                longest=max(candidates,key=lambda run:run[-1]["end"]-run[0]["t"]) if candidates else None
                perturb={"jitter_local":None,"shimmer_local":None}
                if longest is not None:
                    try: perturb=_perturbation(waveform,sample_rate,max(start,longest[0]["t"]),min(end,longest[-1]["end"]))
                    except Exception as exc: warnings.append(f"Perturbation failed [{start},{end}]: {type(exc).__name__}: {exc}")
                for name,value in perturb.items(): add(name,value,voiced_seconds,speech_reason,True)
                terminal=[event["terminal_f0_slope_semitones_per_second"] for event in events if event["type"]=="speech_utterance"
                          and start<event["end"]<=end and event["terminal_f0_slope_semitones_per_second"] is not None]
                add("terminal_f0_slope_median_semitones_per_second",_stat(terminal),voiced_seconds,speech_reason,True)
                valid_minutes=exposure/60
                for event_type,name in (("speech_utterance","utterance_rate_per_minute"),("internal_pause","internal_pause_rate_per_minute"),
                                        ("stable_voicing_prolongation_candidate","stable_voicing_candidate_rate_per_minute")):
                    count=sum(event["type"]==event_type and start<=event["start"]<end for event in events)
                    add(name,count/valid_minutes if valid_minutes else None,exposure,speech_reason)
                add("internal_pause_duration_median_s",_stat([event["duration_s"] for event in events if event["type"]=="internal_pause" and start<=event["start"]<end]),exposure,speech_reason)
                for key in SPECTRAL_FIELDS:
                    observed=[row for row in selected if row[key] is not None]
                    observed_seconds=duration(intersect([[row["t"],row["end"]] for row in observed],window))
                    add(f"{key}_median",_stat([row[key] for row in observed]),observed_seconds)
                output["exposure_seconds"]={"source":exposure,"speech":speech_seconds,"speech_voiced":voiced_seconds}
                window_rows.append(output)
        write_jsonl(paths["tracks"],rows); write_jsonl(paths["events"],events); write_jsonl(paths["windows"],window_rows)
        metadata.update({"sample_rate":sample_rate,"track_rows":len(rows),"window_count":len(window_rows),"event_count":len(events),
                         "valid_intervals":valid,"speech_intervals":speech,"praat_version":__import__("parselmouth").PRAAT_VERSION})
        result["status"]="complete" if vad_ok and len(warnings)==3 else "partial"
    except Exception as exc:
        warnings.append(f"Extended acoustics unavailable: {type(exc).__name__}: {exc}")
    write_json(out_dir/"acoustic_metadata.json",result)
    return result
