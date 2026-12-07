"""The frozen 12+2 predictor dictionary, with source-time eligibility masks.

This module assembles predictors only. It does not create behavioral labels,
calibrate gaze, infer assistance, or certify measurement validity.
"""
from __future__ import annotations

import math
from pathlib import Path
import re

from .common import read_jsonl
from .intervals import duration, intersect, internal_pauses, union, windows

PRIMARY_FEATURES = (
    "head_pitch_median_deg", "head_yaw_iqr_deg", "head_relative_shoulder_speed_median",
    "gaze_yaw_iqr_deg", "gaze_pitch_iqr_deg", "speech_fraction", "internal_pause_fraction",
    "f0_iqr_semitones", "recognized_words_per_minute", "uh_um_per_100_tokens",
    "immediate_repeats_per_100_tokens", "metatalk_cues_per_minute",
)
COORDINATION_FEATURES = (
    "head_excursion_pause_overlap_fraction", "return_speech_resumption_lag_median_s",
)
FEATURES = PRIMARY_FEATURES + COORDINATION_FEATURES
MIN_VALID_FRACTION = 0.8
MIN_VOICED_SECONDS = 0.5
MIN_RATIO_TOKENS = 5
HEAD_YAW_EXCURSION_DEG = 20.0
HEAD_PITCH_EXCURSION_DEG = 15.0
MAX_RETURN_LAG_SECONDS = 2.0
TOKEN_PATTERN = re.compile(
    r"[a-z]+(?:'[a-z]+)?|[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)(?:e[+-]?\d+)?"
)
# Exact, casefolded lexical phrases. A hit is a cue, not an interpretation of
# thought. Longest-first nonoverlapping matches prevent nested double counts.
METATALK_LEXICON = (
    ("let", "me", "think"), ("let", "me", "see"), ("let", "me", "work", "this", "out"),
    ("i", "think"), ("i", "guess"), ("i", "remember"), ("i", "don't", "remember"),
    ("i", "do", "not", "remember"), ("i'm", "not", "sure"), ("i", "am", "not", "sure"),
    ("i", "mean"), ("in", "other", "words"),
)
IMMEDIATE_REPEAT_RULE = (
    "Count each lexical token identical to its immediately preceding casefolded token "
    "within the same response region and contiguous valid audio span. Surrounding punctuation "
    "ignored for matching; internal apostrophes and numeric punctuation retained. No maximum intervening silence; this lexical "
    "baseline does not identify repairs or exclude deliberate emphasis. Assign to repeated token midpoint."
)

VISUAL_KEYS = {
    "t", "end", "face_count", "face_valid", "face_clipped", "head_pose_valid", "shoulders_valid",
    "head_pitch_deg", "head_yaw_deg", "head_relative_shoulder_speed",
}
OPENFACE_KEYS = {"t", "end", "face_count", "face_valid", "face_clipped", "prediction_valid",
                 "gaze_yaw_deg", "gaze_pitch_deg"}
PITCH_KEYS = {"t", "end", "f0_hz", "voiced"}
WORD_KEYS = {"start", "end", "word", "probability"}


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _read_fields(result, file_key, allowed_statuses, fields, warnings, label, *, status_key="status", word_clock=False):
    """Discard large landmark payloads while streaming raw JSONL records."""
    if result.get(status_key) not in allowed_statuses:
        return [], f"{label} component status is {result.get(status_key, 'missing')}"
    path = result.get(file_key)
    if not path:
        return [], f"{label} component has no {file_key}"
    kept = []
    previous = -math.inf
    try:
        for raw in read_jsonl(Path(path)):
            row = {key: raw.get(key) for key in fields}
            start, end = (row.get("start"), row.get("end")) if word_clock else (row.get("t"), row.get("end"))
            if not _finite(start) or not _finite(end) or end <= start or start < previous - 1e-6:
                raise ValueError("invalid or nonmonotonic source-time record")
            if not word_clock and start < 0:
                raise ValueError("negative clip-relative record")
            previous = start
            kept.append(row)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        reason = f"{label} raw artifact unavailable: {type(exc).__name__}: {exc}"
        warnings.append(reason)
        return [], reason
    return kept, None


def _span(row):
    return [row["t"], row["end"]]


def _region_index(t, regions):
    return next((index for index, (start, end) in enumerate(regions) if start <= t < end), None)


def _containing_region(row, regions):
    return next((index for index, (start, end) in enumerate(regions)
                 if row["t"] >= start - 1e-9 and row["end"] <= end + 1e-9), None)


def _face_valid(row):
    return (row.get("face_valid") is True and row.get("face_count") == 1
            and row.get("face_clipped") is False)


def _head_valid(row):
    return (_face_valid(row) and row.get("head_pose_valid") is True
            and _finite(row.get("head_pitch_deg")) and _finite(row.get("head_yaw_deg")))


def _excursion(row):
    return (abs(row["head_yaw_deg"]) > HEAD_YAW_EXCURSION_DEG
            or abs(row["head_pitch_deg"]) > HEAD_PITCH_EXCURSION_DEG)


def _touches(previous, current):
    return (current["t"] > previous["t"]
            and abs(current["t"] - previous["end"]) <= 1e-6)


def _summary(values, kind):
    import numpy as np
    if not values:
        return None
    if kind == "median":
        return float(np.median(values))
    lower, upper = np.quantile(values, [.25, .75], method="linear")
    return float(upper - lower)


def _feature(row, name, value, exposure, reason=None, *, enforce_coverage=True):
    fraction = min(1.0, max(0.0, exposure / (row["end"] - row["start"])))
    row["valid_fraction"][name] = fraction
    if reason is None and enforce_coverage and fraction + 1e-9 < MIN_VALID_FRACTION:
        reason = "less_than_80_percent_required_channel_valid"
    if reason is None and (value is None or not _finite(value)):
        reason = "no_valid_measurements"
    if reason is not None:
        row["features"][name] = None
        row["missing_reasons"][name] = reason
    else:
        row["features"][name] = float(value)


def _timed_tokens(words, regions, valid_audio):
    tokens = []
    for word in words:
        middle = (word["start"] + word["end"]) / 2
        region = _region_index(middle, regions)
        source_span = _region_index(middle, valid_audio)
        # A word straddling a response/source gap has unresolved eligible timing.
        if region is None or source_span is None:
            continue
        rstart, rend = regions[region]
        vstart, vend = valid_audio[source_span]
        if word["start"] < max(rstart, vstart) - 1e-6 or word["end"] > min(rend, vend) + 1e-6:
            continue
        for token in TOKEN_PATTERN.findall(str(word.get("word") or "").casefold().replace("’", "'")):
            tokens.append({"token": token, "midpoint": middle, "region": region, "audio_span": source_span})
    return tokens


def _lexical_events(tokens):
    repeats = []
    for previous, token in zip(tokens, tokens[1:]):
        if (previous["token"] == token["token"] and previous["region"] == token["region"]
                and previous["audio_span"] == token["audio_span"]):
            repeats.append(token["midpoint"])
    cues = []
    lexicon = sorted(METATALK_LEXICON, key=lambda phrase: (-len(phrase), phrase))
    index = 0
    while index < len(tokens):
        found = None
        for phrase in lexicon:
            sequence = tokens[index:index + len(phrase)]
            if (len(sequence) == len(phrase) and tuple(item["token"] for item in sequence) == phrase
                    and all(item["region"] == sequence[0]["region"] and
                            item["audio_span"] == sequence[0]["audio_span"] for item in sequence)):
                found = phrase
                break
        if found:
            cues.append(tokens[index]["midpoint"])
            index += len(found)
        else:
            index += 1
    return repeats, cues


def _returns(visual_rows, regions, pauses):
    returns = []
    previous, previous_region = None, None
    resumptions = [(end, _region_index(end, regions)) for _, end in pauses]
    for sample in visual_rows:
        region = _containing_region(sample, regions)
        if not _head_valid(sample) or region is None:
            previous, previous_region = None, None
            continue
        if (previous is not None and previous_region == region and _touches(previous, sample)
                and _excursion(previous) and not _excursion(sample)):
            t = sample["t"]
            candidates = [resumption for resumption, owner in resumptions
                          if owner == region and abs(resumption - t) <= MAX_RETURN_LAG_SECONDS + 1e-9]
            nearest = min(candidates, key=lambda resumption: (abs(resumption - t), resumption)) if candidates else None
            returns.append({"return_time": t, "region_index": region, "resumption_time": nearest,
                            "lag_s": nearest - t if nearest is not None else None})
        previous, previous_region = sample, region
    return returns


def build_windows(visual: dict, audio: dict, openface: dict, regions: list[list[float]], *,
                  reviewed: bool = False, window_seconds: float = 5.0):
    """Return 12+2 automatic features and explicit per-window missingness.

    ``regions`` are clip-relative intervals. When unreviewed they are exploratory
    summaries; numeric output is not evidence of participant-only response time.
    Human behavioral labels are deliberately not accepted by this API.
    """
    if any(not _finite(a) or not _finite(b) or a < 0 or b <= a for a, b in regions):
        raise ValueError("Response regions must be finite positive intervals on the nonnegative source clock")
    # Overlapping masks describe the same evidence, but an explicitly supplied
    # boundary between touching response regions remains an event boundary.
    normalized_regions = []
    for start, end in sorted(regions):
        if normalized_regions and start < normalized_regions[-1][1] - 1e-9:
            normalized_regions[-1][1] = max(end, normalized_regions[-1][1])
        else:
            normalized_regions.append([float(start), float(end)])
    regions = normalized_regions
    window_spans = [span for region in regions for span in windows([region], window_seconds)]
    warnings = []
    if not reviewed:
        warnings.append("Response regions are unreviewed: prompts/background audio may be included; windows are exploratory and not modeling-ready.")
    visual_rows, visual_error = _read_fields(visual, "samples_file", {"complete"}, VISUAL_KEYS, warnings, "visual")
    gaze_rows, gaze_error = _read_fields(openface, "samples_file", {"ok", "complete"}, OPENFACE_KEYS, warnings, "OpenFace")
    pitch_rows, pitch_error = _read_fields(audio, "pitch_file", {"complete"}, PITCH_KEYS, warnings, "pitch", status_key="pitch_status")
    word_rows, asr_error = _read_fields(audio, "words_file", {"complete"}, WORD_KEYS, warnings, "ASR", status_key="asr_status", word_clock=True)
    valid_audio = intersect(audio.get("valid_intervals", []), regions) if audio.get("status") in {"complete", "partial"} else []
    vad_error = None if audio.get("vad_status") == "complete" else f"VAD component status is {audio.get('vad_status', 'missing')}"
    if not valid_audio:
        vad_error = vad_error or "no_valid_audio_exposure"
    speech = intersect(audio.get("speech_intervals", []), valid_audio) if vad_error is None else []
    pauses = [pause for region in regions for pause in internal_pauses(speech, valid_audio, [region], minimum=.5)] if vad_error is None else []
    head_rows = [sample for sample in visual_rows if _head_valid(sample)]
    head_exposure = intersect([_span(sample) for sample in head_rows], regions)
    excursions = intersect([_span(sample) for sample in head_rows if _excursion(sample)], regions)
    joint_exposure = intersect(head_exposure, valid_audio) if vad_error is None else []
    returns = _returns(visual_rows, regions, pauses)
    tokens = _timed_tokens(word_rows, regions, valid_audio) if asr_error is None and vad_error is None else []
    repeats, cues = _lexical_events(tokens)
    speed_rows = []
    previous = None
    for sample in visual_rows:
        region = _containing_region(sample, regions)
        if (previous is not None and region is not None and _containing_region(previous, regions) == region
                and _touches(previous, sample) and _face_valid(sample) and _face_valid(previous)
                and sample.get("shoulders_valid") is True and previous.get("shoulders_valid") is True
                and _finite(sample.get("head_relative_shoulder_speed"))):
            speed_rows.append(sample)
        previous = sample
    rows = []
    for start, end in window_spans:
        window = [[start, end]]
        row = {"start": start, "end": end, "features": {name: None for name in FEATURES},
               "valid_fraction": {name: 0.0 for name in FEATURES}, "missing_reasons": {}}
        for feature, field, kind, samples, source_error in (
            (PRIMARY_FEATURES[0], "head_pitch_deg", "median", head_rows, visual_error),
            (PRIMARY_FEATURES[1], "head_yaw_deg", "iqr", head_rows, visual_error),
            (PRIMARY_FEATURES[2], "head_relative_shoulder_speed", "median", speed_rows, visual_error),
            (PRIMARY_FEATURES[3], "gaze_yaw_deg", "iqr", gaze_rows, gaze_error),
            (PRIMARY_FEATURES[4], "gaze_pitch_deg", "iqr", gaze_rows, gaze_error),
        ):
            eligible = [sample for sample in samples if sample["end"] > start and sample["t"] < end
                        and _finite(sample.get(field))]
            if field.startswith("gaze_"):
                limit = 180 if field == "gaze_yaw_deg" else 90
                eligible = [sample for sample in eligible if _face_valid(sample) and sample.get("prediction_valid") is True
                            and abs(sample[field]) <= limit]
            exposure = duration(intersect([_span(sample) for sample in eligible], window))
            _feature(row, feature, _summary([sample[field] for sample in eligible], kind), exposure, source_error)
        audio_exposure = duration(intersect(valid_audio, window))
        speech_exposure = duration(intersect(speech, window))
        pause_exposure = duration(intersect(pauses, window))
        _feature(row, "speech_fraction", speech_exposure / audio_exposure if audio_exposure else None,
                 audio_exposure, vad_error)
        _feature(row, "internal_pause_fraction", pause_exposure / audio_exposure if audio_exposure else None,
                 audio_exposure, vad_error)
        window_speech = intersect(speech, window)
        voiced = [sample for sample in pitch_rows if sample["end"] > start and sample["t"] < end
                  and sample.get("voiced") is True
                  and _finite(sample.get("f0_hz")) and sample["f0_hz"] > 0
                  and duration(intersect([_span(sample)], window_speech)) > 0]
        voiced_exposure = duration(intersect([_span(sample) for sample in voiced], window_speech))
        f0_reason = pitch_error or vad_error
        if f0_reason is None and voiced_exposure + 1e-9 < MIN_VOICED_SECONDS:
            f0_reason = "less_than_0.5_seconds_valid_speech_voiced_exposure"
        _feature(row, "f0_iqr_semitones", _summary([12 * math.log2(sample["f0_hz"]) for sample in voiced], "iqr"),
                 voiced_exposure, f0_reason, enforce_coverage=False)
        current_tokens = [token for token in tokens if start <= token["midpoint"] < end]
        count = len(current_tokens)
        eligible_minutes = audio_exposure / 60
        lexical_error = asr_error or vad_error
        _feature(row, "recognized_words_per_minute", count / eligible_minutes if eligible_minutes else None,
                 audio_exposure, lexical_error)
        _feature(row, "metatalk_cues_per_minute", sum(start <= t < end for t in cues) / eligible_minutes if eligible_minutes else None,
                 audio_exposure, lexical_error)
        ratio_error = lexical_error or ("fewer_than_5_timed_recognized_tokens" if count < MIN_RATIO_TOKENS else None)
        _feature(row, "uh_um_per_100_tokens", 100 * sum(token["token"] in {"uh", "um"} for token in current_tokens) / count if count else None,
                 audio_exposure, ratio_error)
        _feature(row, "immediate_repeats_per_100_tokens", 100 * sum(start <= t < end for t in repeats) / count if count else None,
                 audio_exposure, ratio_error)
        joint_seconds = duration(intersect(joint_exposure, window))
        overlap = duration(intersect(intersect(excursions, pauses), intersect(joint_exposure, window)))
        coordination_error = visual_error or vad_error
        _feature(row, COORDINATION_FEATURES[0], overlap / joint_seconds if joint_seconds else None,
                 joint_seconds, coordination_error)
        current_returns = [event for event in returns if start <= event["return_time"] < end]
        matched = [event for event in current_returns if event["lag_s"] is not None]
        lag_reason = coordination_error or ("no_return_with_resumption_within_2_seconds" if not matched else None)
        _feature(row, COORDINATION_FEATURES[1], _summary([event["lag_s"] for event in matched], "median"),
                 joint_seconds, lag_reason)
        row["coordination_counts"] = {"return_count": len(current_returns),
                                      "matched_returns": len(matched) if vad_error is None else None,
                                      "unmatched_returns": len(current_returns) - len(matched) if vad_error is None else None}
        row["exposure_seconds"] = {"valid_audio": audio_exposure, "valid_head_audio": joint_seconds,
                                    "speech_voiced_f0": voiced_exposure}
        rows.append(row)
    metadata = {
        "schema_version": 1, "primary_features": list(PRIMARY_FEATURES),
        "coordination_features": list(COORDINATION_FEATURES), "feature_count": len(FEATURES),
        "response_regions": regions, "response_regions_reviewed": bool(reviewed),
        "modeling_ready": False,
        "modeling_readiness_note": "Predictors only; independent target labels, measurement checks and participant-held-out evaluation remain required.",
        "window_seconds": window_seconds, "window_alignment": "full nonoverlapping windows on clip-origin grid; partial windows omitted",
        "window_count": len(rows), "minimum_valid_fraction": MIN_VALID_FRACTION,
        "sample_summary": "Unweighted median and linear-interpolated 75th-minus-25th sample quantiles; each intersecting raw sample contributes once; no resampling across gaps.",
        "rate_denominator": "valid audio source elapsed minutes inside window, not speech duration; require at least 80 percent valid exposure",
        "f0_rule": "IQR of per-frame 12*log2(F0_hz/1Hz), positive finite Praat voiced frames intersecting Silero speech; >=0.5s exposure; no 80-percent voiced requirement",
        "token_rule": "English apostrophe-preserving lexical tokens and numeric renderings (signed integers, thousands commas, decimals, scientific notation) from raw timed ASR words; casefolded for matching only; midpoint assignment; no corrected transcript substituted",
        "token_pattern": TOKEN_PATTERN.pattern,
        "numeric_token_caveat": "ASR rendering rate, not reconstructed spoken-word count: 25, 1,000 and 2.5 each count as one token even when their spoken forms contain several words. Numeric rendering differences can affect token-normalized features.",
        "minimum_ratio_tokens": MIN_RATIO_TOKENS, "immediate_repeat_rule": IMMEDIATE_REPEAT_RULE,
        "metatalk_lexicon": [" ".join(phrase) for phrase in METATALK_LEXICON],
        "metatalk_matching": "Longest-first exact nonoverlapping lexical phrases within same response/audio span; event assigned to first-token midpoint; cues do not establish meaning",
        "pause_rule": "Unpadded internal gaps >=0.5s on whole response regions with valid audio throughout, then intersect windows",
        "internal_pause_intervals": pauses,
        "excursion_rule": "abs(head_yaw_deg)>20 OR abs(head_pitch_deg)>15; near-axis is its complement; no minimum event duration",
        "return_rule": "Excursion-to-near-axis adjacent valid head frames inside one response; nearest same-response internal-pause-ending resumption within +/-2s, earlier resumption wins ties; signed resumption-minus-return",
        "return_events": returns, "warnings": warnings,
        "source_errors": {"visual": visual_error, "openface": gaze_error, "pitch": pitch_error,
                          "asr": asr_error, "vad": vad_error},
    }
    return rows, metadata
