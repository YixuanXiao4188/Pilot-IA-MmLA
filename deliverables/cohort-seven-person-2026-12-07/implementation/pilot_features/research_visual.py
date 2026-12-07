"""Literature-linked visual descriptions from immutable inference artifacts.

This layer does not recognize thinking, reading, contact or exact gaze targets.
OpenFace camera-relative gaze and MediaPipe head pose remain separate coordinate
measurements: subtracting their angles would not establish eye-in-head gaze.
All thresholds below are declared engineering proposals, not paper-derived
diagnostic cutoffs. Qualification measures exposure/opportunity, not accuracy.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
import statistics

from .common import read_jsonl, sha256, write_json, write_jsonl
from .intervals import duration, intersect, union
from . import visual_events as ve

VERSION = "research-visual-1.1"
RULES = {
    "minimum_valid_fraction": .8,
    "hold_baseline_lookback_seconds": 3.,
    "hold_baseline_min_valid_seconds": 1.,
    "hold_baseline_min_samples": 5,
    "hold_head_reference_min_deg_s": 6.,
    "hold_upperbody_reference_min_widths_s": .03,
    "hold_enter_fraction_of_reference": .25,
    "hold_exit_fraction_of_reference": .5,
    "hold_min_seconds": .75,
    "speech_onset_search_horizon_seconds": 5.,
    "adjacency_tolerance_seconds": 1e-6,
}
FEATURE_DEFINITIONS = {}


def _register(name, family, definition, unit, rule):
    FEATURE_DEFINITIONS[name] = dict(family=family, definition=definition,
                                     unit=unit, qualifying_rule=rule)


for _field, _family, _definition, _unit in [
    ("head_yaw_mean_deg", "FE02", "Exposure-weighted MediaPipe head yaw; mathematical matrix axes, not target gaze.", "degrees"),
    ("head_pitch_mean_deg", "FE02", "Exposure-weighted MediaPipe head pitch.", "degrees"),
    ("head_speed_mean_deg_s", "FE02", "Exposure-weighted head angular-speed magnitude.", "degrees/second"),
    ("model_gaze_yaw_mean_deg", "FE02", "Exposure-weighted OpenFace camera-relative model gaze yaw.", "degrees"),
    ("model_gaze_pitch_mean_deg", "FE02", "Exposure-weighted OpenFace camera-relative model gaze pitch.", "degrees"),
    ("model_gaze_speed_mean_deg_s", "FE02", "Coarse 5Hz camera-gaze angle-change speed, not a saccade estimate.", "degrees/second"),
    ("head_gaze_joint_valid_seconds", "FE02", "Intersection of independently valid head and camera-gaze exposure.", "seconds"),
    ("relative_gaze_excursion_occupancy", "FE01", "Union of axis-wise relative uncalibrated gaze excursions divided by valid gaze time.", "fraction"),
    ("relative_gaze_excursion_count", "FE01", "Completed uncensored axis-specific gaze excursions, onset assigned once; axes may overlap.", "events"),
    ("relative_gaze_return_count", "FE01", "Axis-specific observed returns to an initial model-angle baseline, not return to a known target.", "events"),
    ("relative_gaze_excursion_duration_mean_s", "FE01", "Mean duration of completed axis-specific relative gaze excursions.", "seconds"),
    ("relative_gaze_excursion_during_vad_fraction", "FE03", "Excursion occupancy within valid model gaze intersected with detected speech.", "fraction"),
    ("relative_gaze_excursion_during_nonvad_fraction", "FE03", "Excursion occupancy within valid model gaze and valid audio without VAD speech; not a planning label.", "fraction"),
    ("relative_gaze_excursion_to_next_vad_onset_mean_s", "FE03", "Next observed VAD speech onset minus completed relative-gaze excursion onset, within declared horizon.", "seconds"),
    ("relative_gaze_return_to_next_vad_onset_mean_s", "FE03", "Next observed VAD speech onset minus observed baseline-return onset, within declared horizon.", "seconds"),
    ("head_relative_hold_fraction", "FE09", "Low head motion relative to preceding local movement, not stillness of unobserved limbs.", "fraction"),
    ("upperbody_relative_hold_fraction", "FE09", "Low nose-relative-to-shoulders motion relative to preceding local movement.", "fraction"),
    ("posture_relative_hold_fraction", "FE09", "Concurrent qualified head and upper-body relative holds.", "fraction"),
    ("posture_relative_hold_count", "FE09", "Completed uncensored joint holds lasting at least declared minimum.", "events"),
    ("posture_relative_release_count", "FE09", "Observed releases immediately following completed joint holds.", "events"),
    ("projected_near_face_fraction", "FE10", "Any observed confidently tracked hand near face in 2D projection, among observed-hand exposure; unobserved hands/contact remain unknown.", "fraction"),
    ("projected_chin_support_fraction", "FE10", "Any observed hand satisfying projected chin proximity/low-speed proposal, among observed-hand exposure; unobserved hands/support force remain unknown.", "fraction"),
    ("projected_near_face_count", "FE10", "Completed uncensored left/right projected near-face proposals; side proposals may overlap.", "events"),
    ("projected_chin_support_count", "FE10", "Completed uncensored left/right projected chin-support proposals.", "events"),
    ("valid_bilateral_eye_seconds", "FE16", "Duration with both eyelid states assessable, including closed states.", "seconds"),
    ("bilateral_closed_fraction", "FE16", "Bilateral-closed exposure divided by valid bilateral-eye exposure.", "fraction"),
    ("blink_completed_count", "FE16", "Fully observed version1.2 blink proposals with both-open bookends; never tracker loss.", "events"),
    ("blink_rate_per_valid_minute", "FE16", "Completed blink count divided by valid bilateral-eye time.", "events/valid minute"),
    ("blink_duration_mean_s", "FE16", "Mean duration of complete uncensored blink proposals.", "seconds"),
    ("sustained_closure_count", "FE16", "Completed uncensored sustained-closure proposals, separate from blinks.", "events"),
]:
    _register(_field, _family, _definition, _unit,
              "Declared relevant channel exposure >=80% of window; event duration/lag additionally needs a complete observed event/opportunity.")

UNAVAILABLE = {
    "target_gaze_withdrawal_fraction": ("FE01", "no_validated_target_mapping", "Target-relative withdrawal is not established by uncalibrated angle change."),
    "eye_in_head_yaw_mean_deg": ("FE02", "no_validated_common_eye_head_transform", "Separate model angles cannot be subtracted to establish eye-in-head gaze."),
    "confirmed_self_touch_seconds": ("FE10", "physical_contact_not_established_by_2d_projection", "Contact/support needs independent visible evidence or suitable additional views."),
    "pupil_baseline_corrected_change": ("FE17", "no_validated_pupil_diameter_luminance_distance_or_baseline", "No pupillometry is present; MediaPipe iris landmarks are not a calibrated pupil diameter."),
}
for _field, (_family, _reason, _description) in UNAVAILABLE.items():
    _register(_field, _family, _description, "unavailable",
              "Unqualified until the stated measurement prerequisite is supplied and validated.")
for _field in FEATURE_DEFINITIONS:
    if "hold" in _field or "release" in _field:
        FEATURE_DEFINITIONS[_field]["qualifying_rule"] = "At least80% window exposure with finite motion and a trailing3s reference containing at least1s/5 samples of movement above the stated channel floor; complete observed episode for counts."
    elif "projected_" in _field:
        FEATURE_DEFINITIONS[_field]["qualifying_rule"] = "At least80% exposure with at least one confidently observed hand and assessable projected geometry, independent of proximity value; unobserved hands and actual contact remain unknown."
FEATURE_DEFINITIONS["valid_bilateral_eye_seconds"]["qualifying_rule"] = "At least80% source-track exposure; reports diagnostic valid-eye duration even when that duration is zero."


def _finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def _regions(regions):
    result = []
    for a, b in sorted(regions):
        if not _finite(a) or not _finite(b) or a < 0 or b <= a or (result and a < result[-1][1] - 1e-9):
            raise ValueError("Research visual regions must be finite, positive and nonoverlapping")
        result.append([float(a), float(b)])
    return result


def _validate_rows(rows):
    previous = None
    for row in rows:
        if not _finite(row.get("t")) or not _finite(row.get("end")) or row["end"] <= row["t"]:
            raise ValueError("Invalid research visual source interval")
        if previous is not None and row["t"] < previous - 1e-6:
            raise ValueError("Research visual intervals overlap or are unsorted")
        previous = row["end"]


def _slice(rows, regions):
    _validate_rows(rows)
    out = []
    for raw, cell in ve._region_rows(rows, regions):
        row = copy.deepcopy(raw)
        row.update(cell)
        out.append(row)
    return out


def _intervals(rows, predicate):
    return union([[r["t"], r["end"]] for r in rows if predicate(r)])


def _percentile(values, q):
    values = sorted(values)
    index = (len(values) - 1) * q
    low = int(index)
    return values[low] + (values[min(low + 1, len(values) - 1)] - values[low]) * (index - low)


def posture_tracks(tracks):
    """Trailing-only adaptive motion reference; reset after invalidity/gaps.

    The reference must contain observable movement. A flat/frozen trajectory
    cannot manufacture a relative hold. This is not an image-freeze detector.
    Once a hold starts, freeze its entry reference until movement releases it.
    """
    histories = {"head": [], "upperbody": []}
    active_reference = {"head": None, "upperbody": None}
    previous = None
    out = []
    for source in tracks:
        row = copy.deepcopy(source)
        row.setdefault("features", {})
        row.setdefault("states", {})
        row.setdefault("quality", {})
        adjacent = ve.contiguous(previous, row)
        if not adjacent:
            histories = {"head": [], "upperbody": []}
            active_reference = {"head": None, "upperbody": None}
        head = row["features"].get("head_angular_speed_deg_s")
        head = head if row["quality"].get("head_valid") is True and _finite(head) and head >= 0 else None
        body = None
        if adjacent and row["quality"].get("shoulders_valid") is True and previous["quality"].get("shoulders_valid") is True:
            a = [row["features"].get("head_relative_shoulder_" + k) for k in ("x", "y")]
            b = [previous["features"].get("head_relative_shoulder_" + k) for k in ("x", "y")]
            if all(_finite(x) for x in a + b) and row["t"] > previous["t"]:
                body = math.dist(a, b) / (row["t"] - previous["t"])
        row["features"]["upperbody_speed_widths_s"] = body
        for name, value, minimum in [("head", head, RULES["hold_head_reference_min_deg_s"]),
                                      ("upperbody", body, RULES["hold_upperbody_reference_min_widths_s"])]:
            history = histories[name]
            state, reference = None, active_reference[name]
            if value is None:
                history.clear()
                reference = None
            else:
                left = row["t"] - RULES["hold_baseline_lookback_seconds"]
                history[:] = [(a, b, v) for a, b, v in history if b > left]
                seconds = sum(b - max(a, left) for a, b, _ in history)
                if reference is None and seconds >= RULES["hold_baseline_min_valid_seconds"] - 1e-6 and len(history) >= RULES["hold_baseline_min_samples"]:
                    candidate = _percentile([v for _, _, v in history], .75)
                    reference = candidate if candidate >= minimum else None
                if reference is not None:
                    limit = RULES["hold_exit_fraction_of_reference"] if active_reference[name] is not None else RULES["hold_enter_fraction_of_reference"]
                    state = value <= reference * limit
                    if not state:
                        reference = None
                history.append((row["t"], row["end"], value))
            row["states"][name + "_relative_hold"] = state
            row["features"][name + "_hold_reference_speed"] = reference
            active_reference[name] = reference if state is True else None
        states = [row["states"].get(k + "_relative_hold") for k in ("head", "upperbody")]
        row["states"]["posture_relative_hold"] = all(states) if all(type(x) is bool for x in states) else None
        for output, suffix in [("projected_near_face", "near_face"), ("projected_chin_support", "chin_support")]:
            values = [row["states"].get(s + "_" + suffix) for s in ("left", "right")]
            # The denominator is observed-hand exposure, irrespective of the
            # value. False means no observed qualifying hand in this cell;
            # nothing is asserted about an unobserved hand or actual contact.
            observed = [x for x in values if type(x) is bool]
            row["states"][output] = any(observed) if observed else None
        out.append(row)
        previous = row
    return out


def _posture_events(tracks):
    events = []
    for run, before, after in ve._state_runs(tracks, "posture_relative_hold"):
        if run[-1]["end"] - run[0]["t"] < RULES["hold_min_seconds"]:
            continue
        censored = before is None or after is None
        events.append(ve._event("relative_posture_hold_proxy", run, boundary_censored=censored))
        if after is not None:
            events.append(ve._event("relative_posture_release_proxy", [after], boundary_censored=before is None))
    for event in events:
        event.update(rule_version=VERSION, research_rule_version=VERSION, feature_family="FE09", measurement_accuracy_verified=False)
    return events


def _clip_events(events, regions):
    out = []
    for event in events:
        if not _finite(event.get("start")) or not _finite(event.get("end")) or event["end"] <= event["start"]:
            raise ValueError("Invalid visual event interval")
        for region_id, (a, b) in enumerate(regions):
            start, end = max(a, event["start"]), min(b, event["end"])
            if end > start:
                e = copy.deepcopy(event)
                e.update(start=start, end=end, region_id=region_id, duration_seconds=end-start,
                         boundary_censored=event.get("boundary_censored", False) or start > event["start"]+1e-9 or end < event["end"]-1e-9,
                         research_rule_version=VERSION, measurement_accuracy_verified=False)
                out.append(e)
    return out


def _load_sources(receipt, regions):
    selected_regions = _regions(receipt.get("regions", []))
    use_all = regions != selected_regions
    source = receipt.get("all_content", {}).get("visual_events", {}) if use_all else receipt.get("visual_events", {})
    if source.get("metadata",{}).get("rule_version") != "visual-events-1.2":
        raise ValueError("Visual-events1.2 cached artifacts required for the declared blink rules; derive_visual from existing raw artifacts first")
    paths = {k: source.get(k) for k in ("tracks_file", "gaze_tracks_file", "events_file")}
    if not all(p and Path(p).is_file() for p in paths.values()):
        raise ValueError("Complete cached visual-events tracks/gaze/events are required; derive_visual from existing raw artifacts first")
    tracks = _slice(list(read_jsonl(paths["tracks_file"])), regions)
    gaze = _slice(list(read_jsonl(paths["gaze_tracks_file"])), regions)
    events = _clip_events(list(read_jsonl(paths["events_file"])), regions)
    return tracks, gaze, events, paths, "all_content" if use_all else "selected_response"


def _default_windows(regions, seconds):
    out = []
    for region_id, (a, b) in enumerate(regions):
        start = a
        while start < b - 1e-9:
            end = min(b, (math.floor((start + 1e-9)/seconds)+1)*seconds)
            out.append(dict(start=start, end=end, region_id=region_id))
            start = end
    return out


def _windows(windows, regions, seconds):
    out = _default_windows(regions, seconds) if windows is None else copy.deepcopy(windows)
    previous = -1.
    for row in out:
        a, b = row.get("start"), row.get("end")
        if not _finite(a) or not _finite(b) or b <= a or a < previous - 1e-9:
            raise ValueError("Research visual windows must be ordered nonoverlapping positive intervals")
        region = next((i for i,(x,y) in enumerate(regions) if x <= a+1e-9 and b <= y+1e-9), None)
        if region is None:
            raise ValueError("Requested window lies outside processing regions; pass explicit whole-source regions")
        row["region_id"] = region
        previous = b
    return out


def _mean(rows, key, a, b):
    quality_key = "head_valid" if key.startswith("head_") else "gaze_valid"
    parts = [(r["features"].get(key), min(b,r["end"])-max(a,r["t"])) for r in rows
             if r["end"] > a and r["t"] < b and r.get("quality",{}).get(quality_key) is True and _finite(r["features"].get(key))]
    seconds = sum(w for _,w in parts)
    return (sum(v*w for v,w in parts)/seconds if seconds else None), seconds


def _speech_onsets(speech, valid, regions):
    # An onset at a valid-audio/region boundary is left-censored, not a known
    # speech resumption. Require a positive continuous non-speech bookend.
    return [a for a,b in speech if any(x < a-1e-6 and b <= y+1e-6 for x,y in valid)
            and any(x < a-1e-6 and b <= y+1e-6 for x,y in regions)]


def summarize(tracks, gaze, events, audio, windows, regions):
    audio_ok = audio.get("vad_status") == "complete"
    valid_audio = intersect(audio.get("valid_intervals", []), regions) if audio_ok else []
    speech = intersect(audio.get("speech_intervals", []), valid_audio)
    onsets = _speech_onsets(speech, valid_audio, regions)
    gaze_valid = _intervals(gaze, lambda r: r.get("quality",{}).get("gaze_valid") is True
                            and all(_finite(r["features"].get(k)) for k in ("gaze_yaw_deg","gaze_pitch_deg")))
    head_valid = _intervals(tracks, lambda r: r.get("quality",{}).get("head_valid") is True
                            and all(_finite(r["features"].get(k)) for k in ("head_yaw_deg","head_pitch_deg")))
    eye_valid = _intervals(tracks, lambda r: r.get("quality",{}).get("eyes_valid") is True
                           and type(r.get("states",{}).get("bilateral_closed")) is bool)
    excursion = union([[e["start"],e["end"]] for e in events if e["type"] == "gaze_excursion_candidate"])
    gaze_audio = intersect(gaze_valid, valid_audio)
    returns = [e for e in events if e["type"] == "gaze_return_candidate"]
    excursions = [e for e in events if e["type"] == "gaze_excursion_candidate"]
    # A return inherits its parent's censoring. Some upstream return events do
    # not carry boundary_censored despite an unobserved excursion onset.
    for event in returns:
        parent = next((x for x in excursions if x.get("axis") == event.get("axis") and x["region_id"] == event["region_id"] and abs(x["end"]-event["start"]) <= 1e-6), None)
        event["boundary_censored"] = bool(event.get("boundary_censored") or parent is None or parent.get("boundary_censored"))
    def event_set(types, a,b):
        return [e for e in events if e["type"] in types and a <= e["start"] < b and not e.get("boundary_censored",False)]
    results = []
    for window in windows:
        a,b = window["start"],window["end"]
        size = b-a
        f, fractions, eligible, reasons = {}, {}, {}, {}
        def put(key, value, exposure, opportunity=True, reason=None):
            fraction = min(1.,max(0.,exposure/size))
            qualified = fraction >= RULES["minimum_valid_fraction"]-1e-9 and opportunity
            f[key] = value if qualified and _finite(value) else None
            fractions[key] = fraction
            eligible[key] = bool(qualified)
            if not qualified:
                reasons[key] = reason or ("insufficient_channel_exposure" if fraction < RULES["minimum_valid_fraction"]-1e-9 else "no_complete_observed_event_opportunity")
            elif not _finite(value):
                reasons[key] = "qualified_computation_missing"
        gv = duration(intersect(gaze_valid,[[a,b]]))
        hv = duration(intersect(head_valid,[[a,b]]))
        ev = duration(intersect(eye_valid,[[a,b]]))
        for output,source,key in [("head_yaw_mean_deg",tracks,"head_yaw_deg"),("head_pitch_mean_deg",tracks,"head_pitch_deg"),
                                  ("head_speed_mean_deg_s",tracks,"head_angular_speed_deg_s"),
                                  ("model_gaze_yaw_mean_deg",gaze,"gaze_yaw_deg"),("model_gaze_pitch_mean_deg",gaze,"gaze_pitch_deg"),
                                  ("model_gaze_speed_mean_deg_s",gaze,"gaze_angular_speed_deg_s")]:
            mean,seconds = _mean(source,key,a,b)
            put(output,mean,seconds)
        joint = duration(intersect(intersect(gaze_valid,head_valid),[[a,b]]))
        put("head_gaze_joint_valid_seconds",joint,joint)
        for name,types,basis in [
                ("relative_gaze_excursion",{"gaze_excursion_candidate"},gv),
                ("relative_gaze_return",{"gaze_return_candidate"},gv),
                ("posture_relative_hold",{"relative_posture_hold_proxy"},None),
                ("posture_relative_release",{"relative_posture_release_proxy"},None),
                ("projected_near_face",{s+"_near_face_projected_candidate" for s in ("left","right")},None),
                ("projected_chin_support",{s+"_chin_support_projected_candidate" for s in ("left","right")},None),
                ("blink_completed",{"blink_candidate"},ev),
                ("sustained_closure",{"prolonged_eye_closure_candidate"},ev)]:
            selected = event_set(types,a,b)
            if basis is None:
                state = "posture_relative_hold" if name.startswith("posture_") else name
                basis = duration(intersect(_intervals(tracks,lambda r: type(r["states"].get(state)) is bool),[[a,b]]))
            put(name+"_count",len(selected),basis)
            if name == "relative_gaze_excursion":
                put("relative_gaze_excursion_duration_mean_s",statistics.mean(e["duration_seconds"] for e in selected) if selected else None,basis,bool(selected))
            if name == "blink_completed":
                put("blink_rate_per_valid_minute",len(selected)*60/basis if basis else None,basis)
                put("blink_duration_mean_s",statistics.mean(e["duration_seconds"] for e in selected) if selected else None,basis,bool(selected))
        put("relative_gaze_excursion_occupancy",duration(intersect(excursion,intersect(gaze_valid,[[a,b]])))/gv if gv else None,gv)
        for tag,phase in [("vad",intersect(gaze_audio,speech)),("nonvad",[] )]:
            if tag == "nonvad":
                phase = []
                for x,y in intersect(gaze_audio,[[a,b]]):
                    cursor=x
                    for l,r in intersect(speech,[[x,y]]):
                        if l>cursor:phase.append([cursor,l])
                        cursor=r
                    if cursor<y:phase.append([cursor,y])
            total = duration(intersect(phase,[[a,b]]))
            valid = duration(intersect(gaze_audio,[[a,b]]))
            put("relative_gaze_excursion_during_"+tag+"_fraction",duration(intersect(excursion,intersect(phase,[[a,b]])))/total if total else None,
                valid,total>0,"no_vad_phase_opportunity" if not total else None)
        for prefix,types in [("excursion",{"gaze_excursion_candidate"}),("return",{"gaze_return_candidate"})]:
            lags=[]
            for event in event_set(types,a,b):
                t=event["start"]
                next_onset=next((s for s in onsets if t <= s <= t+RULES["speech_onset_search_horizon_seconds"]
                                 and s < regions[event["region_id"]][1]
                                 and duration(intersect(gaze_audio,[[t,s+1e-6]])) >= s-t),None)
                if next_onset is not None:lags.append(next_onset-t)
            valid=duration(intersect(gaze_audio,[[a,b]]))
            put("relative_gaze_"+prefix+"_to_next_vad_onset_mean_s",statistics.mean(lags) if lags else None,valid,bool(lags))
        for output,state in [("head_relative_hold_fraction","head_relative_hold"),("upperbody_relative_hold_fraction","upperbody_relative_hold"),
                             ("posture_relative_hold_fraction","posture_relative_hold"),("projected_near_face_fraction","projected_near_face"),
                             ("projected_chin_support_fraction","projected_chin_support"),("bilateral_closed_fraction","bilateral_closed")]:
            valid=duration(intersect(_intervals(tracks,lambda r:type(r["states"].get(state)) is bool),[[a,b]]))
            positive=duration(intersect(_intervals(tracks,lambda r:r["states"].get(state) is True),[[a,b]]))
            put(output,positive/valid if valid else None,valid)
        # Exposure itself is a diagnostic measurement, not a blink absence claim.
        source=duration(intersect(_intervals(tracks,lambda r:True),[[a,b]]))
        put("valid_bilateral_eye_seconds",ev,source)
        for name,(_,reason,_) in UNAVAILABLE.items():put(name,None,0,False,reason)
        for name in FEATURE_DEFINITIONS:
            if name not in f:raise RuntimeError("Unimplemented research visual feature: "+name)
        results.append({**window,"features":f,"valid_fraction":fractions,"qualification":eligible,
                        "qualification_reasons":reasons,"missing_reasons":{k:v for k,v in reasons.items() if f[k] is None},
                        "rule_version":VERSION})
    return results


def derive_research_visual(receipt: dict, output_dir: Path, *, windows=None,
                           window_seconds=5.0, regions=None) -> dict:
    """Derive on full regions before aggregation; preserve exact caller windows.

    Default uses selected receipt regions. Whole-recording callers pass explicit
    regions and whole-source windows; cached all_content tracks are then reused.
    Audio-derived phases are VAD activity, not attributed speaker/reading phases.
    """
    if not _finite(window_seconds) or window_seconds <= 0:
        raise ValueError("window_seconds must be positive and finite")
    regions=_regions(receipt.get("regions",[]) if regions is None else regions)
    selected_windows=_windows(windows,regions,window_seconds)
    output_dir=Path(output_dir)
    result={"status":"unavailable","windows_file":None,"events_file":None,"tracks_file":None,
            "metadata":{"rule_version":VERSION,"rules":RULES,"regions":regions,"window_count":len(selected_windows),
                        "feature_families":{k:v["family"] for k,v in FEATURE_DEFINITIONS.items()},
                        "feature_definitions":FEATURE_DEFINITIONS,"measurement_accuracy_verified":False,
                        "target_gaze_mapping_available":False,"pupil_measurement_available":False,
                        "coordinate_policy":"Separate camera-relative OpenFace gaze and MediaPipe matrix head angles; no eye-in-head subtraction or contribution ratio.",
                        "phase_policy":"Detected speech and valid-audio non-VAD only; no attributed speaker, question, preparation or reading labels.",
                        "event_policy":"Uncensored completed events only in counts; axis/side events are distinct, occupancy uses interval union; event onset assigned once.",
                        "qualification_policy":"Channel exposure and complete event/phase opportunity declared separately from computed value. Zero is allowed only for qualified event-count channels.",
                        "audio_vad_status":receipt.get("audio",{}).get("vad_status"),
                        "audio_phase_input_sha256":hashlib.sha256(json.dumps({k:receipt.get("audio",{}).get(k) for k in ("vad_status","valid_intervals","speech_intervals")},sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest(),
                        "coverage":{}},
            "warnings":["All visual events and thresholds are unvalidated engineering candidates, not thinking or reading labels.",
                        "Target-relative withdrawal, eye-in-head transformation, physical contact/support and pupillometry remain unavailable.",
                        "VAD may include prompts/background voices and does not define utterance, interlocutor or semantic-answer boundaries.",
                        "Postural holds describe only assessed head/nose-shoulder motion; flat tracks do not establish a relative hold or stillness of occluded limbs."]}
    try:
        source_receipt,source_regions=receipt,regions
        recovery=receipt.get("source_timing_recovery")
        masked=[]
        if recovery:
            if (recovery.get("policy")!="exact-duplicate-video-PTS-quarantine-v1"
                    or recovery.get("source_sha256")!=receipt.get("source",{}).get("sha256")):
                raise ValueError("Visual timing quarantine is not bound to this source")
            masked=_regions(recovery.get("masked_visual_windows",[]))
            if not masked:raise ValueError("Visual timing quarantine needs explicit source intervals")
            source_regions=[]
            for a,b in regions:
                cursor=a
                for x,y in masked:
                    if y<=cursor or x>=b:continue
                    if x>cursor:source_regions.append([cursor,min(x,b)])
                    cursor=max(cursor,y)
                if cursor<b:source_regions.append([cursor,b])
            if not source_regions:raise ValueError("No visual source exposure remains outside quarantine")
            # Recompute rule states from saved neural outputs on the surviving
            # intervals. Clipping old event summaries alone would retain motion
            # references or event histories learned inside the quarantined span.
            safe=ve.derive_visual(receipt["visual"],receipt["openface"],output_dir/"timing_safe_visual_events",source_regions)
            if safe.get("status") not in {"complete","ok"}:
                raise ValueError("Timing-safe visual-event recomputation did not finish")
            source_receipt={**receipt,"regions":source_regions,"visual_events":safe,
                            "all_content":{**receipt.get("all_content",{}),"visual_events":safe}}
            result["metadata"]["source_timing_recovery"]={**recovery,"usable_visual_regions":source_regions,
                                                           "event_and_motion_references_recomputed":True}
            result["warnings"].append("Declared source timestamp ambiguity is quarantined from visual measurements; audio keeps its independent gates.")
        tracks,gaze,events,paths,scope=_load_sources(source_receipt,source_regions)
        tracks=posture_tracks(tracks)
        events+=_posture_events(tracks)
        rows=summarize(tracks,gaze,events,receipt.get("audio",{}),selected_windows,regions)
        if masked:
            for row in rows:
                if any(row["start"]<b and a<row["end"] for a,b in masked):
                    for name in FEATURE_DEFINITIONS:
                        row["features"][name]=None
                        row["qualification"][name]=False
                        if name not in UNAVAILABLE:
                            row["qualification_reasons"][name]="source_visual_timestamp_quarantine"
                            row["missing_reasons"][name]="source_visual_timestamp_quarantine"
            scope="source_timing_quarantine_recomputed_from_saved_neural_outputs"
        for key,name,data in [("windows_file","research_visual_windows.jsonl.gz",rows),
                              ("events_file","research_visual_events.jsonl.gz",events),
                              ("tracks_file","research_visual_tracks.jsonl.gz",tracks)]:
            result[key]=str((output_dir/name).resolve());write_jsonl(result[key],data)
        coverage={}
        for name in FEATURE_DEFINITIONS:
            qualifying=sum(r["qualification"][name] for r in rows)
            present=sum(_finite(r["features"][name]) for r in rows)
            coverage[name]={"all_windows":len(rows),"qualifying_windows":qualifying,"available_windows":present,
                            "available_fraction_all":present/len(rows) if rows else None,
                            "completion_fraction_qualifying":sum(r["qualification"][name] and _finite(r["features"][name]) for r in rows)/qualifying if qualifying else None}
        result["metadata"].update(coverage=coverage,source_scope=scope,source_artifacts={k:{"path":str(p),"sha256":sha256(p)} for k,p in paths.items()},
                                  source_visual_rule_version=receipt.get("visual_events",{}).get("metadata",{}).get("rule_version"),
                                  visual_sample_count=len(tracks),gaze_sample_count=len(gaze),event_count=len(events))
        result["status"]="complete" if tracks or gaze else "unavailable"
    except (OSError,ValueError,KeyError,TypeError) as exc:
        result["status"]="failed";result["metadata"]["error"]=f"{type(exc).__name__}: {exc}"
    write_json(output_dir/"research_visual_result.json",result)
    return result
