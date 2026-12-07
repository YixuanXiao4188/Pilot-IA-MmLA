"""Versioned, quality-gated visual event candidates derived from model tracks.

These rules describe projected measurements. They do not infer intent, attention,
physical contact, writing, emotion, or tool use. Missing exposure is never zero
behavior. Events are detected before window aggregation and never bridge gaps.
"""
from __future__ import annotations

import math
from pathlib import Path
import statistics
from .common import read_jsonl, write_json, write_jsonl

RULE_VERSION = "visual-events-1.2"
RULES = {
    "eye_blink_score_close": .55, "eye_blink_score_open": .35,
    "eyelid_ear_close": .17, "eyelid_ear_open": .21,
    "eyelid_ear_valid_range": [0., .8],
    "minimum_eye_width_pixels": 8., "eye_max_abs_head_yaw_deg": 45.,
    "eye_max_abs_head_pitch_deg": 35., "eye_max_abs_head_roll_deg": 45.,
    "blink_duration_seconds": [.06, .8], "wink_duration_seconds": [.1, 2.],
    "blink_max_unilateral_transition_seconds": .1,
    "prolonged_eye_closure_min_seconds": .8, "event_rate_min_valid_fraction": .8,
    "head_excursion_enter_deg": 15., "head_excursion_exit_deg": 8.,
    "head_excursion_min_seconds": .3, "gaze_excursion_enter_deg": 15.,
    "gaze_excursion_exit_deg": 7., "gaze_excursion_min_seconds": .2,
    "baseline_prefix_seconds": 2., "baseline_min_valid_seconds": .5,
    "head_cycle_enter_deg": 6., "head_cycle_return_deg": 3.,
    "head_cycle_duration_seconds": [.25, 2.5],
    "head_stillness_max_deg_s": 3., "head_stillness_min_seconds": .75,
    "gaze_stillness_max_deg_s": 5., "gaze_stillness_min_seconds": .4,
    "gaze_shift_min_deg_s": 40., "gaze_shift_min_seconds": .1,
    "pose_min_presence_visibility": .5, "handedness_min_score": .7,
    "hand_max_diagonals_per_second": 3., "hand_match_margin_diagonals": .03,
    "near_face_max_face_widths": .12, "near_mouth_max_face_widths": .12,
    "near_chin_max_face_widths": .15, "proximity_min_seconds": .2,
    "chin_support_min_seconds": .75, "chin_support_max_shoulder_widths_s": .15,
    "chin_support_max_image_diagonals_s": .05,
    "shoulder_tilt_excursion_deg": 10., "posture_lateral_shift_shoulder_widths": .2,
    "posture_vertical_shift_shoulder_widths": .15, "posture_min_seconds": .5,
    "maximum_time_adjacency_error_seconds": 1e-6,
}
EYES = {"left": (263, 362, 385, 380, 386, 374),
        "right": (33, 133, 160, 144, 159, 145)}
MOUTH = (13, 14, 61, 291, 78, 308)
OVAL = (10, 152, 234, 454, 93, 323, 172, 397)


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def contiguous(a, b):
    return (a is not None and a.get("region_id") == b.get("region_id")
            and abs(a["end"] - b["t"]) <= RULES["maximum_time_adjacency_error_seconds"])


def _pixel(p, w, h, confidence=False):
    if not isinstance(p, dict) or not all(finite(p.get(k)) for k in ("x", "y", "z")):
        return None
    if not (0 < p["x"] < 1 and 0 < p["y"] < 1):
        return None
    if confidence and not all(finite(p.get(k)) and p[k] >= RULES["pose_min_presence_visibility"]
                              for k in ("presence", "visibility")):
        return None
    return p["x"] * w, p["y"] * h


def eyelid_ear(points, side, width, height):
    """Aspect-corrected six-point eye aspect ratio; no iris/gaze approximation."""
    try:
        a, b, c, d, e, f = [_pixel(points[i], width, height) for i in EYES[side]]
        if any(p is None for p in (a, b, c, d, e, f)):
            return None
        horizontal = math.dist(a, b)
        if horizontal < RULES["minimum_eye_width_pixels"]:
            return None
        ear = (math.dist(c, d) + math.dist(e, f)) / (2 * horizontal)
        # Fully closed lids can legitimately coincide. Distinct, sufficiently
        # wide eye corners and finite in-frame landmarks already establish the
        # geometry; a tiny/zero vertical aperture is evidence, not missingness.
        return ear if math.isfinite(ear) and RULES["eyelid_ear_valid_range"][0] <= ear <= RULES["eyelid_ear_valid_range"][1] else None
    except (IndexError, TypeError):
        return None


def eye_state(score, ear, previous=None):
    """Agreement and hysteresis; contradictory model/geometry is missing."""
    if not finite(score) or not 0 <= score <= 1 or not finite(ear):
        return None
    close_s, open_s = RULES["eye_blink_score_close"], RULES["eye_blink_score_open"]
    close_e, open_e = RULES["eyelid_ear_close"], RULES["eyelid_ear_open"]
    if (score >= close_s and ear >= open_e) or (score <= open_s and ear <= close_e):
        return None
    if score >= close_s and ear <= close_e:
        return True
    if score <= open_s and ear >= open_e:
        return False
    return previous


def _angle(a, vertex, b):
    u, v = [a[i] - vertex[i] for i in range(2)], [b[i] - vertex[i] for i in range(2)]
    denominator = math.hypot(*u) * math.hypot(*v)
    return math.degrees(math.acos(max(-1., min(1., sum(x*y for x, y in zip(u,v))/denominator)))) if denominator > 1 else None


class HandTracker:
    """Conservative handedness + displacement association, never array-index ID."""
    def __init__(self):
        self.previous = {}
        self.generations = {"left": 0, "right": 0}

    def reset(self):
        self.previous = {}

    def update(self, raw, row):
        w, h = raw["image_width"], raw["image_height"]
        diagonal = math.hypot(w, h)
        landmarks, categories = raw.get("hand_landmarks", []), raw.get("handedness", [])
        candidates, seen = [], {}
        for index, hand in enumerate(landmarks):
            group = categories[index] if index < len(categories) else []
            top = max(group, key=lambda x: x.get("score") or -1, default={})
            side, score = str(top.get("category_name", "")).lower(), top.get("score")
            pixels = [_pixel(p, w, h) for p in hand]
            valid = (side in self.generations and finite(score) and score >= RULES["handedness_min_score"]
                     and len(pixels) == 21 and all(p is not None for p in pixels)
                     and raw.get("face_count", 0) <= 1 and raw.get("pose_count", 0) <= 1)
            seen[side] = seen.get(side, 0) + 1
            candidates.append((index, side, score, pixels, valid))
        current, output = {}, []
        for index, side, score, pixels, valid in candidates:
            entry = {"source_hand_index": index, "handedness": side, "handedness_score": score,
                     "track_id": None, "valid": bool(valid and seen[side] == 1),
                     "speed": None, "acceleration": None, "scale_basis": None,
                     "min_face_distance_face_widths": None, "min_mouth_distance_face_widths": None,
                     "min_chin_distance_face_widths": None, "near_face": None,
                     "near_mouth": None, "chin_support": None}
            if not entry["valid"]:
                entry["quality_reason"] = "ambiguous_handedness_clipping_or_person_identity"
                output.append(entry)
                continue
            center = tuple(sum(pixels[i][axis] for i in (0, 5, 9, 13, 17)) / 5 for axis in range(2))
            shoulders = raw.get("shoulders_valid") and finite(raw.get("shoulder_width_pixels")) and raw["shoulder_width_pixels"] > 2
            scale = raw["shoulder_width_pixels"] if shoulders else diagonal
            midpoint = raw.get("shoulder_midpoint_pixels") if shoulders else [0., 0.]
            if not isinstance(midpoint, (list, tuple)) or len(midpoint) != 2 or not all(finite(x) for x in midpoint):
                shoulders, scale, midpoint = False, diagonal, [0., 0.]
            basis = "shoulder_width" if shoulders else "image_diagonal"
            position = tuple((center[i] - midpoint[i]) / scale for i in range(2))
            previous = self.previous.get(side)
            match = previous is not None and contiguous(previous, row)
            dt = row["t"] - previous["t"] if match else None
            if match and (dt <= 0 or math.dist(center, previous["center"]) / diagonal > RULES["hand_max_diagonals_per_second"] * dt + RULES["hand_match_margin_diagonals"]):
                match = False
                entry["quality_reason"] = "implausible_displacement_new_track"
            if not match:
                self.generations[side] += 1
            entry.update(track_id=f"{side}_{self.generations[side]}", scale_basis=basis,
                         palm_center_pixels=center, relative_position=position)
            velocity = None
            if match and previous["basis"] == basis:
                velocity = tuple((position[i] - previous["position"][i]) / dt for i in range(2))
                entry["speed"] = math.hypot(*velocity)
                if previous.get("velocity") is not None:
                    entry["acceleration"] = math.dist(velocity, previous["velocity"]) / dt
            if raw.get("face_valid") and len(raw.get("face_landmarks", [])) == 1:
                face = raw["face_landmarks"][0]
                face_pixels = [_pixel(p, w, h) for p in face]
                if len(face_pixels) >= 478 and all(p is not None for p in face_pixels):
                    face_width = max(p[0] for p in face_pixels) - min(p[0] for p in face_pixels)
                    if face_width >= 16:
                        def distance(indices):
                            return min(math.dist(hand_point, face_pixels[i]) for hand_point in pixels for i in indices) / face_width
                        fd, md, cd = distance(range(len(face_pixels))), distance(MOUTH), distance((152,))
                        entry.update(min_face_distance_face_widths=fd, min_mouth_distance_face_widths=md,
                                     min_chin_distance_face_widths=cd,
                                     near_face=fd <= RULES["near_face_max_face_widths"],
                                     near_mouth=md <= RULES["near_mouth_max_face_widths"])
                        max_speed = RULES["chin_support_max_shoulder_widths_s"] if shoulders else RULES["chin_support_max_image_diagonals_s"]
                        entry["chin_support"] = (cd <= RULES["near_chin_max_face_widths"]
                            and center[1] >= face_pixels[152][1] and entry["speed"] <= max_speed) if entry["speed"] is not None else None
            current[side] = {**row, "center": center, "position": position, "basis": basis,
                             "velocity": velocity}
            output.append(entry)
        self.previous = current
        return output


def _region_rows(rows, regions):
    previous = -math.inf
    ordered = sorted([float(a), float(b)] for a, b in regions)
    for a, b in ordered:
        if not all(math.isfinite(x) for x in (a, b)) or a < 0 or b <= a or a < previous - 1e-9:
            raise ValueError("Visual-event regions must be finite, positive and nonoverlapping")
        previous = b
    index = 0
    for raw in rows:
        t, end = raw.get("t"), raw.get("end")
        if not finite(t) or not finite(end) or end <= t:
            raise ValueError("Invalid visual source interval")
        while index < len(ordered) and ordered[index][1] <= t:
            index += 1
        j = index
        while j < len(ordered) and ordered[j][0] < end:
            a, b = ordered[j]
            if min(end, b) > max(t, a):
                yield raw, {"t": max(t, a), "end": min(end, b), "region_id": j}
            j += 1


def reduce_visual(rows, regions):
    tracks, previous = [], None
    eyes = {"left": None, "right": None}
    hands = HandTracker()
    previous_arm = {}
    for raw, row in _region_rows(rows, regions):
        if previous is not None and row["t"] < previous["end"] - 1e-6:
            raise ValueError("Visual source samples overlap or are unsorted")
        adjacent = contiguous(previous, row)
        if not adjacent:
            eyes = {"left": None, "right": None}
            hands.reset()
            previous_arm = {}
        f, q, s = {}, {}, {}
        row.update(features=f, quality=q, states=s)
        w, h = raw.get("image_width", 0), raw.get("image_height", 0)
        q["face_valid"] = raw.get("face_valid") is True
        q["head_valid"] = raw.get("head_pose_valid") is True and all(finite(raw.get(f"head_{axis}_deg")) for axis in ("pitch", "yaw", "roll"))
        q["shoulders_valid"] = raw.get("shoulders_valid") is True
        for key in ("head_pitch_deg", "head_yaw_deg", "head_roll_deg", "head_relative_shoulder_x", "head_relative_shoulder_y", "shoulder_tilt_deg"):
            value = raw.get(key)
            quality = q["head_valid"] if key in ("head_pitch_deg", "head_yaw_deg", "head_roll_deg") else q["shoulders_valid"] and (q["face_valid"] if key.startswith("head_relative") else True)
            f[key] = value if quality and finite(value) else None
        f["head_angular_speed_deg_s"] = None
        if adjacent and q["head_valid"] and previous["quality"]["head_valid"]:
            dt = row["t"] - previous["t"]
            f["head_angular_speed_deg_s"] = math.sqrt(sum(((f[f"head_{axis}_deg"] - previous["features"][f"head_{axis}_deg"] + 180) % 360 - 180) ** 2 for axis in ("pitch", "yaw", "roll"))) / dt if dt > 0 else None
        pose_ok = q["head_valid"] and abs(f["head_yaw_deg"]) <= RULES["eye_max_abs_head_yaw_deg"] and abs(f["head_pitch_deg"]) <= RULES["eye_max_abs_head_pitch_deg"] and abs(f["head_roll_deg"]) <= RULES["eye_max_abs_head_roll_deg"]
        face = raw.get("face_landmarks", [])
        face = face[0] if len(face) == 1 else []
        shapes = raw.get("face_blendshapes", [])
        shapes = {x.get("category_name"): x.get("score") for x in shapes[0]} if len(shapes) == 1 else {}
        for side in ("left", "right"):
            ear = eyelid_ear(face, side, w, h) if q["face_valid"] and pose_ok else None
            score = shapes.get("eyeBlink" + side.title())
            state = eye_state(score, ear, eyes[side]) if pose_ok else None
            f[side + "_eye_ear"] = ear
            f[side + "_eye_blink_score"] = score if q["face_valid"] and pose_ok and finite(score) else None
            s[side + "_eye_closed"] = state
            q[side + "_eye_valid"] = state is not None
            eyes[side] = state
        left, right = s["left_eye_closed"], s["right_eye_closed"]
        q["eyes_valid"] = left is not None and right is not None
        s["both_eyes_open"] = left is False and right is False if q["eyes_valid"] else None
        s["bilateral_closed"] = left is True and right is True if q["eyes_valid"] else None
        s["left_wink"] = left is True and right is False if q["eyes_valid"] else None
        s["right_wink"] = right is True and left is False if q["eyes_valid"] else None
        s["head_still"] = f["head_angular_speed_deg_s"] <= RULES["head_stillness_max_deg_s"] if finite(f["head_angular_speed_deg_s"]) else None
        poses = raw.get("pose_landmarks", [])
        pose = poses[0] if len(poses) == 1 else []
        for side, indices in (("left", (11, 13, 15)), ("right", (12, 14, 16))):
            points = [_pixel(pose[i], w, h, True) for i in indices] if len(pose) >= 17 else [None] * 3
            valid = all(p is not None for p in points) and q["shoulders_valid"] and finite(raw.get("shoulder_width_pixels"))
            q[side + "_arm_valid"] = valid
            for key in ("elbow_angle_deg", "upper_arm_angle_from_down_deg", "wrist_relative_shoulder_x", "wrist_relative_shoulder_y", "wrist_speed_shoulder_widths_s", "wrist_acceleration_shoulder_widths_s2"):
                f[side + "_" + key] = None
            if valid:
                shoulder, elbow, wrist = points
                scale = raw["shoulder_width_pixels"]
                position = tuple((wrist[i] - shoulder[i]) / scale for i in range(2))
                f[side + "_elbow_angle_deg"] = _angle(shoulder, elbow, wrist)
                f[side + "_upper_arm_angle_from_down_deg"] = math.degrees(math.atan2(elbow[0] - shoulder[0], elbow[1] - shoulder[1]))
                f[side + "_wrist_relative_shoulder_x"], f[side + "_wrist_relative_shoulder_y"] = position
                prev, velocity = previous_arm.get(side), None
                if prev is not None and adjacent:
                    dt = row["t"] - prev["t"]
                    if dt > 0:
                        velocity = tuple((position[i] - prev["position"][i]) / dt for i in range(2))
                        f[side + "_wrist_speed_shoulder_widths_s"] = math.hypot(*velocity)
                        if prev.get("velocity") is not None:
                            f[side + "_wrist_acceleration_shoulder_widths_s2"] = math.dist(velocity, prev["velocity"]) / dt
                previous_arm[side] = {"t": row["t"], "position": position, "velocity": velocity}
            else:
                previous_arm.pop(side, None)
        row["hands"] = hands.update(raw, row) if w > 0 and h > 0 else []
        for side in ("left", "right"):
            hand = next((x for x in row["hands"] if x["valid"] and x["handedness"] == side), {})
            q[side + "_hand_valid"] = bool(hand)
            for basis, suffix in (("shoulder_width", "shoulder_widths"), ("image_diagonal", "image_diagonals")):
                f[f"{side}_hand_speed_{suffix}_s"] = hand.get("speed") if hand.get("scale_basis") == basis else None
                f[f"{side}_hand_acceleration_{suffix}_s2"] = hand.get("acceleration") if hand.get("scale_basis") == basis else None
            for state in ("near_face", "near_mouth", "chin_support"):
                s[side + "_" + state] = hand.get(state)
        tracks.append(row)
        previous = row
    return tracks


def _state_runs(rows, key):
    run, before, previous = [], None, None
    for row in rows:
        state = row["states"].get(key)
        adjacent = contiguous(previous, row)
        if adjacent and any(key == side + "_" + state_name for side in ("left", "right") for state_name in ("near_face", "near_mouth", "chin_support")):
            side = key.split("_", 1)[0]
            old_id = next((h.get("track_id") for h in previous.get("hands", []) if h.get("handedness") == side and h.get("valid")), None)
            new_id = next((h.get("track_id") for h in row.get("hands", []) if h.get("handedness") == side and h.get("valid")), None)
            adjacent = old_id is not None and old_id == new_id
        if run and (not adjacent or state is not True):
            yield run, before, row if adjacent and state is not None else None
            run, before = [], None
        if state is True:
            if not run:
                before = previous if adjacent and previous["states"].get(key) is False else None
            run.append(row)
        previous = row
    if run:
        yield run, before, None


def _event(kind, run, **extra):
    return {"type": kind, "start": run[0]["t"], "end": run[-1]["end"],
            "duration_seconds": run[-1]["end"] - run[0]["t"],
            "region_id": run[0]["region_id"], "candidate": True, "rule_version": RULE_VERSION, **extra}


def closure_events(rows):
    """Confirm observed episodes with bounded asynchronous eyelid transitions.

    An episode runs from the first observed eye closure to the first observed
    both-open frame, and must contain a bilateral-closed core. Every source cell
    and both eyelid states must be valid/contiguous. Unilateral-only prefix,
    suffix and internal transitions each may last at most100ms. Multiple cores
    inside one such episode produce one candidate; any both-open cell separates
    episodes. No interpolation or missing-state bridging is performed.
    """
    prepared = []
    for row in rows:
        states = row.get("states", {})
        left, right = states.get("left_eye_closed"), states.get("right_eye_closed")
        valid = (row.get("quality", {}).get("eyes_valid") is True
                 and type(left) is bool and type(right) is bool)
        copied = {**row, "states": dict(states)}
        copied["states"]["_any_eye_closed"] = (left or right) if valid else None
        copied["states"]["_unilateral_only"] = (left != right) if valid else None
        prepared.append(copied)
    events = []
    maximum = RULES["blink_max_unilateral_transition_seconds"]
    for episode, before, after in _state_runs(prepared, "_any_eye_closed"):
        cores = [run for run, _, _ in _state_runs(episode, "bilateral_closed")]
        if not cores:
            continue
        core_intervals = [[run[0]["t"], run[-1]["end"]] for run in cores]
        unilateral = [run for run, _, _ in _state_runs(episode, "_unilateral_only")]
        transition_durations = [run[-1]["end"] - run[0]["t"] for run in unilateral]
        left_censored = not (before and before["states"].get("both_eyes_open") is True)
        right_censored = not (after and after["states"].get("both_eyes_open") is True)
        transition_ok = all(dt <= maximum + 1e-6 for dt in transition_durations)
        complete = not left_censored and not right_censored and transition_ok
        details = {
            "bilateral_core_intervals": core_intervals,
            "bilateral_core_count": len(cores),
            "bilateral_core_seconds": sum(b-a for a,b in core_intervals),
            "onset_unilateral_seconds": max(0., core_intervals[0][0]-episode[0]["t"]),
            "offset_unilateral_seconds": max(0., episode[-1]["end"]-core_intervals[-1][1]),
            "maximum_unilateral_transition_seconds": max(transition_durations, default=0.),
            "left_censored": left_censored, "right_censored": right_censored,
            "bookending_rule": "observed_both_open_via_contiguous_valid_unilateral_transitions_le_100ms",
        }
        for core in cores:
            dt = core[-1]["end"] - core[0]["t"]
            if dt > RULES["prolonged_eye_closure_min_seconds"]:
                events.append(_event("prolonged_eye_closure_candidate", core,
                                     boundary_censored=not complete, **details))
        dt = episode[-1]["end"] - episode[0]["t"]
        lower, upper = RULES["blink_duration_seconds"]
        if complete and lower-1e-9 <= dt <= upper+1e-9:
            events.append(_event("blink_candidate", episode, boundary_censored=False, **details))
        elif not complete:
            reason = ("unilateral_transition_exceeds_100ms" if not transition_ok
                      else "missing_or_unobserved_both_open_boundary")
            for core in cores:
                events.append(_event("censored_bilateral_closed_interval", core,
                                     boundary_censored=True, censor_reason=reason, **details))
        elif not any(run[-1]["end"]-run[0]["t"] > RULES["prolonged_eye_closure_min_seconds"] for run in cores):
            # Keep fully observed closures outside the frozen blink duration
            # range inspectable without promoting them to blinks or winks.
            events.append(_event("bilateral_closure_episode_candidate", episode,
                                 boundary_censored=False, outside_blink_duration_range=True, **details))
    # Preserve the stricter standalone wink rules. Unilateral transition
    # fragments remain explicitly censored; they are not confirmed winks.
    for state, kind in (("left_wink", "left_wink_candidate"), ("right_wink", "right_wink_candidate")):
        for run, before, after in _state_runs(rows, state):
            dt = run[-1]["end"] - run[0]["t"]
            bookended = bool(before and after and before["states"].get("both_eyes_open") is True
                              and after["states"].get("both_eyes_open") is True)
            lower, upper = RULES["wink_duration_seconds"]
            if bookended and lower-1e-9 <= dt <= upper+1e-9:
                events.append(_event(kind, run, boundary_censored=False))
            elif not bookended:
                events.append(_event("censored_"+state+"_interval", run, boundary_censored=True))
    return sorted(events, key=lambda event: (event["start"], event["type"]))


def _baseline(rows, feature):
    values = []
    if not rows:
        return None
    end = rows[0]["t"] + RULES["baseline_prefix_seconds"]
    exposure = 0.
    for row in rows:
        value = row["features"].get(feature)
        if row["t"] >= end:
            break
        if finite(value):
            weight = min(row["end"], end) - row["t"]
            values.append((value, weight))
            exposure += weight
    if exposure < RULES["baseline_min_valid_seconds"]:
        return None
    cumulative = 0.
    for value, weight in sorted(values):
        cumulative += weight
        if cumulative >= exposure / 2:
            return value
    return None


def excursions(rows, feature, kind, enter, leave, minimum, *, maximum=None):
    """Hysteretic excursions against each contiguous segment's initial baseline."""
    events, segment = [], []
    def process(part):
        baseline = _baseline(part, feature)
        if baseline is None:
            return
        active, direction, peak = [], None, 0.
        last_inside = None
        for row in part:
            value = row["features"].get(feature)
            if not finite(value):
                if active and active[-1]["end"] - active[0]["t"] >= minimum:
                    events.append(_event(kind, active, axis=feature, baseline=baseline, peak_deviation=peak, returned=False, boundary_censored=True))
                active, last_inside = [], None
                continue
            deviation = value - baseline
            if not active and abs(deviation) >= enter:
                active, direction, peak = [row], (1 if deviation > 0 else -1), abs(deviation)
                continue
            if active:
                if abs(deviation) <= leave:
                    duration = active[-1]["end"] - active[0]["t"]
                    if duration >= minimum and (maximum is None or duration <= maximum):
                        events.append(_event(kind, active, axis=feature, baseline=baseline, peak_deviation=peak,
                                             direction=direction, returned=True, boundary_censored=last_inside is None))
                        events.append(_event(kind.replace("excursion", "return") if "excursion" in kind else kind + "_return", [row], axis=feature, baseline=baseline))
                    active = []
                    last_inside = row
                else:
                    active.append(row)
                    peak = max(peak, abs(deviation))
            else:
                last_inside = row
        if active and active[-1]["end"] - active[0]["t"] >= minimum:
            events.append(_event(kind, active, axis=feature, baseline=baseline, peak_deviation=peak, direction=direction, returned=False, boundary_censored=True))
    previous = None
    for row in rows:
        if previous is not None and not contiguous(previous, row):
            process(segment)
            segment = []
        segment.append(row)
        previous = row
    process(segment)
    return events


def build_events(tracks, gaze):
    events = closure_events(tracks)
    for axis in ("pitch", "yaw"):
        feature = f"head_{axis}_deg"
        events.extend(excursions(tracks, feature, "head_excursion_candidate", RULES["head_excursion_enter_deg"], RULES["head_excursion_exit_deg"], RULES["head_excursion_min_seconds"]))
        cycles = excursions(tracks, feature, "nod_candidate" if axis == "pitch" else "shake_candidate",
                            RULES["head_cycle_enter_deg"], RULES["head_cycle_return_deg"],
                            RULES["head_cycle_duration_seconds"][0], maximum=RULES["head_cycle_duration_seconds"][1])
        events.extend(event for event in cycles if event.get("returned") and not event.get("boundary_censored"))
    for feature in ("gaze_yaw_deg", "gaze_pitch_deg"):
        events.extend(excursions(gaze, feature, "gaze_excursion_candidate", RULES["gaze_excursion_enter_deg"], RULES["gaze_excursion_exit_deg"], RULES["gaze_excursion_min_seconds"]))
    for key, kind, minimum in (("gaze_still", "coarse_gaze_stillness_candidate", RULES["gaze_stillness_min_seconds"]),
                               ("gaze_shift", "coarse_gaze_shift_candidate", RULES["gaze_shift_min_seconds"])):
        for run, before, after in _state_runs(gaze, key):
            if run[-1]["end"] - run[0]["t"] >= minimum:
                events.append(_event(kind, run, boundary_censored=before is None or after is None))
    for feature, threshold, kind in (("shoulder_tilt_deg", RULES["shoulder_tilt_excursion_deg"], "shoulder_tilt_excursion_candidate"),
            ("head_relative_shoulder_x", RULES["posture_lateral_shift_shoulder_widths"], "lateral_posture_excursion_candidate"),
            ("head_relative_shoulder_y", RULES["posture_vertical_shift_shoulder_widths"], "vertical_posture_excursion_candidate")):
        events.extend(excursions(tracks, feature, kind, threshold, threshold / 2, RULES["posture_min_seconds"]))
    for key, kind, minimum in [("head_still", "head_stillness_candidate", RULES["head_stillness_min_seconds"])] + [
            (side + "_" + state, side + "_" + state + "_projected_candidate", RULES["chin_support_min_seconds"] if state == "chin_support" else RULES["proximity_min_seconds"])
            for side in ("left", "right") for state in ("near_face", "near_mouth", "chin_support")]:
        for run, before, after in _state_runs(tracks, key):
            if run[-1]["end"] - run[0]["t"] >= minimum:
                events.append(_event(kind, run, boundary_censored=before is None or after is None))
    return sorted(events, key=lambda x: (x["start"], x["type"]))


def _moments(rows, key, start, end):
    values = [(row["features"].get(key), max(0., min(end, row["end"]) - max(start, row["t"])))
              for row in rows if row["end"] > start and row["t"] < end and finite(row["features"].get(key))]
    total = sum(weight for _, weight in values)
    if total <= 0:
        return None, None, None, 0.
    mean = sum(value * weight for value, weight in values) / total
    return mean, math.sqrt(sum(weight * (value - mean) ** 2 for value, weight in values) / total), max(v for v, _ in values) - min(v for v, _ in values), total


def _state_exposure(rows, key, start, end):
    total = closed = 0.
    for row in rows:
        if row["states"].get(key) is not None:
            overlap = max(0., min(end, row["end"]) - max(start, row["t"]))
            total += overlap
            closed += overlap if row["states"][key] else 0.
    return total, closed


def aggregate_windows(tracks, gaze, events, regions, window_seconds=5):
    if not finite(window_seconds) or window_seconds <= 0:
        raise ValueError("window_seconds must be positive and finite")
    keys = sorted({key for row in tracks + gaze for key in row["features"]})
    rows = []
    for region_id, (a, b) in enumerate(sorted(regions)):
        start = a
        while start < b - 1e-9:
            # Preserve the same source-time grid as the core 5 s dictionary.
            # Partial reviewed-region edges are explicit additional rows.
            next_grid = (math.floor((start + 1e-9) / window_seconds) + 1) * window_seconds
            end = min(b, next_grid)
            f, exposure, reasons, feature_exposure = {}, {}, {}, {}
            selected_tracks = [r for r in tracks if r["region_id"] == region_id and r["end"] > start and r["t"] < end]
            selected_gaze = [r for r in gaze if r["region_id"] == region_id and r["end"] > start and r["t"] < end]
            for key in keys:
                mean, std, span, seconds = _moments(selected_tracks + selected_gaze, key, start, end)
                fraction = min(1., seconds / (end - start))
                exposure[key] = fraction
                accepted = fraction >= RULES["event_rate_min_valid_fraction"]
                f[key + "_mean"] = mean if accepted else None
                f[key + "_std"] = std if accepted else None
                f[key + "_range"] = span if accepted else None
                for suffix in ("mean", "std", "range"):
                    feature_exposure[key + "_" + suffix] = fraction
                    if not accepted:
                        reasons[key + "_" + suffix] = "insufficient_valid_exposure"
                if not accepted:
                    reasons[key] = "insufficient_valid_exposure"
            eyes, closed = _state_exposure(selected_tracks, "bilateral_closed", start, end)
            source_fraction = min(1., sum(max(0., min(end,r["end"])-max(start,r["t"])) for r in selected_tracks)/(end-start))
            f["valid_bilateral_eye_exposure_seconds"] = eyes if source_fraction >= RULES["event_rate_min_valid_fraction"] else None
            feature_exposure["valid_bilateral_eye_exposure_seconds"] = source_fraction
            exposure["eyes"] = min(1., eyes / (end - start))
            eye_accepted = exposure["eyes"] >= RULES["event_rate_min_valid_fraction"]
            f["bilateral_eye_closed_fraction"] = closed / eyes if eye_accepted and eyes else None
            f["bilateral_eye_closed_seconds"] = closed if eye_accepted else None
            feature_exposure["bilateral_eye_closed_fraction"] = exposure["eyes"]
            feature_exposure["bilateral_eye_closed_seconds"] = exposure["eyes"]
            for state in ("left_eye_closed", "right_eye_closed", "left_wink", "right_wink", "head_still", "left_near_face", "right_near_face", "left_near_mouth", "right_near_mouth", "left_chin_support", "right_chin_support"):
                valid, active = _state_exposure(selected_tracks, state, start, end)
                exposure[state] = min(1., valid / (end - start))
                f[state + "_fraction"] = active / valid if valid and exposure[state] >= RULES["event_rate_min_valid_fraction"] else None
                feature_exposure[state + "_fraction"] = exposure[state]
            for state in ("gaze_still", "gaze_shift"):
                valid, active = _state_exposure(selected_gaze, state, start, end)
                exposure[state] = min(1., valid / (end - start))
                f[state + "_fraction"] = active / valid if valid and exposure[state] >= RULES["event_rate_min_valid_fraction"] else None
                feature_exposure[state + "_fraction"] = exposure[state]
            for kind in ("blink_candidate", "left_wink_candidate", "right_wink_candidate", "prolonged_eye_closure_candidate", "head_excursion_candidate", "head_return_candidate", "nod_candidate", "shake_candidate", "gaze_excursion_candidate", "gaze_return_candidate", "coarse_gaze_stillness_candidate", "coarse_gaze_shift_candidate"):
                selected = [event for event in events if event["type"] == kind and event["region_id"] == region_id and start <= event["start"] < end and not event.get("boundary_censored", False)]
                basis = "eyes" if "blink" in kind or "wink" in kind or "eye_closure" in kind else ("gaze_yaw_deg" if "gaze" in kind else "head_pitch_deg")
                fraction = exposure.get(basis, 0.)
                valid = fraction * (end - start)
                accepted = fraction >= RULES["event_rate_min_valid_fraction"]
                f[kind + "_count"] = len(selected) if accepted else None
                f[kind + "_rate_per_valid_minute"] = len(selected) * 60 / valid if accepted and valid else None
                f[kind + "_duration_mean_seconds"] = statistics.mean(e["duration_seconds"] for e in selected) if accepted and selected else None
                for suffix in ("count", "rate_per_valid_minute", "duration_mean_seconds"):
                    feature_exposure[kind + "_" + suffix] = fraction
                    if not accepted:
                        reasons[kind + "_" + suffix] = "insufficient_valid_exposure"
                if not accepted:
                    reasons[kind] = "insufficient_valid_exposure"
                elif not selected:
                    reasons[kind + "_duration_mean_seconds"] = "no_completed_uncensored_events"
            for name, value in f.items():
                if value is None:
                    reasons.setdefault(name, "insufficient_valid_exposure" if feature_exposure.get(name,0.) < RULES["event_rate_min_valid_fraction"] else "no_valid_opportunity")
            rows.append({"start": start, "end": end, "region_id": region_id, "features": f,
                         "valid_fraction": feature_exposure, "basis_valid_fraction": exposure, "missing_reasons": reasons,
                         "rule_version": RULE_VERSION, "partial_window": end - start < window_seconds - 1e-9})
            start = end
    return rows


def derive_visual(visual_result: dict, openface_result: dict, output_dir: Path,
                  regions: list, *, window_seconds=5) -> dict:
    output_dir = Path(output_dir)
    warnings = ["All event labels are versioned rule candidates, not validated behavioral ground truth.",
                "Eye closures require blendshape/eyelid agreement; glasses, clipping, head rotation and missing exposure can suppress detections.",
                "Gaze excursions are relative uncalibrated model angles; no application/screen targets are assigned.",
                "Near-face/mouth and chin-support events describe projected proximity, never confirmed physical contact or writing.",
                "Handedness and image mirroring are unverified; ambiguous assignments restart or invalidate tracks."]
    result = {"status": "unavailable", "events_file": None, "windows_file": None, "tracks_file": None,
              "metadata": {"rule_version": RULE_VERSION, "rules": RULES, "window_seconds": window_seconds,
                           "measurement_accuracy_verified": False,
                           "eye_geometry": "six-point pixel-aspect-corrected EAR; MediaPipe mesh indices recorded in EYES",
                           "eye_landmark_indices": EYES, "baseline": "exposure-weighted median first two seconds in each contiguous source segment; >=0.5 s valid exposure",
                           "source_visual_status": visual_result.get("status"), "source_openface_status": openface_result.get("status"),
                           "hand_motion_units": "shoulder widths/s and widths/s² if reliable shoulders; otherwise separate image diagonals/s and diagonals/s²",
                           "event_count_assignment": "one onset per window; events are detected on full reviewed regions before windowing",
                           "blink_episode_definition": "observed any-eye closure with bilateral core; fully valid unilateral transitions<=100ms per run; both-open frames split episodes; total60–800ms",
                           "window_alignment": "source-time grid with explicit partial reviewed-region edges",
                           "region_boundaries": "adjacent regions remain separate; never bridge source gaps, invalid measurements or excluded time"},
              "warnings": warnings}
    try:
        raw_path = visual_result.get("samples_file")
        tracks = reduce_visual(read_jsonl(raw_path), regions) if raw_path and visual_result.get("status") in {"complete", "ok"} else []
        gaze = []
        gaze_path = openface_result.get("samples_file")
        if gaze_path and openface_result.get("status") in {"complete", "ok"}:
            previous = None
            for raw, row in _region_rows(read_jsonl(gaze_path), regions):
                if previous is not None and row["t"] < previous["end"] - 1e-6:
                    raise ValueError("OpenFace samples overlap or are unsorted")
                valid = raw.get("face_valid") is True and raw.get("prediction_valid") is True
                row["features"] = {key: raw.get(key) if valid and finite(raw.get(key)) else None for key in ("gaze_yaw_deg", "gaze_pitch_deg")}
                row["quality"], row["states"] = {"gaze_valid": valid}, {}
                speed = None
                if contiguous(previous, row) and valid and previous["quality"]["gaze_valid"]:
                    dt = row["t"] - previous["t"]
                    if dt > 0 and all(finite(row["features"].get(key)) and finite(previous["features"].get(key)) for key in ("gaze_yaw_deg", "gaze_pitch_deg")):
                        speed = math.sqrt(sum((row["features"][key] - previous["features"][key])**2 for key in ("gaze_yaw_deg", "gaze_pitch_deg"))) / dt
                row["features"]["gaze_angular_speed_deg_s"] = speed
                row["states"]["gaze_still"] = speed <= RULES["gaze_stillness_max_deg_s"] if finite(speed) else None
                row["states"]["gaze_shift"] = speed >= RULES["gaze_shift_min_deg_s"] if finite(speed) else None
                gaze.append(row)
                previous = row
        events = build_events(tracks, gaze)
        windows = aggregate_windows(tracks, gaze, events, regions, window_seconds)
        result.update(events_file=str((output_dir / "visual_events.jsonl.gz").resolve()),
                      windows_file=str((output_dir / "visual_windows.jsonl.gz").resolve()),
                      tracks_file=str((output_dir / "visual_derived_tracks.jsonl.gz").resolve()),
                      gaze_tracks_file=str((output_dir / "gaze_derived_tracks.jsonl.gz").resolve()))
        write_jsonl(result["events_file"], events)
        write_jsonl(result["windows_file"], windows)
        write_jsonl(result["tracks_file"], tracks)
        write_jsonl(result["gaze_tracks_file"], gaze)
        result["metadata"].update(visual_samples=len(tracks), gaze_samples=len(gaze), event_count=len(events),
                                   window_count=len(windows), event_types=sorted({e["type"] for e in events}),
                                   feature_names=sorted({name for row in windows for name in row["features"]}))
        result["status"] = "complete" if tracks or gaze else "unavailable"
        if not tracks:
            warnings.append("No complete visual trajectory is available; eye/posture/hand outputs are missing.")
        if not gaze:
            warnings.append("No complete OpenFace trajectory is available; gaze-event outputs are missing.")
    except Exception as exc:
        result["status"] = "failed"
        result["metadata"]["error"] = f"{type(exc).__name__}: {exc}"
    write_json(output_dir / "visual_events_metadata.json", result)
    return result
