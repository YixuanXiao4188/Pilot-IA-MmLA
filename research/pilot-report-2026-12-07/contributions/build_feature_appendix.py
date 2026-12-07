"""English display metadata for the existing 79-field editable appendix."""
import csv,hashlib,json
from collections import Counter
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
LABELS={
"material_activity_fraction":"Directly evidenced material activity: occupancy",
"material_resumption_after_speech_lag_median_s":"Material activity resumption after speech: median delay",
"material_speech_overlap_fraction":"Material activity overlapping speech: occupancy",
"material_speech_suspensions_per_minute":"Candidate material-activity suspensions during speech",
"aligned_word_duration_median_s":"ASR-aligned token duration: median",
"committed_phrase_candidate_count":"Commitment-expression candidates",
"conditional_phrase_candidate_count":"Conditional-expression candidates",
"epistemic_phrases_per_100_tokens":"Epistemic-expression candidates: token-normalized rate",
"f0_contiguous_slope_median_st_per_s":"Contiguous fundamental-frequency slope: median",
"f0_speech_iqr_semitones":"Speech fundamental-frequency interquartile range",
"f0_speech_median_hz":"Speech fundamental frequency: median",
"f0_speech_range_semitones":"Speech fundamental-frequency range",
"filled_pause_count":"Filled-pause candidates",
"filled_pause_duration_median_s":"Filled-pause candidate duration: median",
"filled_pause_following_silence_median_s":"Silence after filled-pause candidates: median",
"filled_pause_per_100_tokens":"Filled-pause candidates: token-normalized rate",
"filled_pause_preceding_silence_median_s":"Silence before filled-pause candidates: median",
"first_recognized_token_from_region_start_s":"First recognized token after region start: delay",
"first_vocalization_from_region_start_s":"First vocalization after region start: delay",
"heuristic_content_token_from_region_start_s":"Heuristic content-token onset after region start: delay",
"immediate_repetition_count":"Immediate token-repetition candidates",
"matched_prompt_to_first_token_s":"Matched prompt end to first recognized token: delay",
"matched_prompt_to_vocalization_s":"Matched prompt end to new VAD speech run: delay",
"metadiscursive_phrase_candidate_count":"Metadiscursive-expression candidates",
"pause_per_100_asr_sentence_boundaries":"Pause candidates per ASR sentence boundary",
"pause_sentence_boundary_candidate_fraction":"Pause candidates aligned with ASR sentence boundaries: fraction",
"pause_within_sentence_candidate_count":"Within-ASR-sentence pause candidates",
"phrase_repetition_count":"Immediate phrase-repetition candidates",
"prolongation_acoustic_candidate_count":"Acoustic prolongation candidates",
"prolongation_acoustic_candidate_duration_median_s":"Acoustic prolongation candidate duration: median",
"recognized_tokens_per_speech_second":"Recognized ASR tokens per speech second",
"repair_cue_candidate_count":"Lexical repair-cue candidates",
"repair_resumption_gap_median_s":"Repair-cue end to next recognized token: median gap",
"repetition_per_100_tokens":"Repetition candidates: token-normalized rate",
"restart_candidate_count":"Utterance-restart candidates",
"self_directed_talk_count":"Independently established self-directed talk events",
"silent_pause_count":"Internal VAD silent-pause episodes",
"silent_pause_duration_median_s":"Internal VAD silent-pause duration: median",
"silent_pause_duration_p90_s":"Internal VAD silent-pause duration: 90th percentile",
"silent_pause_fraction":"Internal VAD silent-pause occupancy",
"silent_pause_rate_per_valid_minute":"Internal VAD silent-pause rate per valid minute",
"speech_rms_dbfs_median":"Speech digital RMS level: median",
"speech_rms_dbfs_range":"Speech digital RMS level: range",
"substantive_answer_onset_s":"Independently established substantive-answer onset",
"tentative_phrase_candidate_count":"Tentative-expression candidates",
"bilateral_closed_fraction":"Bilateral eyelid-closure occupancy",
"blink_completed_count":"Detected completed blink episodes",
"blink_duration_mean_s":"Detected blink duration: mean",
"blink_rate_per_valid_minute":"Detected blink rate per valid minute",
"confirmed_self_touch_seconds":"Independently confirmed self-touch duration",
"eye_in_head_yaw_mean_deg":"Calibrated eye-in-head yaw: mean",
"head_gaze_joint_valid_seconds":"Jointly valid head and model-gaze exposure",
"head_pitch_mean_deg":"Estimated head pitch: mean",
"head_relative_hold_fraction":"Head movement low relative to its local baseline: occupancy",
"head_speed_mean_deg_s":"Estimated head angular speed: mean",
"head_yaw_mean_deg":"Estimated head yaw: mean",
"model_gaze_pitch_mean_deg":"Camera-relative model gaze pitch: mean",
"model_gaze_speed_mean_deg_s":"Camera-relative model gaze angular speed: mean",
"model_gaze_yaw_mean_deg":"Camera-relative model gaze yaw: mean",
"posture_relative_hold_count":"Completed joint head/upper-body relative-hold episodes",
"posture_relative_hold_fraction":"Joint head/upper-body relative-hold occupancy",
"posture_relative_release_count":"Joint head/upper-body relative-hold release events",
"projected_chin_support_count":"2D chin-support-like proximity proxy events",
"projected_chin_support_fraction":"2D chin-support-like proximity proxy: occupancy",
"projected_near_face_count":"2D near-face proximity proxy events",
"projected_near_face_fraction":"2D near-face proximity proxy: occupancy",
"pupil_baseline_corrected_change":"Validated baseline-corrected pupil-diameter change",
"relative_gaze_excursion_count":"Completed relative gaze-excursion episodes",
"relative_gaze_excursion_duration_mean_s":"Completed relative gaze-excursion duration: mean",
"relative_gaze_excursion_during_nonvad_fraction":"Relative gaze-excursion occupancy during non-VAD time",
"relative_gaze_excursion_during_vad_fraction":"Relative gaze-excursion occupancy during VAD speech time",
"relative_gaze_excursion_occupancy":"Relative gaze-excursion occupancy",
"relative_gaze_excursion_to_next_vad_onset_mean_s":"Relative gaze excursion to next VAD onset: mean delay",
"relative_gaze_return_count":"Detected returns toward the initial gaze-angle baseline",
"relative_gaze_return_to_next_vad_onset_mean_s":"Gaze return to next VAD onset: mean delay",
"sustained_closure_count":"Detected sustained eyelid-closure episodes",
"target_gaze_withdrawal_fraction":"Validated target-relative gaze-withdrawal occupancy",
"upperbody_relative_hold_fraction":"Upper-body movement low relative to its local baseline: occupancy",
"valid_bilateral_eye_seconds":"Assessable bilateral eyelid-state exposure",
}
UNITS={"%可观察机会":"% of qualified opportunity","秒":"s","候选次/分钟":"candidate events/min",
"毫秒":"ms","折算次/10分钟":"events per 10-min equivalent","次/1000个ASR词":"events per 1,000 ASR tokens",
"半音/秒":"semitones/s","半音":"semitones","赫兹Hz":"Hz","次/100个ASR句界":"events per 100 ASR sentence boundaries",
"ASR词/语音秒":"ASR tokens/speech s","次/有效分钟":"events/valid min","数字电平dBFS":"dBFS","分贝差dB":"dB difference",
"无可用测量":"unavailable","度°":"degrees","度/秒":"degrees/s"}

def status(field,old):
    short=field.split(".")[-1]
    if old=="unavailable_no_qualified_measurements":return "unavailable","No qualified measurement in this batch; prerequisite unmet."
    if old=="quality_only_not_behavior":return "quality_diagnostic_only","Exposure/quality diagnostic; not a behavioral predictor."
    if field.startswith("research_speech."):
        if short.startswith("silent_pause"):return "observed_VAD_descriptive","VAD-derived timing; speaker identity and prompt separation unverified."
        if short.startswith("f0_") or short.startswith("speech_rms_"):return "observed_acoustic_descriptive","Acoustic measurement on qualified audio; no psychological or physical-SPL interpretation."
        if short.startswith("prolongation_"):return "observed_acoustic_candidate_review_needed","Threshold-derived acoustic candidate; source review required."
        if short.startswith("matched_prompt_"):return "observed_prompt_match_candidate_review_needed","Automatic prompt match and onset estimate; source timing/speaker review required."
        return "observed_ASR_derived_review_needed","Automatic ASR-derived measurement/candidate; transcript/event verification pending."
    if short.startswith("model_gaze_"):return "observed_camera_relative_model_estimate","Camera-relative model angle; target mapping and anatomical sign not validated."
    if short.startswith("projected_"):return "observed_2D_proximity_proxy","2D proximity proxy; physical contact or support not established."
    if "hold" in short or "release" in short:return "observed_relative_motion_proxy","Threshold-defined relative-motion proxy; not inferred thinking or whole-body stillness."
    if short.startswith("relative_gaze_"):return "observed_relative_gaze_event_proxy","Model-angle event relative to baseline; no validated gaze target or reading interpretation."
    if "blink" in short or "closed" in short or "closure" in short:return "observed_eyelid_threshold_proxy","Threshold-derived eyelid event/state; manual accuracy not established."
    return "observed_head_model_estimate","Model-derived descriptive head motion/angle; interpretation requires context."

def main():
    source=ROOT/"deliverables/readable-feature-comparison-2026-12-07/all_features_readable.json"
    stats=ROOT/"deliverables/direct-feature-assistance-2026-12-07/feature_associations.csv"
    raw=json.loads(source.read_text())
    with stats.open(encoding="utf-8-sig",newline="") as stream:old={r["feature"]:r["status"] for r in csv.DictReader(stream)}
    assert len(raw)==79 and {r["field"].split(".")[-1] for r in raw}==set(LABELS)
    rows=[]
    for row in raw:
        field=row["field"];short=field.split(".")[-1];code,note=status(field,old[field])
        a,u=row["assisted_n"],row["unassisted_n"]
        rows.append(dict(number=row["number"],field=field,english_label=LABELS[short],
            display_unit=UNITS[row["readable_unit"]],original_unit=row["original_unit"],scale_factor=row["scale_factor"],
            assisted_display=row["assisted_display"],unassisted_display=row["unassisted_display"],
            assisted_display_value=row["assisted_value"],unassisted_display_value=row["unassisted_value"],
            observed_assisted_people=a,total_assisted_people=3,observed_unassisted_people=u,total_unassisted_people=4,
            qualified_windows=row["qualified_windows"],possible_windows=row["possible_windows"],
            window_opportunity_coverage=row["window_opportunity_coverage"],minimum_person_window_opportunity_coverage=row["per_person_min_opportunity_coverage"],
            support=f"A {a}/3; U {u}/4; windows {row['qualified_windows']}/{row['possible_windows']}",
            measurement_status=code,measurement_note=note,
            support_status="no_qualified_values" if code=="unavailable" else "all7_have_participant_summaries" if (a,u)==(3,4) else "limited_participant_or_event_opportunities",
            original_association_status=old[field],definition=row["definition"],qualifying_rule=row["qualifying_rule"],
            unavailable_reason_counts=json.loads(row["unavailable_reasons"])))
    sourcecounts=Counter(r["original_association_status"] for r in rows)
    assert sourcecounts=={"tested":63,"descriptive_only":1,"quality_only_not_behavior":2,"unavailable_no_qualified_measurements":13}
    result=dict(title="All79declaredfeatures: editable English measurement appendix",scope="Automatically selected1410interviewresponsewindows;7people,3assigned-assisted/4unassisted",
        aggregation="Observed qualified-window means within recording, then equal observed-recording means within person; equal observed people within group",
        source_hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [source,stats,Path(__file__)]},
        counts=dict(total=79,observed_behavioral=64,unavailable=13,quality_diagnostics=2),
        units_notes=["Display values and rounding are copied unchanged from the sealed readable table; no new statistics.",
                     "Display value=original group mean×scale_factor; values in unavailable rows remain null/—.",
                     "Events per10-min equivalent scales mean counts per qualified5-second window by120; this is not a pooled whole-recording event rate.",
                     "Fractions are displayed as percent×100 of the stated qualified opportunity, not automatically percent of the entire video.",
                     "ASR-token normalized fields use×10 to change per100tokens to per1000tokens; candidate-count fields have a different denominator.",
                     "Seconds→milliseconds uses×1000. Angular values remain degrees/degree-per-second; dBFS is digital level, not sound pressure level.",
                     "Support counts indicate observed summaries/opportunities, not measurement accuracy. A source-review-needed candidate is not a verified event.",
                     "Quality diagnostics remain separate from behavioral features; projected contact proxies do not establish physical contact."] ,rows=rows)
    (HERE/"feature-appendix.json").write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
    fields=["number","english_label","display_unit","assisted_display","unassisted_display","support","measurement_status","measurement_note","field","scale_factor"]
    with (HERE/"feature-appendix.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,extrasaction="ignore");writer.writeheader();writer.writerows(rows)
    print(json.dumps({"rows":len(rows),"counts":result["counts"],"status_counts":dict(Counter(r["measurement_status"] for r in rows))},indent=2))

if __name__=="__main__":main()
