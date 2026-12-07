"""Compile sealed pilot numbers without fitting models or adding analyses."""
import csv,hashlib,json,math,zipfile
from collections import Counter,defaultdict
from datetime import datetime,timezone
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
SOURCES={}

def load(path):
    p=ROOT/path
    data=p.read_bytes();SOURCES[str(p.relative_to(ROOT))]=hashlib.sha256(data).hexdigest()
    if p.suffix==".csv":
        with p.open(encoding="utf-8-sig",newline="") as stream:return list(csv.DictReader(stream))
    return json.loads(data)

def confusion_metrics(raw):
    """Normalize field names only; retain original native metric object too."""
    return dict(accuracy=raw.get("accuracy"),balanced_accuracy=raw.get("balanced_accuracy"),
        brier=raw.get("brier",raw.get("brier_score")),
        cross_entropy=raw.get("cross_entropy",raw.get("soft_cross_entropy")),
        auc=raw.get("auc"),precision=raw.get("precision"),
        assisted_recall=raw.get("assisted_recall",raw.get("recall",raw.get("sensitivity"))),
        unassisted_recall=raw.get("unassisted_recall",raw.get("specificity")),native=raw)

def main():
    protocol=load("research/pilot-report-readiness-2026-12-07/ia-design/protocol-evidence.json")
    people=protocol["participants"];byid={p["participant_id"]:p for p in people}
    run=load(".local-data/results/cohort-seven-person-features-2026-12-07/run.json")
    feature_policy=load(".local-data/models/cohort-seven-person-2026-12-07/stage1_feature_policy.json")
    feature_selection=load(".local-data/results/cohort-seven-person-features-2026-12-07/ml/feature_selection.json")
    associations=load("deliverables/direct-feature-assistance-2026-12-07/feature_associations.csv")
    inventory=Counter(r["status"] for r in associations)
    assert len(associations)==79 and inventory=={"tested":63,"descriptive_only":1,"quality_only_not_behavior":2,"unavailable_no_qualified_measurements":13}
    stage1=load(".local-data/models/cohort-seven-person-2026-12-07/stage1/evaluation.json")
    threshold=load(".local-data/extraction-audit/threshold-sensitivity-2026-12-07/independent-threshold-audit.json")
    modes=["taking-in","remembering","working-out","wording","following","mixed"]
    stage1rows=[]
    for mode in modes:
        saved=stage1["metrics"][mode]
        primary=saved["model"];prior=saved["training_prior_baseline"]
        hardprior=prior["secondary_threshold_0_5"];conf=hardprior["recording_weighted_confusion"]
        prioraccuracy=(conf["tp"]+conf["tn"])/sum(conf.values())
        stage1rows.append(dict(mode=mode,eligible_windows=saved["eligible_rows"],predicted_windows=saved["predicted_rows"],
            eligible_recordings=primary["recordings"],cutoff_0_5=threshold["metrics"][mode]["0.5"],
            cutoff_0_3=threshold["metrics"][mode]["0.3"],
            model_soft_target_scores={k:primary[k] for k in ["expected_brier","soft_cross_entropy","squared_error_to_occupancy"]},
            fold_training_prior_baseline={"cutoff_0_5":{**hardprior,"overall_accuracy":prioraccuracy},
                "expected_brier":prior["expected_brier"],"soft_cross_entropy":prior["soft_cross_entropy"],
                "squared_error_to_occupancy":prior["squared_error_to_occupancy"],
                "cutoff_0_3":None,"cutoff_0_3_missing_reason":"Not a saved prior-threshold comparison; no new calculation added for this manifest"}))
    # Original person-level model, recording model, and its person-average view.
    old=load(".local-data/models/cohort-seven-person-2026-12-07/stage2_evaluation.json")
    direct=load(".local-data/analysis/direct-feature-assistance-2026-12-07/direct_vs_two_stage/summary.json")
    record=load(".local-data/models/cohort-seven-person-2026-12-07/stage2_recording_unit/evaluation.json")
    reports=load("research/feature-relatedness-2026-12-07/reported-modes/results.json")
    reference=load("research/feature-relatedness-2026-12-07/reported-modes/retrospective_report_reference.json")
    report_participants=load("research/feature-relatedness-2026-12-07/reported-modes/participant_mode_profiles.csv")
    report_associations=load("research/feature-relatedness-2026-12-07/reported-modes/mode_associations.csv")
    sparse=load("deliverables/sparse-direct-assistance-2026-12-07/summary.json")
    selected_sparse=load("deliverables/sparse-direct-assistance-2026-12-07/selected_window_sensitivity/summary.json")
    primary_direct=direct["scope_results"]["primary_full_matched_1487"]
    original_metrics=primary_direct["original_two_stage_metrics"]
    modelrows=[]
    def add(name,representation,unit,scope,metrics,correct=None,assisted_found=None,unassisted_correct=None,**extra):
        modelrows.append(dict(name=name,representation=representation,evaluation_unit=unit,source_scope=scope,
            independent_people=7,correct_people=correct,assisted_found=assisted_found,assisted_people=3,
            unassisted_correct=unassisted_correct,unassisted_people=4,
            metrics=confusion_metrics(metrics),probability_calibrated=False,**extra))
    add("original_person_two_stage","18descriptors from six model mode-score sequences","participant",
        "1487full five-second interview windows;84recordings considered,83nonempty",original_metrics,5,1,4,
        warning="Different learner/unit from recording-unit averaging",metrics_source="original saved Stage2 predictions; CE/AUC compiled in direct fixed18 comparator")
    add("recording_unit_two_stage","18descriptors from six model mode-score sequences","recording; each person's total metric weight1",
        "83eligible full-window recordings of84",record["recording_metrics"],
        counts_missing_reason="Participant-balanced weighted recording metrics are not a correct-people fraction",
        eligible_recordings=83,ineligible_recordings=1,
        raw_recording_prediction_counts=dict(Counter("correct" if r["prediction"]==r["target"] else "incorrect" for r in record["recording_predictions"] if r["eligible"])))
    add("recording_unit_model_then_person_probability_average","Mean held-out recording probabilities per person","participant",
        "Same83eligible recordings",record["person_aggregate_metrics"],4,0,4,
        warning="Not the original person-descriptor model; all7predicted unassisted")
    add("retrospective_six_reported_mode_profile_reference","Six original participant-reported profile shares","participant",
        "84raw interviews;83positive six-protocol-union denominators",reference["metrics"],5,2,3,
        warning="Not automatic, oracle, independent cognition or actual-use truth; different83recordings from feature window set")
    for key,scope in [("primary_full_matched_1487","1487full interview windows"),("supplementary_selected_1410","1410selected response windows;posthoc changed scope")]:
        entry=direct["scope_results"][key];m=entry["direct_metrics"]
        add("direct_fixed18_"+key,"18raw qualified-window→recording→person means","participant",scope,m,
            round(m["accuracy"]*7),m["tp"],m["tn"],paired_brier_difference_from_original_two_stage=entry["paired_mean_brier_difference"])
    for label,data,scope in [("full",sparse,"1487full interview windows"),("selected",selected_sparse,"1410selected response windows;posthoc sensitivity")]:
        for procedure,entry in data["results"].items():
            m=entry["metrics"]
            add("sparse_"+label+"_"+procedure,"Training-only selected1/2/3 of fixed18 raw features","participant",scope,m,
                round(m["accuracy"]*7),m["tp"],m["tn"],procedure=procedure,
                feature_frequency=entry.get("selected_feature_frequency"),
                missing_feature_frequency_reason=None if entry.get("selected_feature_frequency") is not None else "Not supplied in this sealed summary; full_results.json contains fold selections")
    ranking=load("research/feature-relatedness-2026-12-07/ranking/feature_ranking.json")
    rankpolicy=load("research/feature-relatedness-2026-12-07/ranking/ranking_policy.json")
    gaze=load("research/pilot-report-readiness-2026-12-07/data-diagnostics/results.json")
    extended=load("research/pilot-report-readiness-2026-12-07/data-diagnostics/extended_results.json")
    lexical=load("deliverables/direct-feature-assistance-2026-12-07/native_token_normalization/results.json")
    permutation=load(".local-data/analysis/direct-feature-assistance-2026-12-07/predictive_permutation/summary.json")
    # Preserve each recorded clock. The source role 'unreferenced' is the seven
    # device-test files; no response-recorded duration exists for those files.
    session_rows=[]
    for p in people:
        with zipfile.ZipFile(p["archive"]) as archive:raw=archive.read(p["session_member"])
        assert hashlib.sha256(raw).hexdigest()==p["session_sha256"]
        session=json.loads(raw)
        for r in session["responses"]:session_rows.append(dict(participant_id=p["participant_id"],response_id=r["id"],role=r["role"],session_duration_seconds=r["duration"]))
    media=run["recordings"];roles=sorted({r["role"] for r in media})
    def duration_summary(media_rows,session_subset):
        output=[]
        for role in roles:
            mm=[r for r in media_rows if r["role"]==role];ss=[r for r in session_subset if r["role"]==role]
            output.append(dict(role=role,protocol_interpretation="device test source files" if role=="unreferenced" else role,
                media_recording_count=len(mm),audited_source_media_seconds=math.fsum(r["duration_seconds"] for r in mm),
                full_five_second_windows=sum(r["full_five_second_windows"] for r in mm),
                selected_analysis_windows=sum(r["analysis_windows"] for r in mm),
                session_response_count=len(ss),session_recorded_seconds=math.fsum(r["session_duration_seconds"] for r in ss) if ss else None,
                session_duration_missing_reason=None if ss else "No session response duration for unreferenced/device-test media; not zero"))
        return output
    duration_roles=duration_summary(media,session_rows)
    duration_people=[dict(alias=p["alias"],participant_id=p["participant_id"],condition=p["assignment"],
        by_role=duration_summary([r for r in media if r["participant_id"]==p["participant_id"]],[r for r in session_rows if r["participant_id"]==p["participant_id"]])) for p in people]
    assert len(media)==105 and len(session_rows)==98
    assert abs(next(r["session_recorded_seconds"] for r in duration_roles if r["role"]=="interview")-protocol["summary"]["main_session_recorded_seconds"])<1e-8
    unavailable=[dict(feature=r["feature"],status=r["status"],qualified_selected_windows=int(r["observed_windows"]),possible_selected_windows=int(r["eligible_windows"])) for r in associations if r["status"]=="unavailable_no_qualified_measurements"]
    artifact=dict(created_utc=datetime.now(timezone.utc).isoformat(),scope="Source-backed numeric manifest compiling sealed outputs; no new fits, feature searches or inferential tests",
        fractions_are_0_to_1_unless_explicit_percent=True,independent_unit="participant; n7,3assigned-assisted/4unassisted",
        cohort=dict(people=7,assisted_people=3,unassisted_people=4,source_files=105,interview_files=84,
            practice_files=7,reading_files=7,device_test_files=7,interview_full_window_recordings=83,
            full_interview_windows=1487,selected_interview_response_windows=1410,
            stage1_report_assessable_windows=1423,stage1_unknown_or_insufficient_windows=64,
            stage1_eligible_recordings=82,all_role_full_windows=1614,all_role_selected_analysis_windows=1537,
            selected_interview_seconds_of_full_windows=1410*5,full_interview_seconds_of_full_windows=1487*5,
            caveat="Window-grid duration omits partial trailing spans and differs from source/session total duration"),
        duration_clocks=dict(audited_source_media_clock_source="extraction run.recordings[].duration_seconds",session_clock_source="originalZIPsession.responses[].duration",
            by_role=duration_roles,by_person=duration_people,
            total_audited_source_media_seconds=math.fsum(r["duration_seconds"] for r in media),
            total_session_recorded_response_seconds=math.fsum(r["session_duration_seconds"] for r in session_rows),
            warning="Do not substitute session-recorded or grid-window duration for audited source media duration; original session short clip2.7972s vs source media2.935354s"),
        inventory=dict(declared_fields=79,behavioral_fields_with_observed_values=64,no_qualified_measurement_fields=13,quality_diagnostic_fields=2,
            tested_associations=63,descriptive_only_field=1,source_status_counts=dict(inventory),unavailable_fields=unavailable,
            available_coverage_screen_features=26,descriptive_joint_core_features=20,descriptive_core_joint_windows=1272,
            descriptive_core_denominator_windows=1410,descriptive_core_joint_fraction=1272/1410,
            descriptive_core_feature_names=feature_selection["core"],available_feature_names=feature_selection["available"],
            original_fitted_fixed18_names=feature_policy["names"],original_fixed18_full_joint_windows=1111,
            original_fixed18_full_denominator=1487,original_fixed18_full_joint_fraction=1111/1487,
            original_fixed18_selected_joint_windows=1074,original_fixed18_selected_denominator=1410,
            warning="Available26/descriptive20core are not the fitted original18; inventories and denominators must not be mixed"),
        stage1=dict(target="Conditional reported occupancy; six independent sigmoid estimates; not private-cognition truth",
            evaluation="Participant-held-out; every eligible recording total metric weight1; fixed truth fraction>=.5",
            unknown_policy="64unknown/insufficient windows excluded from label fit/metrics, retained as full-source predicted sequence inputs for Stage2",
            cutoff_comparison="Posthoc display-threshold sensitivity of existing OOF estimates; no refit; continuous Stage2 inputs unchanged",
            six_mode_metrics=stage1rows,raw_window_tagging=threshold["raw_window_tagging"]),
        condition_prediction=dict(target="Researcher-assigned condition, not verified actual assistance use",rows=modelrows,
            baseline_references=primary_direct["fixed_half_reference"],fold_training_prior_reference=primary_direct["training_prior_reference"],
            fold_prior_warning="HoldingUout leaves3A3Uprior.5; holdingAout leaves2A4Uprior1/3; hardprior0/7is a LOPO class-count/tie artifact, not a persuasive benchmark",
            no_information_brier=.25,no_information_cross_entropy=math.log(2),
            original_direct18_posthoc_reversal="6/7 after test-driven1-p inversion; descriptive only, not validated or deployed",
            univariate_search_context={k:permutation[k] for k in ["features","assignments","primary_predictive_statistic","global_max_results"]}),
        original_reported_profiles=dict(denominator="Within-recording union of six nonuncertain protocol reports; exclude custom-only/uncertain-only/unreported time; per-mode numerator is its own interval union",
            aggregation="Equal usable recording means per participant, then equal participants in groups; shares may sum>1 due cross-label overlap",
            original_clock="session.json durations; not audited media clock",recordings_total=84,usable_recordings=83,
            zero_protocol_recordings=reports["zero_protocol_recordings"],protocol_union_seconds=reports["protocol_union_s"],
            custom_only_seconds=reports["custom_only_s"],uncertain_only_seconds=reports["uncertain_only_s"],unreported_seconds=reports["unreported_s"],
            maximum_within_recording_sum_share=reports["maximum_within_recording_sum_mode_share"],
            group_means_effects=reports["associations"],participant_profiles=report_participants,
            profile83_vs_feature83="Profiles include shortP04fermi03 but excludeP07behavioral03; feature windows do the reverse",
            warning="These profile denominators differ from original Stage1 all-substantive occupancy targets; a missing denominator is null, not a zero profile"),
        original18_ranking=dict(policy=rankpolicy,rows=ranking,warning="100absrankbiserial is marginal raw-order separation, not accuracy/importance;12A-U pairs reuse7people; LOO ranges not CIs"),
        context_figures=dict(selected_window_scope=1410,gaze_role_results=gaze["gaze_role_results"],
            paired_gaze_change=gaze["gaze_task_contrast"],relationships=gaze["relationships"],
            conditional_per1000_by_task=[dict(task=r["task"],assisted=10*r["assisted_per100tokens"],unassisted=10*r["unassisted_per100tokens"],n_assisted=r["n_assisted"],n_unassisted=r["n_unassisted"]) for r in extended["task_groups"] if r["feature"]=="research_speech.conditional_phrase_candidate_count"],
            gaze_leave_one_influence=extended["gaze_case_influence"],
            reading_reference_warning="Final reading/paraphrasing is not randomized pretreatment/calibration; practice gaze supports only2A4U; no causal geometry inference"),
        original_annotation_process=protocol["summary"],
        explicit_missingness_notes=["Undefined precision when no positive predictions remains null, never zero-filled.","AUC missing from a saved source is null unless a separately sealed comparator supplies it; no metric is inferred from accuracy alone.","Device/unreferenced media have no corresponding session response duration; session duration is null, not zero.","Excluded unknown report windows and unavailable feature values are not negative behaviors.","Retrospective report reference and original automatic two-stage are different inputs despite both5/7.","All scores use repeatedly inspected seven people; no representation is untouched external validation."],
        sources_sha256=SOURCES)
    HERE.mkdir(parents=True,exist_ok=True)
    (HERE/"numeric-manifest.json").write_text(json.dumps(artifact,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
    print(json.dumps({"rows_condition_models":len(modelrows),"media_duration_total":artifact["duration_clocks"]["total_audited_source_media_seconds"],"session_duration_total":artifact["duration_clocks"]["total_session_recorded_response_seconds"],"by_role_durations":duration_roles,"stage1_modes":len(stage1rows),"ranking_rows":len(ranking),"sources":len(SOURCES)},indent=2))

if __name__=="__main__":main()
