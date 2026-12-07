#!/usr/bin/env python3
"""Read saved models only; independently audit a participant-held-out cohort.

No model fitting, neural inference, production imports, media reads or mutations.
Outputs are analysis artifacts beside this script, outside the model run tree.
"""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path
import statistics

FIXED_FEATURES = [
    'research_speech.conditional_phrase_candidate_count',
    'research_speech.immediate_repetition_count',
    'research_speech.phrase_repetition_count',
    'research_speech.silent_pause_count',
    'research_speech.silent_pause_fraction',
    'research_speech.silent_pause_rate_per_valid_minute',
    'research_speech.tentative_phrase_candidate_count',
    'research_visual.head_pitch_mean_deg',
    'research_visual.head_relative_hold_fraction',
    'research_visual.head_speed_mean_deg_s',
    'research_visual.head_yaw_mean_deg',
    'research_visual.model_gaze_pitch_mean_deg',
    'research_visual.model_gaze_speed_mean_deg_s',
    'research_visual.model_gaze_yaw_mean_deg',
    'research_visual.relative_gaze_excursion_count',
    'research_visual.relative_gaze_excursion_during_nonvad_fraction',
    'research_visual.relative_gaze_excursion_occupancy',
    'research_visual.relative_gaze_return_count',
]
DEVELOPMENT_PERSON = 'P07'
STAGE2_MODES = ['taking-in','remembering','working-out','wording','following','mixed']
STAGE2_FEATURES = [label+'.'+suffix for label in STAGE2_MODES
                   for suffix in ['probability_mean','probability_std','consecutive_absolute_change_mean']]


def strict_load(path):
    return json.loads(path.read_text(), parse_constant=lambda x: (_ for _ in ()).throw(ValueError('Nonfinite JSON: '+x)))


def jsonl(path):
    with gzip.open(path, 'rt') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def score(rows, predictions, label, *, prior=False):
    """Per-recording total weight1 over eligible windows; no partial headline."""
    eligible = [(r, p) for r, p in zip(rows, predictions)
                if r['target_masks'].get(label) is True and r['target_fractions'].get(label) is not None]
    field = 'training_prior_probabilities' if prior else 'probabilities'
    scored = [(r, p) for r, p in eligible if finite(p[field].get(label))]
    result = {'eligible_windows': len(eligible), 'scored_windows': len(scored),
              'coverage': len(scored)/len(eligible) if eligible else None,
              'eligible_recordings': len({r['source_sha256'] for r, _ in eligible}),
              'status': 'complete' if eligible and len(scored) == len(eligible) else 'no_eligible_labels' if not eligible else 'incomplete',
              'metrics': None}
    if result['status'] != 'complete':
        return result
    counts = Counter(r['source_sha256'] for r, _ in eligible)
    ce = bs = sq = total = 0.
    for row, prediction in eligible:
        w = 1/counts[row['source_sha256']]
        y = row['target_fractions'][label]
        p = prediction[field][label]
        safe = min(1-1e-15, max(1e-15, p))
        ce += w*(-y*math.log(safe)-(1-y)*math.log1p(-safe))
        bs += w*(y*(1-p)**2+(1-y)*p*p)
        sq += w*(p-y)**2
        total += w
    result['metrics'] = {'soft_cross_entropy': ce/total, 'expected_brier': bs/total,
                         'squared_error_to_occupancy': sq/total}
    return result


def sigmoid(z):
    if z >= 0:
        return 1/(1+math.exp(-z))
    e = math.exp(z)
    return e/(1+e)


def audit_stage2(root, sources, stage2, people, check):
    check('stage2_fixed_six_configured_mode_schema',stage2['metadata']['labels']==STAGE2_MODES)
    policy_path=root/'stage2_mode_policy.json'
    check('stage2_fixed_mode_policy_saved',policy_path.is_file())
    if policy_path.is_file():
        policy=strict_load(policy_path)
        check('stage2_fixed18_policy',policy['modes']==STAGE2_MODES and policy['features']==STAGE2_FEATURES and policy['feature_count']==18)
    check('stage2_participant_features_fixed18',all(set(row['features'])==set(STAGE2_FEATURES) for row in stage2.get('participant_summaries',[])))
    if stage2.get('model'):
        check('stage2_final_model_fixed18',stage2['model']['features']==STAGE2_FEATURES and stage2['model']['labels']==STAGE2_MODES)
    targets = {}
    for source in sources:
        if not source['eligible_interview_training']:continue
        condition = source.get('assigned_condition')
        check('stage2_target_explicit_'+source['source_sha256'], condition in ['assisted','unassisted'])
        if condition not in ['assisted','unassisted']:continue
        target = int(condition=='assisted')
        person = source['participant_id']
        check('stage2_target_consistent_'+source['source_sha256'], person not in targets or targets[person]==target)
        targets[person] = target
    classes = sorted(set(targets.values()))
    report = {'class_support_people':{str(c):sum(v==c for v in targets.values()) for c in [0,1]},
              'status':stage2['status'],'headline_metrics':None}
    if len(classes)<2:
        check('single_class_no_stage2_model_or_scores', stage2['model'] is None and not stage2['probabilities'] and not stage2['held_out_predictions'])
        check('stage2_single_class_status', stage2['status']=='insufficient_classes_and_people')
        report['reason']='No discrimination or accuracy baseline estimated from a single observed assignment class.'
        return report
    path = root/'stage2_evaluation.json'
    nested_path = root/'stage2_nested_stage1_inputs.json'
    check('both_classes_have_explicit_nested_evaluation',path.is_file() and nested_path.is_file())
    if not path.is_file() or not nested_path.is_file():return report
    evaluation = strict_load(path)
    nested = strict_load(nested_path)
    folds = evaluation.get('folds',[])
    predictions = evaluation.get('held_out_predictions',[])
    check('stage2_every_person_explicit_fold',sorted(f['held_out_participant'] for f in folds)==people)
    check('stage2_every_person_explicit_prediction',sorted(p['participant_id'] for p in predictions)==people)
    check('stage2_nested_inputs_all_people',sorted(nested)==people)
    for held, recordings in nested.items():
        forbidden_sources={r['source_sha256'] for r in recordings if r['participant_id']==held}
        forbidden_responses={r['response_id'] for r in recordings if r['participant_id']==held}
        for r in recordings:
            for index,window in enumerate(r['windows']):
                check('stage2_nested_only_six_channels_'+held+'_'+r['source_sha256']+'_'+str(index),list(window['probabilities'])==STAGE2_MODES)
                if not any(v is not None for v in window['probabilities'].values()):continue
                proof=window['prediction_provenance']
                check('stage2_nested_exclusion_'+held+'_'+r['source_sha256']+'_'+str(index),
                      proof['out_of_fold'] is True and held not in proof['training_participants'] and r['participant_id'] not in proof['training_participants']
                      and not (set(proof['training_recordings']) & (forbidden_sources|forbidden_responses|{r['source_sha256'],r['response_id']})))
    for fold in folds:
        held=fold['held_out_participant']
        prediction=next((p for p in predictions if p['participant_id']==held),None)
        train=fold.get('training_participants',[])
        check('stage2_fold_person_disjoint_'+held,held not in train)
        if prediction is None:continue
        check('stage2_target_binding_'+held,prediction['target']==targets[held])
        value=prediction['probability']
        check('stage2_probability_range_'+held,value is None or finite(value) and 0<=value<=1)
        if len({targets[p] for p in train})<2:
            check('stage2_single_training_class_abstains_'+held,value is None and fold['model'] is None)
        if fold.get('status')!='complete':
            check('stage2_unsupported_fold_null_'+held,value is None)
        if fold.get('model'):
            check('stage2_fitted_training_participants_'+held,set(fold['model']['training_participants'])==set(train) and held not in fold['model']['training_participants'])
            check('stage2_registered_sequence_features_only_'+held,fold['model']['features']==STAGE2_FEATURES and fold['model']['labels']==STAGE2_MODES)
    complete=len(predictions)==len(people) and all(finite(p['probability']) for p in predictions)
    check('stage2_no_successful_only_headline',complete or evaluation.get('metrics') is None)
    if complete:
        saved=evaluation.get('metrics')
        brier=statistics.mean((p['probability']-p['target'])**2 for p in predictions)
        accuracy=statistics.mean(int(p['probability']>=.5)==p['target'] for p in predictions)
        check('stage2_independent_headline_metrics',isinstance(saved,dict) and abs(saved['brier_score']-brier)<1e-10 and abs(saved['accuracy']-accuracy)<1e-10)
        report['headline_metrics']=saved
    report.update(evaluation_status=evaluation['status'],people_scored=sum(finite(p['probability']) for p in predictions),people_total=len(people),
                  incomplete_headline_suppressed=not complete,held_out_predictions=predictions)
    return report


def audit(model_root, *, expected_people=7, following_prefix='', new_person_prefixes=None):
    required = ['run.json', 'stage1/model.json', 'stage1/evaluation.json',
                'stage1/oof_probabilities.jsonl.gz', 'labels/temporal_training_windows.jsonl.gz',
                'labels/temporal_all_source_windows.jsonl.gz', 'labels/sources_recordings.json', 'stage2_result.json']
    missing = [str(model_root/name) for name in required if not (model_root/name).is_file()]
    if missing:
        raise FileNotFoundError('Model run not ready; missing: '+', '.join(missing))
    run = strict_load(model_root/'run.json')
    model = strict_load(model_root/'stage1/model.json')
    evaluation = strict_load(model_root/'stage1/evaluation.json')
    stage2 = strict_load(model_root/'stage2_result.json')
    rows = jsonl(model_root/'labels/temporal_training_windows.jsonl.gz')
    inference = jsonl(model_root/'labels/temporal_all_source_windows.jsonl.gz')
    oof = jsonl(model_root/'stage1/oof_probabilities.jsonl.gz')
    sources = strict_load(model_root/'labels/sources_recordings.json')
    labels = model['labels']
    people = sorted({r['participant_id'] for r in rows})
    checks, failures = {}, []

    def check(name, passed):
        checks[name] = bool(passed)
        if not passed:
            failures.append(name)

    check('expected_actual_participant_count', len(people) == expected_people)
    new_people = ([person for person in people if any(person.startswith(prefix) for prefix in new_person_prefixes)]
                  if new_person_prefixes else [person for person in people if person!=DEVELOPMENT_PERSON])
    if new_person_prefixes:
        check('requested_new_person_subgroup_present',len(new_people)==len(new_person_prefixes) and DEVELOPMENT_PERSON not in new_people)
    check('participant_held_out_scope', evaluation['group_key'] == 'participant_id' and evaluation['evaluation_scope'] == 'primary_leave_participant_out')
    check('frozen_original18_predictors', model['feature_names'] == evaluation['feature_names'] == FIXED_FEATURES)
    check('no_reference_metadata_predictors', not any(any(x in name for x in ['participant_id', 'response_id', 'assigned_condition', 'target', 'label', 'source_sha']) for name in model['feature_names']))
    check('one_oof_row_per_interview_window', len(rows) == len(oof) and all(r['role'] == 'interview' for r in rows))
    check('all_inference_roles_retained', len(inference) >= len(rows))
    check('source_origin_grid', all(r['start'] >= 0 and r['start'] % 5 == 0 and r['end'] == r['start']+5 for r in inference))
    check('oof_metadata_and_unknown_masks', len(rows) == len(oof) and all(
        p['input_row'] == i and all(p[k] == r[k] for k in ['row_id', 'participant_id', 'response_id', 'source_sha256', 'start', 'end'])
        and all(p['targets'][label] == (r['target_fractions'][label] if r['target_masks'][label] else None) for label in labels)
        for i, (r, p) in enumerate(zip(rows, oof))))
    check('finite_probability_or_null', all(value is None or finite(value) and 0 <= value <= 1 for p in oof for value in p['probabilities'].values()))
    check('unsupported_probability_null', all(p['probabilities'][label] is None for p in oof for label in labels if p['label_status'][label] in ['unsupported', 'fit_failed', 'abstained_missing_inputs']))
    source_people = {}
    for r in rows:
        source_people.setdefault(r['source_sha256'], set()).add(r['participant_id'])
    check('physical_sources_do_not_cross_people', all(len(x) == 1 for x in source_people.values()))
    held_indices = []
    max_transform_error = max_probability_error = 0.
    for fold in evaluation['folds']:
        number = str(fold['fold'])
        train, test = fold['training_rows'], fold['held_out_rows']
        held_indices.extend(test)
        check('partition_'+number, set(train).isdisjoint(test) and set(train)|set(test) == set(range(len(rows))))
        check('person_disjoint_'+number, set(fold['training_participants']).isdisjoint(fold['held_out_participants'])
              and len(fold['held_out_participants']) == 1 and all(rows[i]['participant_id'] in fold['held_out_participants'] for i in test)
              and all(rows[i]['participant_id'] not in fold['held_out_participants'] for i in train))
        check('recording_source_disjoint_'+number, set(fold['training_recordings']).isdisjoint(fold['held_out_recordings'])
              and set(fold['training_recordings']) == {rows[i]['source_sha256'] for i in train}
              and set(fold['held_out_recordings']) == {rows[i]['source_sha256'] for i in test})
        for label, fitted in fold['model']['models'].items():
            selected = [j for j, i in enumerate(train) if rows[i]['target_masks'][label] and rows[i]['target_fractions'][label] is not None]
            check('fit_target_mask_'+number+'_'+label, selected == fitted['training_rows'])
            if fitted['status'] != 'supported':
                check('unsupported_fold_null_'+number+'_'+label, all(oof[i]['probabilities'][label] is None for i in test))
                continue
            rr = [rows[train[j]] for j in selected]
            ids = sorted({r['source_sha256'] for r in rr})
            pre = fitted['preprocessing']
            means, scales, enabled, counts = [], [], [], []
            for name in FIXED_FEATURES:
                groups = [[r['features'].get(name) for r in rr if r['source_sha256'] == source and finite(r['features'].get(name))] for source in ids]
                groups = [g for g in groups if g]
                mean = statistics.mean(statistics.mean(g) for g in groups) if groups else 0.
                variance = statistics.mean(statistics.mean((x-mean)**2 for x in g) for g in groups) if groups else 0.
                means.append(mean)
                scales.append(math.sqrt(variance) if variance > 1e-12 else 1.)
                enabled.append(bool(groups) and variance > 1e-12)
                counts.append(sum(map(len, groups)))
            err = max([abs(a-b) for a,b in zip(means, pre['means'])]+[abs(a-b) for a,b in zip(scales, pre['scales'])])
            max_transform_error = max(max_transform_error, err)
            check('train_only_transform_'+number+'_'+label, err < 1e-10 and enabled == pre['enabled'] and counts == pre['training_observed_counts'])
            for i in test:
                observed = [finite(rows[i]['features'].get(name)) for name in FIXED_FEATURES]
                if not any(a and b for a,b in zip(observed, enabled)):
                    check('all_missing_abstains_'+str(i)+'_'+label, oof[i]['probabilities'][label] is None)
                    continue
                x = [(rows[i]['features'].get(name) if observed[j] else means[j]) for j,name in enumerate(FIXED_FEATURES)]
                z = [(value-means[j])/scales[j] for j,value in enumerate(x) if enabled[j]]
                probability = sigmoid(sum(a*b for a,b in zip(z, fitted['coefficients']))+fitted['intercept'])
                saved = oof[i]['probabilities'][label]
                delta = abs(probability-saved) if finite(saved) else float('inf')
                max_probability_error = max(max_probability_error, delta)
                check('serialized_probability_'+str(i)+'_'+label, delta < 1e-10)
    check('every_person_held_out_once', sorted(held_indices) == list(range(len(rows))) and len(evaluation['folds']) == expected_people)
    following_people = sorted({r['participant_id'] for r in rows if r['target_masks'].get('following') and (r['target_fractions'].get('following') or 0) > 0})
    if following_prefix:
        check('following_only_reported_positive_person', len(following_people) == 1 and following_people[0].startswith(following_prefix))
    if len(following_people) == 1:
        held = following_people[0]
        fold = next((f for f in evaluation['folds'] if held in f['held_out_participants']), None)
        check('following_held_positive_person_unsupported', fold is not None and fold['model']['models']['following']['status'] != 'supported'
              and all(oof[i]['probabilities']['following'] is None for i in fold['held_out_rows']))
        check('following_incomplete_headline_suppressed', evaluation['metrics']['following']['model'] is None and evaluation['metrics']['following']['status'] != 'complete')
    person_metrics, comparison = {}, {}
    for label in labels:
        per_person = {}
        for person in people:
            selected = [i for i,r in enumerate(rows) if r['participant_id'] == person]
            rr, pp = [rows[i] for i in selected], [oof[i] for i in selected]
            per_person[person] = {'model': score(rr, pp, label), 'fold_training_prior': score(rr, pp, label, prior=True)}
        person_metrics[label] = per_person
        pooled, pooled_prior = score(rows, oof, label), score(rows, oof, label, prior=True)
        saved = evaluation['metrics'][label]['model']
        check('no_incomplete_pooled_headline_'+label, pooled['status'] == 'complete' or saved is None)
        if saved is not None:
            check('independent_pooled_metrics_'+label, pooled['metrics'] is not None and all(abs(pooled['metrics'][key]-saved[key]) < 1e-10 for key in ['soft_cross_entropy', 'expected_brier']))
        macro = macro_prior = new_macro = new_macro_prior = None
        # All declared people must have eligible labels AND complete predictions.
        if all(x['model']['status'] == 'complete' for x in per_person.values()):
            macro = {key: statistics.mean(x['model']['metrics'][key] for x in per_person.values()) for key in ['soft_cross_entropy', 'expected_brier', 'squared_error_to_occupancy']}
        if all(x['fold_training_prior']['status'] == 'complete' for x in per_person.values()):
            macro_prior = {key: statistics.mean(x['fold_training_prior']['metrics'][key] for x in per_person.values()) for key in ['soft_cross_entropy', 'expected_brier', 'squared_error_to_occupancy']}
        if new_people and all(per_person[person]['model']['status'] == 'complete' for person in new_people):
            new_macro = {key: statistics.mean(per_person[person]['model']['metrics'][key] for person in new_people) for key in ['soft_cross_entropy', 'expected_brier', 'squared_error_to_occupancy']}
        if new_people and all(per_person[person]['fold_training_prior']['status'] == 'complete' for person in new_people):
            new_macro_prior = {key: statistics.mean(per_person[person]['fold_training_prior']['metrics'][key] for person in new_people) for key in ['soft_cross_entropy', 'expected_brier', 'squared_error_to_occupancy']}
        comparison[label] = {'recording_weighted_model': pooled, 'recording_weighted_prior': pooled_prior,
                             'equal_person_macro_model': macro, 'equal_person_macro_prior': macro_prior,
                             'all_declared_people_complete': macro is not None,
                             'new_people_only_macro_model': new_macro, 'new_people_only_macro_prior': new_macro_prior,
                             'all_new_people_complete': new_macro is not None}
    stage2_audit=audit_stage2(model_root,sources,stage2,people,check)
    return {'status': 'pass' if not failures else 'FAIL', 'model_root': str(model_root),
            'source_model_run_sha256': hashlib.sha256((model_root/'run.json').read_bytes()).hexdigest(),
            'checks_passed': sum(checks.values()), 'checks_total': len(checks), 'failed_checks': failures,
            'people': people, 'counts': {'training_windows': len(rows), 'inference_windows': len(inference)},
            'participant_roles': {'development_person': DEVELOPMENT_PERSON, 'new_held_out_people': new_people,
                                  'development_person_is_untouched_test': False},
            'max_train_transform_difference': max_transform_error,
            'max_serialized_probability_difference': max_probability_error if math.isfinite(max_probability_error) else None,
            'following_positive_people': following_people, 'stage2_status': stage2['status'],
            'stage2_audit':stage2_audit,
            'per_person_fold_metrics': person_metrics, 'metric_comparison': comparison,
            'weighting': {'saved_evaluator': 'Each eligible recording has total weight1, pooled across people. People with more eligible recordings receive more aggregate weight.',
                          'independent_equal_person_macro': 'Within each held-out person, equal-recording averages; then an equal mean across ALL declared people, only if every person has eligible labels and complete model predictions.',
                          'new_people_only_macro': 'The same within-person equal-recording averages, then equal mean over ALL named new people excluding FD23 (or an explicitly requested prefix subgroup). Null if ANY new held-out person has missing/unsupported eligible predictions or no eligible labels.',
                          'training_objective': 'Saved Stage1 fits also balance eligible recordings, not people. This audit changes no fitted model or prediction.'},
            'limits': ['Partial/unsupported labels have no aggregate model headline.',
                       'Following support from a single person cannot yield a supported model when that person is held out.',
                       'No assisted people means no assistance classifier, accuracy, or accuracy baseline is estimated.',
                       'FD23 was used for measurement fixes and original availability selection; its held-out fold is not an untouched test. All-person LOPO is descriptive.',
                       'Exact18 predictor names were frozen before additional people. New-person-only macro is reported separately, with unsupported folds retained as null.',
                       'Reported occupancy is retrospective reference, not independently established latent-state truth.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model_root', nargs='?', type=Path, default=Path('.local-data/models/cohort-seven-person-2026-12-07'))
    parser.add_argument('--output', type=Path, default=Path(__file__).with_name('ml_independent_audit.json'))
    parser.add_argument('--expected-people', type=int, default=7)
    parser.add_argument('--following-positive-prefix', default='')
    parser.add_argument('--new-person-prefix', action='append', default=None)
    args = parser.parse_args()
    root = args.model_root.resolve()
    destination = args.output.resolve()
    if destination == root or root in destination.parents:
        parser.error('Audit output must remain outside the model run tree')
    try:
        result = audit(root, expected_people=args.expected_people, following_prefix=args.following_positive_prefix,
                       new_person_prefixes=tuple(args.new_person_prefix) if args.new_person_prefix is not None else None)
    except FileNotFoundError as exc:
        parser.exit(2, str(exc)+'\n')
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps({key: result[key] for key in ['status', 'checks_passed', 'checks_total', 'failed_checks', 'counts', 'stage2_status']}, indent=2))
    print('Audit: '+str(destination))
    raise SystemExit(0 if result['status'] == 'pass' else 1)


if __name__ == '__main__':
    main()
