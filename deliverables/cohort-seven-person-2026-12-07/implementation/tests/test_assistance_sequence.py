"""Synthetic software controls only; no fabricated participant assistance data."""
from copy import deepcopy
import hashlib
import math
import unittest

from pilot_features import assistance_sequence as seq


LABELS=('taking-in','wording')
FEATURE='taking-in.probability_mean'


def source_hash(name):return hashlib.sha256(name.encode()).hexdigest()


def recording(person,target,values=None,*,response=None):
    response=response or person+'-r'
    values=values if values is not None else [.15,.2,.25,.2,.15] if target==0 else [.75,.8,.85,.8,.75]
    return {'participant_id':person,'response_id':response,'source_sha256':source_hash(response),
            'assigned_condition':'assisted' if target else 'unassisted','target_source':'assigned_condition',
            'synthetic_control':True,
            'windows':[{'start':float(i),'end':float(i+1),
                        'probabilities':{'taking-in':p,'wording':None},
                        'prediction_provenance':{'out_of_fold':True,'training_participants':['external-a','external-b'],
                                                 'training_recordings':['external-ra','external-rb'],
                                                 'evaluation_scope':'person_held_out'}} for i,p in enumerate(values)]}


def cohort():return [recording('a',0),recording('b',0,[.1,.15,.2,.15,.1]),
                     recording('c',1),recording('d',1,[.8,.85,.9,.85,.8])]


def nested(rows):
    output={}
    for held in [r['participant_id'] for r in rows]:
        fold=deepcopy(rows)
        for r in fold:
            others=[x for x in rows if x['participant_id'] not in {held,r['participant_id']}]
            for w in r['windows']:
                w['prediction_provenance']={'out_of_fold':True,
                    'training_participants':[x['participant_id'] for x in others],
                    'training_recordings':[x['response_id'] for x in others],
                    'outer_held_out_participants':[held],'evaluation_scope':'person_held_out'}
        output[held]=fold
    return output


class SequenceSummaryTests(unittest.TestCase):
    def test_exposure_weighted_probabilities_not_hard_labels(self):
        r=recording('a',0,[.2,.8]);r['windows'][1].update(start=1.,end=4.)
        out=seq.summarize_sequence(r,LABELS)
        self.assertAlmostEqual(out['features'][FEATURE],.65)
        self.assertAlmostEqual(out['features']['taking-in.probability_std'],math.sqrt(.0675))
        self.assertAlmostEqual(out['features']['taking-in.consecutive_absolute_change_per_second_mean'],.3)
        self.assertAlmostEqual(out['features']['taking-in.above_half_exposure_fraction'],.75)
        self.assertFalse(out['metadata']['stage1_provenance_verified'])

    def test_nulls_gaps_and_regions_break_pairs_without_dropping_supported_channels(self):
        r=recording('a',0,[.2,.8,None,.9,.1])
        r['windows'][4]['start']=5.;r['windows'][4]['end']=6.
        out=seq.summarize_sequence(r,LABELS)
        self.assertEqual(out['exposures']['taking-in']['adjacent_valid_pair_count'],1)
        self.assertAlmostEqual(out['features']['taking-in.consecutive_absolute_change_mean'],.6)
        self.assertIsNone(out['features']['taking-in.lag1_autocorrelation'])
        r['windows'][1]['region_id']=1
        out=seq.summarize_sequence(r,LABELS)
        self.assertEqual(out['exposures']['taking-in']['adjacent_valid_pair_count'],0)

    def test_supported_and_unsupported_six_modes_preserved_as_null_not_zero(self):
        r=recording('a',0)
        out=seq.summarize_sequence(r)
        self.assertEqual(len(out['features']),156)
        self.assertEqual(out['exposures']['mixed']['valid_seconds'],0.)
        self.assertTrue(all(v is None for k,v in out['features'].items() if k.startswith('mixed.')))
        self.assertIsNone(out['features']['pair[following|mixed].probability_product_mean'])

    def test_dwell_complete_vs_boundary_censored_fragments(self):
        out=seq.summarize_sequence(recording('a',0,[.1,.8,.9,.2,.9]),LABELS)
        f=out['features'];e=out['exposures']['taking-in']
        self.assertEqual(f['taking-in.observed_positive_run_count'],2)
        self.assertAlmostEqual(f['taking-in.observed_dwell_mean_s'],1.5)
        self.assertAlmostEqual(f['taking-in.complete_dwell_mean_s'],2.)
        self.assertEqual(e['complete_positive_run_count'],1)
        self.assertEqual(e['censored_positive_run_count'],1)

    def test_pair_coactivation_and_lag_use_probabilities(self):
        r=recording('a',0,[.8,.2,.1])
        for w,p in zip(r['windows'],[.1,.9,.7]):w['probabilities']['wording']=p
        out=seq.summarize_sequence(r,LABELS)['features']
        self.assertAlmostEqual(out['pair[taking-in|wording].probability_product_mean'],(.08+.18+.07)/3)
        self.assertAlmostEqual(out['lag[taking-in->wording].probability_product_mean'],(.72+.14)/2)
        self.assertEqual(out['lag[taking-in->wording].exclusive_handoff_count'],1)

    def test_autocorrelation_needs_three_contiguous_cells_and_nonzero_variance(self):
        r=recording('a',0,[.1,.2,.3,.4])
        self.assertAlmostEqual(seq.summarize_sequence(r,LABELS)['features']['taking-in.lag1_autocorrelation'],1.)
        r=recording('a',0,[.2]*5)
        self.assertIsNone(seq.summarize_sequence(r,LABELS)['features']['taking-in.lag1_autocorrelation'])

    def test_invalid_probability_timing_and_target_labels_rejected(self):
        for bad in [True,'0.3',float('nan'),float('inf'),-.1,1.1]:
            r=recording('a',0,[bad])
            with self.subTest(bad=bad),self.assertRaises(ValueError):seq.summarize_sequence(r,LABELS)
        r=recording('a',0);r['windows'][1]['start']=.5
        with self.assertRaises(ValueError):seq.summarize_sequence(r,LABELS)
        with self.assertRaises(ValueError):seq.feature_definitions(['assisted'])
        r=recording('a',0);r['windows'][0]['probabilities']['target']=1
        with self.assertRaises(ValueError):seq.summarize_sequence(r,LABELS)


class Stage2GuardTests(unittest.TestCase):
    def test_one_person_one_condition_yields_no_model_or_assistance_scores(self):
        rows=[recording('actual-shape-control',0,response='r'+str(i)) for i in range(14)]
        for r in rows:
            for w in r['windows']:w['prediction_provenance']['out_of_fold']=False
        result=seq.fit_assistance(rows,LABELS)
        self.assertEqual(result['status'],'insufficient_classes_and_people')
        self.assertIsNone(result['model']);self.assertEqual(result['probabilities'],[])
        self.assertEqual(result['held_out_predictions'],[])
        self.assertEqual(result['metadata']['support']['people'],1)
        self.assertEqual(result['metadata']['support']['recordings'],14)
        self.assertIn('not verified actual',result['metadata']['target_boundary'])

    def test_estimable_small_cohort_does_not_claim_adequate_sample_size(self):
        rows=[recording('a',0,response='a'+str(i)) for i in range(20)]+[recording('b',0),recording('c',1)]
        result=seq.fit_assistance(rows,LABELS)
        self.assertEqual(result['status'],'fit_complete_no_validation_claim')
        self.assertEqual(result['metadata']['support']['people'],3)
        self.assertEqual(result['metadata']['support']['positive_people'],1)
        self.assertIn('not adequate sample size',result['metadata']['support_policy'])
        self.assertEqual(result['held_out_predictions'],[])

    def test_three_people_partial_lopo_keeps_single_class_fold_null_no_headline(self):
        rows=cohort()[:3]
        result=seq.evaluate_assistance(rows,LABELS,outer_folds=nested(rows),features=[FEATURE])
        self.assertEqual(result['status'],'partial_or_abstained_nested_evaluation')
        self.assertIsNone(result['metrics'])
        self.assertEqual(result['coverage']['people_scored'],2)
        self.assertFalse(result['coverage']['successful_fold_only_metrics'])
        self.assertEqual(len(result['held_out_predictions']),3)
        by_person={p['participant_id']:p for p in result['held_out_predictions']}
        self.assertTrue(all(by_person[p]['probability'] is not None for p in ['a','b']))
        self.assertIsNone(by_person['c']['probability'])
        self.assertIsNone(by_person['c']['prediction'])
        self.assertEqual(by_person['c']['training_prior_probability'],0.)
        self.assertEqual(by_person['c']['fold_status'],'insufficient_training_people_or_classes')
        for fold in result['folds']:
            held=fold['held_out_participant']
            self.assertNotIn(held,fold['training_participants'])
            if fold['model']:
                self.assertEqual(len(fold['model']['training_participants']),2)
                expected=statistics_mean([seq.summarize_sequence(r,LABELS)['features'][FEATURE] for r in rows if r['participant_id']!=held])
                self.assertAlmostEqual(fold['model']['means'][0],expected)

    def test_missing_held_out_features_preserve_person_and_suppress_headline(self):
        rows=cohort();folds=nested(rows)
        for recording_row in folds['a']:
            if recording_row['participant_id']=='a':
                for window in recording_row['windows']:window['probabilities']['taking-in']=None
        result=seq.evaluate_assistance(rows,LABELS,outer_folds=folds,features=[FEATURE])
        self.assertIsNone(result['metrics'])
        self.assertEqual(result['coverage']['people_scored'],3)
        prediction=next(p for p in result['held_out_predictions'] if p['participant_id']=='a')
        self.assertIsNone(prediction['probability'])
        self.assertEqual(prediction['fold_status'],'abstained_missing_inputs')
        self.assertEqual(len(result['folds']),4)

    def test_all_negative_three_people_never_generates_assignment_model(self):
        rows=[recording(p,0) for p in ['a','b','c']]
        fit=seq.fit_assistance(rows,LABELS,features=[FEATURE])
        evaluation=seq.evaluate_assistance(rows,LABELS,outer_folds=nested(rows),features=[FEATURE])
        self.assertIsNone(fit['model']);self.assertEqual(fit['probabilities'],[])
        self.assertEqual(evaluation['status'],'insufficient_classes_and_people')
        self.assertEqual(evaluation['held_out_predictions'],[])

    def test_in_sample_or_recording_only_stage1_probs_cannot_train_stage2(self):
        for change in ['flag','person','record','onehot']:
            rows=cohort();p=rows[0]['windows'][0]['prediction_provenance']
            if change=='flag':p['out_of_fold']=False
            if change=='person':p['training_participants'].append('a');p['evaluation_scope']='exploratory_leave_recording_out'
            if change=='record':p['training_recordings'].append(rows[0]['source_sha256'])
            if change=='onehot':p['probability_representation']='one_hot'
            with self.subTest(change=change),self.assertRaises(ValueError):seq.fit_assistance(rows,LABELS)

    def test_fixed_logistic_positive_negative_software_control(self):
        rows=cohort();result=seq.fit_assistance(rows,LABELS,features=[FEATURE])
        self.assertEqual(result['status'],'fit_complete_no_validation_claim')
        self.assertTrue(result['metadata']['synthetic_controls_only'])
        self.assertFalse(result['metadata']['end_to_end_nested_validation_established'])
        tests=[recording('new-low',0,[.1,.12,.14]),recording('new-high',1,[.86,.88,.9])]
        for r in tests:r.pop('assigned_condition');r.pop('target_source')
        predictions=seq.predict_assistance(result['model'],tests,LABELS)
        by_person={p['participant_id']:p for p in predictions}
        self.assertLess(by_person['new-low']['probability'],by_person['new-high']['probability'])
        self.assertEqual([by_person[x]['prediction'] for x in ['new-low','new-high']],[0,1])
        self.assertFalse(result['model']['probability_calibrated'])

    def test_person_aggregation_and_transforms_ignore_recording_density_and_metadata(self):
        rows=cohort();more=deepcopy(rows)
        for i in range(12):
            r=recording('a',0,response='a-copy'+str(i));r['features']={'target':999,'participant_id':1e9}
            more.append(r)
        first=seq.fit_assistance(rows,LABELS,features=[FEATURE])['model']
        second=seq.fit_assistance(more,LABELS,features=[FEATURE])['model']
        self.assertAlmostEqual(first['means'][0],second['means'][0])
        self.assertAlmostEqual(first['coefficients'][0],second['coefficients'][0],places=8)
        with self.assertRaises(ValueError):seq.fit_assistance(rows,LABELS,features=['target'])

    def test_unknown_assignment_mixed_references_and_source_duplicates_rejected(self):
        rows=cohort();rows[0]['assigned_condition']=None
        with self.assertRaises(ValueError):seq.fit_assistance(rows,LABELS)
        rows=cohort();rows[0]['target_source']='participant_report'
        with self.assertRaises(ValueError):seq.fit_assistance(rows,LABELS)
        rows=cohort();rows[1]['source_sha256']=rows[0]['source_sha256']
        with self.assertRaises(ValueError):seq.fit_assistance(rows,LABELS)
        rows=cohort();rows[0]['synthetic_control']=False
        with self.assertRaises(ValueError):seq.fit_assistance(rows,LABELS)

    def test_global_oof_is_not_accepted_as_nested_stage1_evaluation(self):
        rows=cohort()
        result=seq.evaluate_assistance(rows,LABELS)
        self.assertEqual(result['status'],'missing_nested_stage1_predictions')
        contaminated=nested(rows)
        contaminated['a'][1]['windows'][0]['prediction_provenance']['training_participants'].append('a')
        with self.assertRaisesRegex(ValueError,'Outer held-out'):seq.evaluate_assistance(rows,LABELS,outer_folds=contaminated)

    def test_nested_evaluation_keeps_people_and_transforms_independent(self):
        rows=cohort();result=seq.evaluate_assistance(rows,LABELS,outer_folds=nested(rows),features=[FEATURE])
        self.assertEqual(result['status'],'complete_provenance_checked_nested_evaluation',result)
        self.assertEqual(len(result['held_out_predictions']),4)
        for fold in result['folds']:
            held=fold['held_out_participant'];self.assertNotIn(held,fold['model']['training_participants'])
            expected=statistics_mean([seq.summarize_sequence(r,LABELS)['features'][FEATURE] for r in rows if r['participant_id']!=held])
            self.assertAlmostEqual(fold['model']['means'][0],expected)
        self.assertFalse(result['metadata']['end_to_end_nested_validation_established'])

    def test_nested_fold_cannot_change_target_source_or_record_identity(self):
        rows=cohort();folds=nested(rows);folds['a'][0]['source_sha256']=source_hash('changed')
        with self.assertRaisesRegex(ValueError,'changed recording'):seq.evaluate_assistance(rows,LABELS,outer_folds=folds)

    def test_all_missing_or_constant_features_do_not_generate_fitted_scores(self):
        rows=cohort()
        for r in rows:
            for w in r['windows']:w['probabilities']['taking-in']=None
        result=seq.fit_assistance(rows,LABELS,features=[FEATURE])
        self.assertEqual(result['status'],'insufficient_classes_and_people');self.assertIsNone(result['model'])
        rows=cohort()
        for r in rows:
            for w in r['windows']:w['probabilities']['taking-in']=.3
        result=seq.fit_assistance(rows,LABELS,features=[FEATURE])
        self.assertEqual(result['status'],'no_informative_sequence_features');self.assertIsNone(result['model'])

    def test_predict_rejects_training_people_and_abstains_all_informative_missing(self):
        rows=cohort();model=seq.fit_assistance(rows,LABELS,features=[FEATURE])['model']
        with self.assertRaises(ValueError):seq.predict_assistance(model,[rows[0]],LABELS)
        missing=recording('new',0,[None]*5)
        p=seq.predict_assistance(model,[missing],LABELS)[0]
        self.assertIsNone(p['probability']);self.assertIsNone(p['prediction'])
        self.assertIn('missing',p['abstention_reason'])


def statistics_mean(values):return sum(values)/len(values)


if __name__=='__main__':unittest.main()
