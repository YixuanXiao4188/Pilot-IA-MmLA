"""Secondary recording-unit assignment model, with participant-held-out scoring.

One recording probability sequence is one input. Training/evaluation weights
give each person total weight one. Recordings are clustered within people, not
independent experimental participants. This model predicts assigned condition,
never verified actual use or an independently observed internal state.
"""
from __future__ import annotations

from collections import Counter
import math
import statistics

from .assistance_sequence import _cohort, _record_tokens, summarize_sequence, validate_stage1_provenance

VERSION = "recording-assistance-v1"
MODES = ("taking-in", "remembering", "working-out", "wording", "following", "mixed")
FEATURES = tuple(label+"."+suffix for label in MODES
                 for suffix in ("probability_mean", "probability_std", "consecutive_absolute_change_mean"))


def policy_text():
    return """Recording-unit secondary Stage2 policy (declared before fitting)

Retain the original person-aggregate Stage2 as a separate baseline. Run this
additional recording-unit analysis regardless of whether its results improve.
The fixed predictors are six configured mode channels times three descriptors:
probability mean, probability SD, and adjacent absolute probability change.
Custom channels, identity, assignment, source groups, quality/support indicators,
and missingness flags are not predictors. Each training person has total weight1,
divided equally across usable eligible recordings. Observed feature means and
variances are fitted on training people only, with equal-person observed moments;
nulls are imputed to training means and constant/all-missing features disabled.
The fixed learner is L2 logistic C=1 with unpenalized intercept; no tuning.

Every original recording is retained. Duration<5seconds with no full source-grid
window is predeclared ineligible (no_full_window), with a null prediction. A
missing/unsupported input in an otherwise eligible recording is NOT an exclusion:
it remains null and suppresses the all-eligible-recording model headline. Full
recording-grid integrity is required; partial source sequences are not averaged
into complete inputs. Unsupported mode channels remain null and may be imputed.

Evaluation holds out each person and all their source recordings. Every nested
Stage1 generating model must also exclude that outer person and their sources.
No additional Stage1 fits are requested: reuse saved nested trajectories.
Fit a final secondary model on global person-OOF Stage1 sequences separately.
Report recording metrics with equal-person total weight1, and additionally the
mean recording probability for each held-out person only when all that person's
eligible recordings are scored. Person metrics require every eligible person.
No headline aggregate is computed from successful folds only. Training-prior
baselines use fold-training people, never held-out assignments. Scores remain
uncalibrated; the independent participant sample size is the person count.
"""


def _finite(x):
    return type(x) in (int,float) and math.isfinite(x)


def _identity(row):
    return row['participant_id'],row['response_id'],row['source_sha256']


def recording_rows(recordings,*,require_targets=True):
    sources=list(recordings)
    if require_targets:cohort=_cohort(sources,'assigned_condition')
    else:
        cohort=[];identities=set();digests=set()
        for source in sources:
            _record_tokens(source)
            identity=(source['participant_id'],source['response_id']);digest=source['source_sha256'].lower()
            if identity in identities or digest in digests:raise ValueError('Duplicate prediction recording/source')
            identities.add(identity);digests.add(digest)
            cohort.append({**source,'source_sha256':digest,'target':None,'target_source':None})
    output=[]
    for source in cohort:
        duration=source.get('source_duration_seconds')
        if not _finite(duration) or duration<=0:
            raise ValueError('Recording-unit eligibility needs explicit positive source_duration_seconds')
        windows=source.get('windows',[])
        keys=[]
        for row in windows:
            a,b=row.get('start'),row.get('end')
            if not _finite(a) or not _finite(b) or a<0 or abs(a/5-round(a/5))>1e-7 or abs(b-a-5)>1e-7 or b>duration+1e-6:
                raise ValueError('Recording inputs must preserve full source-origin five-second windows')
            keys.append((round(a,7),round(b,7)))
        expected=[(i*5.,(i+1)*5.) for i in range(math.floor((duration+1e-7)/5))]
        complete=keys==expected
        eligible=duration>=5-1e-7
        summary=summarize_sequence(source,MODES)
        values={name:summary['features'][name] if complete else None for name in FEATURES}
        output.append({**{k:source[k] for k in ['participant_id','response_id','source_sha256','target','target_source']},
            'source_duration_seconds':duration,'eligible':eligible,'eligibility_reason':None if eligible else 'no_full_window',
            'features':values,'input_status':{'source_grid_complete':complete,'observed_full_windows':len(keys),
                'expected_full_windows':len(expected),'available_sequence_features':sum(_finite(v) for v in values.values()),
                'quality_is_predictor':False}})
    return cohort,output


def _support(rows):
    people={r['participant_id']:r['target'] for r in rows}
    return {'recordings':len(rows),'people':len(people),'positive_people':sum(v==1 for v in people.values()),
            'negative_people':sum(v==0 for v in people.values()),'classes':sorted(set(people.values()))}


def _fit(rows):
    import numpy as np
    from scipy.optimize import minimize
    from scipy.special import expit
    usable=[r for r in rows if r['eligible'] and any(_finite(v) for v in r['features'].values())]
    support=_support(usable)
    result={'status':'unsupported','reason':None,'model':None,'support':support}
    if support['people']<2 or support['classes']!=[0,1]:
        result['reason']='insufficient_usable_training_people_or_classes';return result
    x=np.array([[r['features'][name] if _finite(r['features'][name]) else np.nan for name in FEATURES] for r in usable])
    y=np.array([r['target'] for r in usable],dtype=float)
    counts=Counter(r['participant_id'] for r in usable)
    weights=np.array([1/counts[r['participant_id']] for r in usable])
    means=[];scales=[];enabled=[]
    for j in range(len(FEATURES)):
        groups=[x[[i for i,r in enumerate(usable) if r['participant_id']==person],j] for person in sorted(counts)]
        groups=[g[np.isfinite(g)] for g in groups];groups=[g for g in groups if len(g)]
        mean=float(np.mean([g.mean() for g in groups])) if groups else 0.
        var=float(np.mean([np.mean((g-mean)**2) for g in groups])) if groups else 0.
        if not math.isfinite(mean) or not math.isfinite(var):raise ValueError('Nonfinite training feature moments')
        means.append(mean);enabled.append(bool(groups) and var>1e-12);scales.append(math.sqrt(var) if enabled[-1] else 1.)
    if not any(enabled):result['reason']='no_varying_informative_training_features';return result
    xx=((np.where(np.isfinite(x),x,means)-means)/scales)[:,np.array(enabled)]
    prior=float(weights@y/weights.sum())
    def objective(theta):
        z=xx@theta[:-1]+theta[-1];residual=weights*(expit(z)-y)
        return float(weights@(np.logaddexp(0,z)-y*z)+.5*(theta[:-1]@theta[:-1])),np.r_[xx.T@residual+theta[:-1],residual.sum()]
    initial=np.zeros(xx.shape[1]+1);initial[-1]=math.log(prior/(1-prior))
    opt=minimize(objective,initial,method='L-BFGS-B',jac=True,options={'maxiter':2000,'gtol':1e-8,'ftol':1e-12})
    if not opt.success or not np.isfinite(opt.x).all():
        result.update(status='fit_failed',reason='optimizer_did_not_converge');return result
    model={'version':VERSION,'features':list(FEATURES),'modes':list(MODES),'means':means,'scales':scales,'enabled':enabled,
           'coefficients':opt.x[:-1].tolist(),'intercept':float(opt.x[-1]),'training_prevalence':prior,
           'training_participants':sorted(counts),'training_recordings':[list(_identity(r)) for r in usable],
           'training_recording_weights':[float(w) for w in weights],
           'method':'L2 logistic C=1; unpenalized intercept; each training person total weight1',
           'preprocessing':'Training-only equal-person observed means/variances; null->training mean; nonvarying/all-missing columns disabled',
           'probability_calibrated':False,'target_kind':'assigned_condition','target_boundary':'Recorded assignment, not verified actual use',
           'optimization_loss':float(opt.fun),'optimization_iterations':int(opt.nit)}
    result.update(status='supported',reason=None,model=model)
    return result


def _predict(model,rows,*,reason=None,fold=None,prior=None):
    output=[]
    for row in rows:
        value=None;missing=[];why=row['eligibility_reason'] if not row['eligible'] else reason
        if row['eligible'] and model:
            values=[row['features'][name] for name in FEATURES]
            missing=[name for name,x,on in zip(FEATURES,values,model['enabled']) if on and not _finite(x)]
            if not any(on and _finite(x) for on,x in zip(model['enabled'],values)):
                why='all_informative_sequence_inputs_missing'
            else:
                xx=[((x if _finite(x) else model['means'][j])-model['means'][j])/model['scales'][j]
                    for j,x in enumerate(values) if model['enabled'][j]]
                z=sum(a*b for a,b in zip(xx,model['coefficients']))+model['intercept']
                value=1/(1+math.exp(-z)) if z>=0 else math.exp(z)/(1+math.exp(z))
        output.append({**{k:v for k,v in row.items() if k!='features'},'probability':value,
                       'prediction':int(value>=.5) if value is not None else None,'abstention_reason':why,
                       'fold':fold,'training_prior_probability':prior,'imputed_feature_count':len(missing),
                       'imputed_features':missing,'probability_calibrated':False})
    return output


def _metrics(rows,field='probability',*,person_balanced=True):
    if not rows or any(not _finite(r.get(field)) for r in rows):return None
    counts=Counter(r['participant_id'] for r in rows);weights=[1/counts[r['participant_id']] if person_balanced else 1. for r in rows]
    total=sum(weights);ce=bs=tp=fp=tn=fn=0.
    for r,w in zip(rows,weights):
        y=r['target'];p=r[field];safe=min(1-1e-15,max(1e-15,p));hard=p>=.5
        ce+=w*(-y*math.log(safe)-(1-y)*math.log1p(-safe));bs+=w*(p-y)**2
        tp+=w*(y==1 and hard);fp+=w*(y==0 and hard);tn+=w*(y==0 and not hard);fn+=w*(y==1 and not hard)
    recall=tp/(tp+fn) if tp+fn else None;specificity=tn/(tn+fp) if tn+fp else None
    return {'soft_cross_entropy':ce/total,'brier_score':bs/total,'accuracy':(tp+tn)/total,
            'precision':tp/(tp+fp) if tp+fp else None,'recall':recall,'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
            'specificity':specificity,'balanced_accuracy':(recall+specificity)/2 if recall is not None and specificity is not None else None,
            'confusion':{'tp':tp,'fp':fp,'tn':tn,'fn':fn},'recordings_or_people_scored':len(rows),
            'independent_people':len(counts),'weighting':'Each person total weight1 across eligible recordings' if person_balanced else 'One row per person'}


def _people(predictions):
    output=[]
    for person in sorted({r['participant_id'] for r in predictions}):
        rows=[r for r in predictions if r['participant_id']==person];eligible=[r for r in rows if r['eligible']]
        complete=bool(eligible) and all(_finite(r['probability']) for r in eligible)
        prior_ready=bool(eligible) and all(_finite(r['training_prior_probability']) for r in eligible)
        p=statistics.mean(r['probability'] for r in eligible) if complete else None
        output.append({'participant_id':person,'target':rows[0]['target'],'eligible':bool(eligible),
                       'recordings_total':len(rows),'eligible_recordings':len(eligible),
                       'predicted_eligible_recordings':sum(_finite(r['probability']) for r in eligible),
                       'probability':p,'prediction':int(p>=.5) if p is not None else None,
                       'training_prior_probability':statistics.mean(r['training_prior_probability'] for r in eligible) if prior_ready else None,
                       'abstention_reason':None if complete else 'no_full_window_recordings' if not eligible else 'incomplete_eligible_recording_predictions',
                       'probability_calibrated':False})
    return output


def fit_recording_assistance(recordings):
    cohort,rows=recording_rows(recordings)
    support=_support([r for r in rows if r['eligible']])
    if support['people']>=2 and support['classes']==[0,1]:validate_stage1_provenance(cohort,MODES)
    fit=_fit(rows)
    return {**fit,'status':'fit_complete_no_validation_claim' if fit['model'] else fit['status'],
            'version':VERSION,'support':support,'usable_training_support':fit['support'],
            'recordings':rows,'features':list(FEATURES),
            'probability_calibrated':False,'independent_people':support['people'],
            'interpretation':'Secondary recording-unit assignment model; existing person-aggregate baseline remains separate'}


def predict_recording_assistance(model,recordings):
    """Score new-person recording sequences without consuming target labels."""
    if model.get('features')!=list(FEATURES) or model.get('modes')!=list(MODES):
        raise ValueError('Recording-unit model schema must retain the fixed six modes and18 predictors')
    cohort,rows=recording_rows(recordings,require_targets=False)
    training_sources={identity[2] for identity in model['training_recordings']}
    if any(r['participant_id'] in model['training_participants'] or r['source_sha256'] in training_sources for r in cohort):
        raise ValueError('Do not describe training people/sources as new-person recording inference')
    validate_stage1_provenance(cohort,MODES)
    return _predict(model,rows)


def evaluate_recording_assistance(recordings,*,outer_folds=None):
    cohort,rows=recording_rows(recordings);people=sorted({r['participant_id'] for r in rows})
    support=_support([r for r in rows if r['eligible']]);folds=[];predictions=[]
    ready=support['people']>=3 and support['classes']==[0,1] and isinstance(outer_folds,dict) and set(outer_folds)==set(people)
    if not ready:
        reason='insufficient_people_or_classes' if support['people']<3 or support['classes']!=[0,1] else 'missing_nested_stage1_predictions'
        predictions=_predict(None,rows,reason=reason)
    else:
        expected={_identity(r):(r['target'],r['target_source'],r['source_duration_seconds']) for r in rows}
        for held in people:
            sources,native=recording_rows(outer_folds[held])
            if {_identity(r):(r['target'],r['target_source'],r['source_duration_seconds']) for r in native}!=expected:
                raise ValueError('Nested recording-unit inputs changed sources, identities, durations or assignments')
            test_sources=[r for r in sources if r['participant_id']==held]
            provenance=validate_stage1_provenance(sources,MODES,forbidden_participants=[held],forbidden_recordings=test_sources)
            train=[r for r in native if r['participant_id']!=held];test=[r for r in native if r['participant_id']==held]
            fit=_fit(train);usable=[r for r in train if r['eligible'] and any(_finite(v) for v in r['features'].values())]
            person_targets={r['participant_id']:r['target'] for r in usable}
            prior=statistics.mean(person_targets.values()) if person_targets else None
            predicted=_predict(fit['model'],test,reason=fit['reason'],fold=held,prior=prior)
            predictions.extend(predicted)
            folds.append({'held_out_participant':held,'status':fit['status'],'reason':fit['reason'],'model':fit['model'],
                          'training_support':fit['support'],'stage1_provenance':provenance})
        by_identity={_identity(r):r for r in predictions};predictions=[by_identity[_identity(r)] for r in rows]
    eligible=[r for r in predictions if r['eligible']];aggregate=_people(predictions);eligible_people=[r for r in aggregate if r['eligible']]
    complete=ready and bool(eligible) and all(_finite(r['probability']) for r in eligible)
    person_complete=complete and bool(eligible_people) and all(_finite(r['probability']) for r in eligible_people)
    return {'version':VERSION,'status':'complete_nested_recording_evaluation' if complete else 'partial_or_unsupported_nested_recording_evaluation',
            'support':support,'features':list(FEATURES),'modes':list(MODES),'folds':folds,'recording_predictions':predictions,
            'person_aggregate_predictions':aggregate,
            'recording_metrics':_metrics(eligible) if complete else None,
            'recording_training_prior_baseline':_metrics(eligible,'training_prior_probability') if ready else None,
            'person_aggregate_metrics':_metrics(eligible_people,person_balanced=False) if person_complete else None,
            'person_training_prior_baseline':_metrics(eligible_people,'training_prior_probability',person_balanced=False) if ready else None,
            'coverage':{'recordings_total':len(rows),'eligible_recordings':len(eligible),
                        'ineligible_recordings':len(rows)-len(eligible),'predicted_eligible_recordings':sum(_finite(r['probability']) for r in eligible),
                        'eligible_people':len(eligible_people),'independent_people':len(people),'all_eligible_predicted':complete,
                        'successful_fold_only_metrics':False},'probability_calibrated':False,
            'target_boundary':'Recorded assigned condition, not verified actual assistance use',
            'evaluation_scope':'Outer-person-held-out with nested Stage1 exclusion; recordings remain clustered within people'}
