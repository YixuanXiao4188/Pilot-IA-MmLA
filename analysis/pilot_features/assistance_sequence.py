"""Sequence descriptors and a provenance-guarded second-stage assignment model.

Probability trajectories are predictors; recording/person IDs and assistance
targets never enter the feature matrix. Global Stage1 OOF predictions do not
alone establish nested Stage2 evaluation. Caller-supplied outer-fold Stage1
predictions must exclude the outer test people from EVERY generating model.
Current single-person/single-condition data must return no fitted model/scores.
"""
from __future__ import annotations

from itertools import combinations, permutations
import math
import re
import statistics

VERSION = "assistance-sequence-1.1"
RULES = {"positive_probability_threshold": .5, "adjacency_tolerance_seconds": 1e-6,
         "minimum_fit_people": 2, "minimum_evaluation_people": 3,
         "minimum_fit_people_per_class": 1,
         "logistic_c": 1., "classification_threshold": .5}
MODES = ("taking-in", "remembering", "working-out", "wording", "following", "mixed")
_FORBIDDEN = re.compile(r"assistan|assisted|unassisted|target|condition|participant|response.?id|source.?sha|ground.?truth", re.I)


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _labels(labels):
    labels = tuple(labels)
    if not labels or len(labels) != len(set(labels)) or any(not isinstance(x,str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,63}",x) or _FORBIDDEN.search(x) or x not in MODES for x in labels):
        raise ValueError("Use unique declared behavior-mode labels, never assistance targets or identity fields")
    return labels


def feature_definitions(labels=MODES):
    labels = _labels(labels)
    definitions = {}
    for label in labels:
        for suffix, definition, unit in [
            ("probability_mean", "Exposure-weighted mean of actual supplied mode probabilities.", "probability"),
            ("probability_std", "Exposure-weighted probability SD; no hard-label substitution.", "probability"),
            ("consecutive_absolute_change_mean", "Mean absolute probability change over adjacent valid cell pairs only.", "probability"),
            ("consecutive_absolute_change_per_second_mean", "Mean absolute change divided by the distance between adjacent cell midpoints.", "probability/second"),
            ("lag1_autocorrelation", "Pearson correlation of adjacent probability pairs from valid runs of at least3 cells; null if zero variance.", "correlation"),
            ("above_half_exposure_fraction", "Observed probability>=0.5 duration divided by valid-probability duration.", "fraction"),
            ("observed_positive_run_count", "Number of contiguous observed >=0.5 runs; boundary-censored runs retained as observed fragments.", "observed runs"),
            ("observed_dwell_mean_s", "Mean observed positive-run duration; censored fragments are lower bounds, not complete episode durations.", "seconds"),
            ("longest_observed_dwell_s", "Longest contiguous observed positive-run duration; no bridging nulls, time gaps or region changes.", "seconds"),
            ("complete_dwell_mean_s", "Mean positive-run duration only when bookended by adjacent observed <0.5 cells.", "seconds"),
            ("threshold_crossing_rate_per_valid_minute", "Adjacent observed threshold crossings divided by valid probability exposure.", "crossings/valid minute"),
        ]:
            definitions[label+"."+suffix] = dict(definition=definition,unit=unit)
    for left,right in combinations(labels,2):
        prefix=f"pair[{left}|{right}]."
        definitions[prefix+"probability_product_mean"] = dict(definition="Exposure-weighted same-cell probability product where both modes are observed; not an exclusive-state probability.",unit="probability product")
        definitions[prefix+"above_half_coactivation_fraction"] = dict(definition="Fraction of jointly observed exposure with both mode probabilities>=0.5.",unit="fraction")
    for left,right in permutations(labels,2):
        prefix=f"lag[{left}->{right}]."
        definitions[prefix+"probability_product_mean"] = dict(definition="Mean previous-left times current-right probability over adjacent valid pairs; descriptive lag product, not a transition probability.",unit="probability product")
        definitions[prefix+"exclusive_handoff_count"] = dict(definition="Count of adjacent left-only>=0.5 to right-only>=0.5 changes with all four probabilities observed.",unit="observed transitions")
    return definitions


def _adjacent(previous,current):
    return (abs(previous['end']-current['start']) <= RULES['adjacency_tolerance_seconds']
            and previous.get('region_id') == current.get('region_id'))


def _windows(recording,labels):
    out=[];previous=None
    for source in recording.get('windows',[]):
        a,b=source.get('start'),source.get('end')
        if not _finite(a) or not _finite(b) or a<0 or b<=a:
            raise ValueError("Sequence windows need finite nonnegative positive-duration source intervals")
        if previous is not None and a<previous-1e-9:
            raise ValueError("Sequence windows overlap or are unsorted")
        probabilities=source.get('probabilities')
        if not isinstance(probabilities,dict) or set(probabilities)-set(labels):
            raise ValueError("Only declared mode probabilities may enter sequence predictors")
        clean={}
        for label in labels:
            p=probabilities.get(label)
            if p is not None and (not _finite(p) or not 0<=p<=1):
                raise ValueError("Use finite probabilities in[0,1] or null; never hard labels/NaN")
            clean[label]=p
        out.append({**source,'probabilities':clean})
        previous=b
    return out


def _weighted(values):
    total=sum(w for _,w in values)
    if not total:return None,None,0.
    mean=sum(v*w for v,w in values)/total
    return mean,math.sqrt(max(0.,sum(w*(v-mean)**2 for v,w in values)/total)),total


def _correlation(pairs):
    if len(pairs)<2:return None
    x=[a for a,b in pairs];y=[b for a,b in pairs]
    mx,my=statistics.mean(x),statistics.mean(y)
    xx=sum((v-mx)**2 for v in x);yy=sum((v-my)**2 for v in y)
    if xx<=1e-15 or yy<=1e-15:return None
    return max(-1.,min(1.,sum((a-mx)*(b-my) for a,b in pairs)/math.sqrt(xx*yy)))


def summarize_sequence(recording, labels=MODES):
    """Summarize supplied probabilities; this function does not certify OOF.

    Original order and half-open source intervals are checked. Nulls, temporal
    gaps and explicit region boundaries break runs/pairs independently by mode.
    Probability0/1 are permitted values, but hard labels are never converted.
    """
    labels=_labels(labels);windows=_windows(recording,labels)
    features={};exposures={};diagnostics={}
    total=sum(w['end']-w['start'] for w in windows)
    threshold=RULES['positive_probability_threshold']
    for label in labels:
        values=[(w['probabilities'][label],w['end']-w['start']) for w in windows if w['probabilities'][label] is not None]
        mean,std,seconds=_weighted(values)
        prefix=label+'.'
        features[prefix+'probability_mean']=mean;features[prefix+'probability_std']=std
        runs=[];current=[]
        for window in windows:
            valid=window['probabilities'][label] is not None
            if current and (not valid or not _adjacent(current[-1],window)):
                runs.append(current);current=[]
            if valid:current.append(window)
        if current:runs.append(current)
        pairs=[(a,b) for run in runs for a,b in zip(run,run[1:])]
        differences=[abs(a['probabilities'][label]-b['probabilities'][label]) for a,b in pairs]
        speeds=[d/((b['start']+b['end']-a['start']-a['end'])/2) for (a,b),d in zip(pairs,differences)]
        features[prefix+'consecutive_absolute_change_mean']=statistics.mean(differences) if differences else None
        features[prefix+'consecutive_absolute_change_per_second_mean']=statistics.mean(speeds) if speeds else None
        corr_pairs=[(a['probabilities'][label],b['probabilities'][label]) for run in runs if len(run)>=3 for a,b in zip(run,run[1:])]
        features[prefix+'lag1_autocorrelation']=_correlation(corr_pairs)
        positive=sum(w for p,w in values if p>=threshold)
        features[prefix+'above_half_exposure_fraction']=positive/seconds if seconds else None
        dwell=[];complete=[];censored=0;crossings=0
        for run in runs:
            active=[];before=None
            for i,window in enumerate(run):
                state=window['probabilities'][label]>=threshold
                if i and state!=(run[i-1]['probabilities'][label]>=threshold):crossings+=1
                if state:
                    if not active:before=run[i-1] if i else None
                    active.append(window)
                elif active:
                    dt=active[-1]['end']-active[0]['start'];dwell.append(dt)
                    if before is not None:complete.append(dt)
                    else:censored+=1
                    active=[];before=None
            if active:
                dwell.append(active[-1]['end']-active[0]['start']);censored+=1
        features[prefix+'observed_positive_run_count']=len(dwell) if seconds else None
        features[prefix+'observed_dwell_mean_s']=statistics.mean(dwell) if dwell else None
        features[prefix+'longest_observed_dwell_s']=max(dwell,default=0.) if seconds else None
        features[prefix+'complete_dwell_mean_s']=statistics.mean(complete) if complete else None
        features[prefix+'threshold_crossing_rate_per_valid_minute']=crossings*60/seconds if seconds and pairs else None
        exposures[label]={'valid_seconds':seconds,'total_window_seconds':total,'valid_fraction':seconds/total if total else None,
                          'valid_cell_count':len(values),'adjacent_valid_pair_count':len(pairs),
                          'autocorrelation_pair_count':len(corr_pairs),'valid_run_count':len(runs),
                          'censored_positive_run_count':censored,'complete_positive_run_count':len(complete)}
    for left,right in combinations(labels,2):
        values=[(w['probabilities'][left],w['probabilities'][right],w['end']-w['start']) for w in windows
                if all(w['probabilities'][x] is not None for x in (left,right))]
        seconds=sum(w for a,b,w in values);prefix=f'pair[{left}|{right}].'
        features[prefix+'probability_product_mean']=sum(a*b*w for a,b,w in values)/seconds if seconds else None
        features[prefix+'above_half_coactivation_fraction']=sum(w for a,b,w in values if a>=threshold and b>=threshold)/seconds if seconds else None
        exposures[prefix]={'joint_valid_seconds':seconds,'joint_valid_cells':len(values)}
    for left,right in permutations(labels,2):
        pairs=[(a,b) for a,b in zip(windows,windows[1:]) if _adjacent(a,b)
               and a['probabilities'][left] is not None and b['probabilities'][right] is not None]
        full=[(a,b) for a,b in pairs if a['probabilities'][right] is not None and b['probabilities'][left] is not None]
        prefix=f'lag[{left}->{right}].'
        features[prefix+'probability_product_mean']=statistics.mean(a['probabilities'][left]*b['probabilities'][right] for a,b in pairs) if pairs else None
        features[prefix+'exclusive_handoff_count']=sum(a['probabilities'][left]>=threshold and a['probabilities'][right]<threshold
                                                       and b['probabilities'][right]>=threshold and b['probabilities'][left]<threshold for a,b in full) if full else None
        exposures[prefix]={'adjacent_valid_pair_count':len(pairs),'fully_observed_pair_count':len(full)}
    if set(features)!=set(feature_definitions(labels)):raise RuntimeError('Sequence feature schema mismatch')
    return {'participant_id':recording.get('participant_id'),'response_id':recording.get('response_id'),
            'source_sha256':recording.get('source_sha256'),'features':features,'exposures':exposures,
            'metadata':{'rule_version':VERSION,'labels':list(labels),'rules':RULES,'window_count':len(windows),
                        'observed_window_seconds':total,'feature_definitions':feature_definitions(labels),
                        'stage1_provenance_verified':False,
                        'interpretation':'Descriptors of supplied probability trajectories, not observed behavioral ground truth or assistance estimates.',
                        'run_censoring':'Observed dwell fragments can be lower bounds; complete dwell requires both observed below-threshold bookends.',
                        'missingness':'Null probabilities, source gaps and region changes break transitions and runs; no interpolation.'}}


def _cohort(recordings,target_kind):
    if target_kind not in {'assigned_condition','actual_assistance_use'}:raise ValueError('Declare assigned_condition or actual_assistance_use target_kind')
    rows=[];seen=set();sources={};person_targets={};provenance=set();synthetic_flags=set()
    for recording in recordings:
        person,response,source=(recording.get(x) for x in ('participant_id','response_id','source_sha256'))
        if not all(isinstance(x,str) and x for x in (person,response,source)) or not re.fullmatch(r'[0-9a-fA-F]{64}',source):
            raise ValueError('Every recording needs participant_id,response_id and a64-digit source SHA256 outside predictors')
        source=source.lower()
        identity=(person,response)
        if identity in seen:raise ValueError('Duplicate recording identity')
        seen.add(identity)
        if source in sources:raise ValueError('Duplicate source footage must not count as independent recordings or cross folds')
        sources[source]=person
        if target_kind=='assigned_condition':
            condition=recording.get('assigned_condition')
            if condition not in {'assisted','unassisted'}:raise ValueError('Assignment target needs explicit assisted/unassisted condition; unknown is not negative')
            if recording.get('target_source','assigned_condition')!='assigned_condition':raise ValueError('Do not mix assignment and actual-use reference tracks')
            target=int(condition=='assisted');reference='assigned_condition'
            if recording.get('target') is not None and (type(recording['target']) not in (int,bool) or recording['target']!=target):
                raise ValueError('Target conflicts with recorded assignment')
        else:
            target=recording.get('target');reference=recording.get('target_source')
            if type(target) is not int or target not in (0,1) or recording.get('assessable') is not True or reference not in {'independent_researcher','participant_report','synthetic_control'}:
                raise ValueError('Actual-use track needs an assessable explicit binary reference and declared independent/report/synthetic provenance')
        provenance.add(reference)
        if person in person_targets and person_targets[person]!=target:raise ValueError('Participant aggregation requires consistent person-level targets; do not silently collapse changing use/conditions')
        person_targets[person]=target
        synthetic_flags.add(recording.get('synthetic_control') is True)
        rows.append({**recording,'source_sha256':source,'target':target,'target_source':reference})
    if len(provenance)>1:raise ValueError('Evaluate target provenance tracks separately')
    if len(synthetic_flags)>1:raise ValueError('Keep synthetic software controls separate from actual participant recordings')
    return rows


def _support(rows):
    people={r['participant_id']:r['target'] for r in rows}
    return {'people':len(people),'recordings':len(rows),'negative_people':sum(x==0 for x in people.values()),
            'positive_people':sum(x==1 for x in people.values()),'classes':sorted(set(people.values()))}


def _estimable(support):
    """Mathematical fitting gate, never an evidence-strength/power claim."""
    return (support['people']>=RULES['minimum_fit_people'] and
            min(support['negative_people'],support['positive_people'])>=RULES['minimum_fit_people_per_class'])


def _record_tokens(recording):
    p,r,h=(recording[x] for x in ('participant_id','response_id','source_sha256'))
    if not all(isinstance(x,str) and x for x in (p,r,h)) or not re.fullmatch(r'[0-9a-fA-F]{64}',h):
        raise ValueError('Prediction provenance requires explicit recording/person/source identifiers')
    return {r,h.lower(),p+'/'+r,p+'::'+r}


def validate_stage1_provenance(recordings,labels=MODES,*,forbidden_participants=(),forbidden_recordings=()):
    """Reject self-person and outer-test leakage in declared generating models.

    This validates provided provenance assertions, not undisclosed model training.
    Empty/unsupported mode predictions carry no learned probability and need no
    fabricated model provenance. Recording-held-out within one person cannot
    satisfy the participant-independent training contract.
    """
    labels=_labels(labels);checked=0
    outer_people=set(forbidden_participants);outer_tokens=set()
    for recording in forbidden_recordings:outer_tokens.update(_record_tokens(recording))
    for recording in recordings:
        self_tokens=_record_tokens(recording)
        for window in _windows(recording,labels):
            if not any(p is not None for p in window['probabilities'].values()):continue
            p=window.get('prediction_provenance',recording.get('prediction_provenance'))
            if not isinstance(p,dict) or p.get('out_of_fold') is not True:
                raise ValueError('Stage2 training/evaluation requires explicitly out-of-fold Stage1 probabilities')
            people=p.get('training_participants');training=p.get('training_recordings')
            if not isinstance(people,list) or not people or any(not isinstance(x,str) or not x for x in people):raise ValueError('Stage1 provenance needs nonempty explicit training_participants')
            if not isinstance(training,list) or not training or any(not isinstance(x,str) or not x for x in training):raise ValueError('Stage1 provenance needs nonempty explicit training_recordings identifiers')
            if recording['participant_id'] in people:raise ValueError('Within-person/recording-only OOF is not participant-independent Stage1 provenance')
            if set(people)&outer_people:raise ValueError('Outer held-out participant leaked into a Stage1 generating model')
            training_tokens={x.lower() if re.fullmatch(r'[0-9a-fA-F]{64}',x) else x for x in training}
            if training_tokens&(self_tokens|outer_tokens):raise ValueError('Self/outer-test recording or source leaked into Stage1 training')
            if p.get('probability_representation') in {'one_hot','hard_label','hard_label_one_hot'}:raise ValueError('Do not substitute one-hot hard labels for mode probabilities')
            checked+=1
    return {'checked_probability_windows':checked,'participant_exclusion_checked':True,
            'outer_exclusion_checked':bool(outer_people),'verification':'Provided model provenance assertions checked; undisclosed training cannot be audited from predictions alone.'}


def _person_rows(recordings,summaries,features):
    persons={}
    for recording,summary in zip(recordings,summaries):persons.setdefault(recording['participant_id'],[]).append((recording,summary))
    out=[]
    for person,items in sorted(persons.items()):
        values={};support={}
        for name in features:
            observed=[summary['features'].get(name) for _,summary in items if _finite(summary['features'].get(name))]
            values[name]=statistics.mean(observed) if observed else None;support[name]=len(observed)
        out.append({'participant_id':person,'target':items[0][0]['target'],'target_source':items[0][0]['target_source'],
                    'features':values,'recording_support':support,'recording_count':len(items),
                    'aggregation':'Equal-recording mean of observed sequence descriptors per person; not pooled full-person dwell or autocorrelation.'})
    return out


def _feature_names(labels,features):
    allowed=feature_definitions(labels);names=list(allowed) if features is None else list(features)
    if not names or len(names)!=len(set(names)) or any(x not in allowed for x in names):raise ValueError('Use only unique explicitly registered probability-sequence predictors; identity/targets are prohibited')
    return names


def _train(rows,features,labels):
    import numpy as np
    from scipy.optimize import minimize
    from scipy.special import expit
    x=np.asarray([[r['features'][k] if r['features'][k] is not None else np.nan for k in features] for r in rows],dtype=float)
    y=np.asarray([r['target'] for r in rows],dtype=float)
    if set(y)!={0.,1.}:raise ValueError('Both classes required in every Stage2 training fold')
    means=[];scales=[];enabled=[]
    for column in x.T:
        observed=column[np.isfinite(column)];mean=float(observed.mean()) if len(observed) else 0.
        sd=float(observed.std()) if len(observed) else 0.
        means.append(mean);scales.append(sd if sd>1e-12 else 1.);enabled.append(bool(len(observed) and sd>1e-12))
    if not any(enabled):return None
    z=((np.where(np.isfinite(x),x,means)-means)/scales)[:,np.asarray(enabled)]
    prevalence=float(y.mean())
    def objective(theta):
        beta,bias=theta[:-1],theta[-1];logit=z@beta+bias
        residual=expit(logit)-y
        return float(np.sum(np.logaddexp(0,logit)-y*logit)+.5*np.dot(beta,beta)),np.r_[z.T@residual+beta,residual.sum()]
    initial=np.zeros(z.shape[1]+1);initial[-1]=math.log(prevalence/(1-prevalence))
    opt=minimize(objective,initial,method='L-BFGS-B',jac=True,options={'maxiter':2000,'gtol':1e-8})
    if not opt.success:raise ValueError('Fixed Stage2 logistic optimization failed: '+str(opt.message))
    return {'rule_version':VERSION,'method':'L2 logistic C=1 with unpenalized intercept; one equal row per person',
            'labels':list(labels),'features':features,'means':means,'scales':scales,'enabled':enabled,
            'coefficients':opt.x[:-1].tolist(),'intercept':float(opt.x[-1]),'training_prevalence':prevalence,
            'training_participants':[r['participant_id'] for r in rows],
            'probability_calibrated':False,'feature_transform':'Training-only observed mean imputation/standardization; no identity, quality/support indicators or target metadata predictors.'}


def _predict_rows(model,rows):
    import numpy as np
    from scipy.special import expit
    names=model['features'];enabled=np.asarray(model['enabled'],dtype=bool)
    result=[]
    for row in rows:
        values=np.asarray([row['features'].get(k) if row['features'].get(k) is not None else np.nan for k in names],dtype=float)
        usable=bool(np.any(np.isfinite(values[enabled])))
        if usable:
            x=((np.where(np.isfinite(values),values,model['means'])-model['means'])/model['scales'])[enabled]
            probability=float(expit(x@np.asarray(model['coefficients'])+model['intercept']))
        else:probability=None
        result.append({'participant_id':row['participant_id'],'probability':probability,
                       'prediction':int(probability>=RULES['classification_threshold']) if probability is not None else None,
                       'abstention_reason':None if usable else 'all_informative_sequence_features_missing'})
    return result


def _base(target_kind,labels):
    return {'status':None,'model':None,'probabilities':[],'held_out_predictions':[],
            'metadata':{'rule_version':VERSION,'rules':RULES,'labels':list(labels),'target_kind':target_kind,
                        'target_boundary':'Recorded assistance assignment is not verified actual assistance use.' if target_kind=='assigned_condition' else 'Predicts the declared actual-use reference track; its validity depends on that reference.',
                        'support_policy':'A fit needs at least2 usable people and both classes. LOPO evaluation needs at least3 people overall; each fold independently needs both training classes. These are mathematical estimability gates, not adequate sample size or validation evidence. Recording counts never substitute for people.',
                        'headline_policy':'Metrics require predictions for every eligible held-out person; partial folds are retained explicitly and are never aggregated into a successful-fold-only headline.',
                        'end_to_end_nested_validation_established':False,'probability_calibrated':False},
            'recording_summaries':[],'participant_summaries':[]}


def fit_assistance(recordings,labels=MODES,*,features=None,target_kind='assigned_condition'):
    """Fit a final future Stage2 model; no held-out performance claim is made.

    Class/person feasibility is checked before requiring unavailable Stage1
    provenance, so current single-person data safely emits no model or scores.
    """
    labels=_labels(labels);names=_feature_names(labels,features);rows=_cohort(list(recordings),target_kind)
    result=_base(target_kind,labels);result['metadata']['support']=_support(rows)
    result['metadata']['synthetic_controls_only']=bool(rows) and all(r.get('synthetic_control') is True for r in rows)
    summaries=[summarize_sequence(r,labels) for r in rows]
    people=_person_rows(rows,summaries,names)
    result.update(recording_summaries=summaries,participant_summaries=people)
    if not _estimable(result['metadata']['support']):
        result['status']='insufficient_classes_and_people';return result
    result['metadata']['stage1_provenance']=validate_stage1_provenance(rows,labels)
    usable=[r for r in people if any(_finite(v) for v in r['features'].values())]
    result['metadata']['usable_support']=_support(usable)
    if not _estimable(result['metadata']['usable_support']):
        result['status']='insufficient_classes_and_people';return result
    model=_train(usable,names,labels)
    if model is None:result['status']='no_informative_sequence_features';return result
    model['target_kind']=target_kind;model['target_source']=rows[0]['target_source']
    model['synthetic_controls_only']=result['metadata']['synthetic_controls_only']
    model['training_recordings']=sorted(r['response_id'] for r in rows)
    model['training_source_sha256']=sorted(r['source_sha256'] for r in rows)
    result.update(status='fit_complete_no_validation_claim',model=model)
    return result


def predict_assistance(model,recordings,labels=MODES):
    """Predict genuinely new people only; abstain on all missing informative data."""
    labels=_labels(labels)
    if list(labels)!=model.get('labels'):raise ValueError('Stage2 label schema mismatch')
    recordings=list(recordings)
    for r in recordings:
        if r.get('participant_id') in model['training_participants'] or r.get('response_id') in model.get('training_recordings',[]) or str(r.get('source_sha256','')).lower() in model.get('training_source_sha256',[]):
            raise ValueError('Do not report in-sample Stage2 person/recording/source predictions as held-out')
    validate_stage1_provenance(recordings,labels)
    summaries=[summarize_sequence(r,labels) for r in recordings]
    # Prediction does not require or consume assignment/target labels.
    neutral=[{**r,'target':None,'target_source':None} for r in recordings]
    people=_person_rows(neutral,summaries,model['features'])
    return _predict_rows(model,people)


def evaluate_assistance(recordings,labels=MODES,*,outer_folds=None,features=None,target_kind='assigned_condition'):
    """Participant-held-out Stage2 evaluation on caller-supplied nested Stage1.

    outer_folds maps each held-out participant to a complete corresponding list
    of original recordings with fold-specific probabilities/provenance. Every
    inner generating model must exclude the outer test person and their sources.
    Ordinary global OOF trajectories are deliberately insufficient here.
    """
    labels=_labels(labels);names=_feature_names(labels,features);rows=_cohort(list(recordings),target_kind)
    result=_base(target_kind,labels);support=_support(rows);result['metadata']['support']=support
    result['metadata']['synthetic_controls_only']=bool(rows) and all(r.get('synthetic_control') is True for r in rows)
    if support['people']<RULES['minimum_evaluation_people'] or not _estimable(support):
        result['status']='insufficient_classes_and_people';return result
    people=sorted({r['participant_id'] for r in rows})
    if not isinstance(outer_folds,dict) or set(outer_folds)!=set(people):
        result['status']='missing_nested_stage1_predictions';return result
    expected={(r['participant_id'],r['response_id']):(r['source_sha256'],r['target'],r['target_source']) for r in rows}
    folds=[];predictions=[]
    for held in people:
        fold_rows=_cohort(outer_folds[held],target_kind)
        actual={(r['participant_id'],r['response_id']):(r['source_sha256'],r['target'],r['target_source']) for r in fold_rows}
        if actual!=expected:raise ValueError('Nested Stage1 fold changed recording identities, sources or targets')
        test=[r for r in fold_rows if r['participant_id']==held]
        provenance=validate_stage1_provenance(fold_rows,labels,forbidden_participants=[held],forbidden_recordings=test)
        summaries=[summarize_sequence(r,labels) for r in fold_rows]
        aggregate=_person_rows(fold_rows,summaries,names)
        train=[r for r in aggregate if r['participant_id']!=held and any(_finite(v) for v in r['features'].values())]
        held_rows=[r for r in aggregate if r['participant_id']==held]
        fold_support=_support(train)
        fold={'held_out_participant':held,'training_participants':[r['participant_id'] for r in train],
              'training_support':fold_support,'model':None,'stage1_provenance':provenance}
        prediction={'participant_id':held,'target':held_rows[0]['target'],'probability':None,'prediction':None,
                    'abstention_reason':None,'training_prior_probability':statistics.mean(r['target'] for r in train) if train else None}
        if not _estimable(fold_support):
            fold['status']='insufficient_training_people_or_classes'
            prediction['abstention_reason']=fold['status']
        else:
            model=_train(train,names,labels)
            if model is None:
                fold['status']='no_informative_sequence_features'
                prediction['abstention_reason']=fold['status']
            else:
                prediction.update(_predict_rows(model,held_rows)[0])
                fold.update(status='complete' if prediction['probability'] is not None else 'abstained_missing_inputs',model=model)
        prediction['fold_status']=fold['status']
        predictions.append(prediction)
        folds.append(fold)
    scored=[r for r in predictions if r['probability'] is not None]
    metrics=None
    if len(scored)==len(people):
        tp=sum(r['target']==1 and r['prediction']==1 for r in scored);tn=sum(r['target']==0 and r['prediction']==0 for r in scored)
        fp=sum(r['target']==0 and r['prediction']==1 for r in scored);fn=sum(r['target']==1 and r['prediction']==0 for r in scored)
        sensitivity=tp/(tp+fn) if tp+fn else None;specificity=tn/(tn+fp) if tn+fp else None
        metrics={'people_scored':len(scored),'people_total':len(people),'confusion':{'tp':tp,'tn':tn,'fp':fp,'fn':fn},
                 'accuracy':(tp+tn)/len(scored),'sensitivity':sensitivity,'specificity':specificity,
                 'balanced_accuracy':(sensitivity+specificity)/2 if sensitivity is not None and specificity is not None else None,
                 'brier_score':statistics.mean((r['probability']-r['target'])**2 for r in scored)}
    result.update(status='complete_provenance_checked_nested_evaluation' if len(scored)==len(people) else 'partial_or_abstained_nested_evaluation',
                  folds=folds,held_out_predictions=predictions,metrics=metrics,
                  coverage={'people_scored':len(scored),'people_total':len(people),'fraction':len(scored)/len(people),
                            'all_people_scored':len(scored)==len(people),'successful_fold_only_metrics':False})
    result['metadata']['evaluation_scope']='Participant-held-out Stage2 on caller-supplied outer-fold-specific Stage1 probabilities; declared provenance checked, Stage1 not retrained by this helper.'
    return result
