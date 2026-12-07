"""Training-only sparse feature selection with nested participant validation.

Exploratory follow-up; previous results and the fixed 18 candidate definitions
remain unchanged. This evaluates the complete selection procedure, not a feature
list selected using all seven outcomes and retrospectively tested on them.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .direct_feature_assistance import metrics
from .two_stage import FROZEN_STAGE1_FEATURES

KS = (1, 2, 3)
CS = (.01, .1, 1.)
POLICY = """# Sparse direct-model follow-up: fixed before new fits

This is exploratory follow-up on the same seven previously inspected people.
No previous result is replaced. No post hoc probability reversal is a learner.

Use the same 18 fixed raw candidates and matched full1487 interview-window,
83-recording, equal-recording participant means as the previous direct18 model.
Only participants are independent rows. Do not use mode labels as predictors.

Within every training set, rank nonconstant observed candidates by absolute
rank-biserial group separation; break equal scores by lexical field name. Save
all ranks and ties. Ranking is refitted for EACH inner training set of five and
for outer training sets of six. Neither held values nor held labels select or
standardize features. Nulls are imputed using training-only observed means;
constant/all-missing columns are disabled. No missingness predictors are added.

Always report fixed k=1,2,3, C=1 outer participant LOPO models, as separate
prescribed comparisons with the old k=18,C=1 model. Additionally evaluate ONE
nested procedure: inner participant LOPO chooses k in {1,2,3}, C in {.01,.1,1}
by mean Brier loss; ties within1e-12 prefer fewer features, then smaller C.
Refit ranking/preprocessing/model on all six outer-training people; predict
the outer held person once. Fixed sigmoid threshold .5; no class reweighting,
test-driven orientation, calibration, threshold search or candidate expansion.
L2 logistic objective=sum binary CE + ||beta||^2/(2*C); intercept unpenalized.

Fit a final all-seven model using its own inner selection separately. That
final list is for future use; its training result is not validation of the list.
The outer predictions evaluate the adaptive selection algorithm. Save every
inner rank, configuration, probability, training membership, model and score.
Use Brier as primary selection/description criterion, accuracy supplementary.
Show fixed p=.5 and fold-training-prior references; do not market prior0/7.
All results remain exploratory because these people have been examined before.
"""


def finite(x):
    return isinstance(x, (float, int)) and not isinstance(x, bool) and math.isfinite(x)


def rank_features(rows, names):
    if len({r['participant_id'] for r in rows}) != len(rows):
        raise ValueError('One row per independent person is required')
    ranks = []
    for name in names:
        pairs = [(r['features'].get(name), r['target']) for r in rows if finite(r['features'].get(name))]
        a = [float(x) for x, y in pairs if y == 1]
        u = [float(x) for x, y in pairs if y == 0]
        observed = a+u
        enabled = bool(a and u and np.ptp(observed) > 1e-12)
        score = float(np.mean(np.sign(np.asarray(a)[:, None]-np.asarray(u)[None, :]))) if a and u else None
        ranks.append(dict(feature=name, rank_biserial=score,
                          absolute_score=abs(score) if score is not None else None,
                          enabled=enabled, observed_assisted=len(a), observed_unassisted=len(u)))
    ranks.sort(key=lambda r: (not r['enabled'], -round(r['absolute_score'] or 0., 12), r['feature']))
    ties = Counter(round(r['absolute_score'], 12) for r in ranks if r['enabled'])
    for position, row in enumerate(ranks, 1):
        row['position'] = position
        row['tie_group_size'] = ties[round(row['absolute_score'], 12)] if row['enabled'] else None
    return dict(training_people=[r['participant_id'] for r in rows], ranks=ranks)


def selected_names(ranking, k):
    return [r['feature'] for r in ranking['ranks'] if r['enabled']][:k]


def fit(rows, names, c):
    if c <= 0 or set(r['target'] for r in rows) != {0, 1}:
        raise ValueError('Positive C and both target classes required')
    if len({r['participant_id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate training person')
    y = np.array([r['target'] for r in rows], dtype=float)
    raw = np.array([[r['features'].get(n) if finite(r['features'].get(n)) else np.nan for n in names]
                    for r in rows], dtype=float).reshape(len(rows), len(names))
    means, scales, enabled = [], [], []
    for col in raw.T:
        observed = col[np.isfinite(col)]
        mean = float(observed.mean()) if len(observed) else 0.
        sd = float(observed.std()) if len(observed) else 0.
        on = bool(len(observed) and sd > 1e-12)
        means.append(mean); scales.append(sd if on else 1.); enabled.append(on)
    prior = float(y.mean())
    initial_intercept = math.log(prior/(1-prior))
    model = dict(features=list(names), C=c, means=means, scales=scales, enabled=enabled,
                 training_people=[r['participant_id'] for r in rows], training_prevalence=prior,
                 probability_calibrated=False, constant_fallback=not any(enabled))
    if not any(enabled):
        return {**model, 'coefficients': [], 'intercept': initial_intercept,
                'optimizer': {'success': True, 'status': 'training_prior_constant_fallback'}}
    x = ((np.where(np.isfinite(raw), raw, means)-means)/scales)[:, np.array(enabled)]
    design = np.c_[x, np.ones(len(x))]
    penalty = np.diag([1/c]*x.shape[1]+[0.])
    def objective(theta):
        z = design@theta
        loss = np.sum(np.logaddexp(0., z)-y*z)+.5*(theta@penalty@theta)
        return float(loss), design.T@(expit(z)-y)+penalty@theta
    def hessian(theta):
        p = expit(design@theta); v = p*(1-p)
        return design.T@(v[:, None]*design)+penalty
    initial = np.zeros(design.shape[1]); initial[-1] = initial_intercept
    opt = minimize(objective, initial, jac=True, hess=hessian, method='trust-exact',
                   options={'gtol': 1e-7, 'maxiter': 1000})
    if not opt.success or not np.isfinite(opt.x).all():
        raise RuntimeError(f'Optimizer failed: {opt.message}; gradient={opt.jac}')
    return {**model, 'coefficients': opt.x[:-1].tolist(), 'intercept': float(opt.x[-1]),
            'optimizer': {'success': True, 'iterations': int(opt.nit), 'loss': float(opt.fun),
                          'gradient_max_abs': float(np.max(np.abs(opt.jac)))}}


def predict(model, row):
    if model['constant_fallback']:
        return float(expit(model['intercept']))
    x = []
    observed = False
    for j, name in enumerate(model['features']):
        if model['enabled'][j]:
            value = row['features'].get(name)
            observed |= finite(value)
            x.append((value-model['means'][j])/model['scales'][j] if finite(value) else 0.)
    if not observed:
        raise ValueError('Held participant has no observed informative feature')
    return float(expit(np.dot(x, model['coefficients'])+model['intercept']))


def tune(training, names, *, ks=KS, cs=CS):
    # Crucially ranks are calculated inside each inner train split, not once
    # on all six people before treating one of those same six as validation.
    inner = []
    for held in training:
        train = [r for r in training if r['participant_id'] != held['participant_id']]
        ranking = rank_features(train, names)
        candidates = []
        for k in ks:
            chosen = selected_names(ranking, k)
            for c in cs:
                model = fit(train, chosen, c)
                p = predict(model, held)
                candidates.append(dict(k=k, C=c, features=chosen, probability=p,
                                       brier=(p-held['target'])**2, model=model))
        inner.append(dict(held_person=held['participant_id'], target=held['target'], ranking=ranking,
                          candidates=candidates))
    scores = [dict(k=k, C=c, mean_brier=float(np.mean([next(v['brier'] for v in f['candidates']
                   if v['k'] == k and v['C'] == c) for f in inner]))) for k in ks for c in cs]
    minimum = min(r['mean_brier'] for r in scores)
    chosen = min((r for r in scores if r['mean_brier'] <= minimum+1e-12), key=lambda r: (r['k'], r['C']))
    return dict(training_people=[r['participant_id'] for r in training], chosen=chosen, scores=scores,
                inner_folds=inner)


def evaluate(rows, names, *, nested, fixed_k=None):
    folds = []
    for held in rows:
        train = [r for r in rows if r['participant_id'] != held['participant_id']]
        tuning = tune(train, names) if nested else None
        k = tuning['chosen']['k'] if tuning else fixed_k
        c = tuning['chosen']['C'] if tuning else 1.
        ranking = rank_features(train, names)
        chosen = selected_names(ranking, k)
        model = fit(train, chosen, c)
        p = predict(model, held)
        folds.append(dict(held_person=held['participant_id'], target=held['target'], probability=p,
                          prediction=int(p >= .5), k=k, C=c, features=chosen, ranking=ranking,
                          model=model, tuning=tuning))
    return dict(metrics=metrics([f['target'] for f in folds], [f['probability'] for f in folds]), folds=folds,
                selected_feature_frequency=dict(Counter(n for f in folds for n in f['features'])))


def run(repo, output):
    assert (output/'POLICY.md').read_text() == POLICY, 'Save fixed policy before fitting'
    source = repo/'.local-data/analysis/direct-feature-assistance-2026-12-07/direct_vs_two_stage/primary_full_matched_1487/participant_rows.json'
    rows = json.loads(source.read_text())
    names = list(FROZEN_STAGE1_FEATURES)
    assert len(rows) == 7 and len(names) == 18
    assert all(all(finite(r['features'][n]) for n in names) for r in rows)
    results = {f'fixed_k{k}_C1': evaluate(rows, names, nested=False, fixed_k=k) for k in KS}
    results['nested_k_C'] = evaluate(rows, names, nested=True)
    final_tuning = tune(rows, names)
    final_ranking = rank_features(rows, names)
    final_names = selected_names(final_ranking, final_tuning['chosen']['k'])
    final_model = fit(rows, final_names, final_tuning['chosen']['C'])
    y = [r['target'] for r in rows]
    old_base = repo/'.local-data/analysis/direct-feature-assistance-2026-12-07/direct_vs_two_stage'
    old = json.loads((old_base/'summary.json').read_text())['scope_results']['primary_full_matched_1487']
    references = dict(fixed_half=metrics(y, [.5]*len(y)),
                      training_prior=metrics(y, [(sum(y)-target)/(len(y)-1) for target in y]),
                      old_direct18=old['direct_metrics'], old_two_stage=old['original_two_stage_metrics'])
    summary = dict(version='sparse-direct-assistance-1.0', completed_utc=datetime.now(timezone.utc).isoformat(),
                   exploratory=True, target='assigned condition; not independently verified use',
                   independent_people=len(rows), candidate_features=names,
                   source_participant_rows_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                   code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   policy_sha256=hashlib.sha256((output/'POLICY.md').read_bytes()).hexdigest(),
                   results={k: {'metrics': v['metrics'], 'selected_feature_frequency':v['selected_feature_frequency'],
                                'chosen_k_by_outer_fold':[f['k'] for f in v['folds']],
                                'chosen_C_by_outer_fold':[f['C'] for f in v['folds']]} for k,v in results.items()},
                   references=references, final_selected_features=final_names,
                   final_chosen_k_C=final_tuning['chosen'], threshold=.5,
                   scope='Same1487interviewwindows83nonemptyrecordings; equalrecordingparticipantmeans; oldfixed18candidateuniverse',
                   limitation='Previously inspected seven people; training-only nested feature selection does not create an untouched external validation set.')
    output.mkdir(parents=True, exist_ok=True)
    for name, data in [('summary.json', summary), ('full_results.json', results), ('final_model.json', final_model),
                       ('final_tuning.json', final_tuning), ('final_ranking.json', final_ranking), ('participant_rows.json', rows)]:
        (output/name).write_text(json.dumps(data, indent=2, allow_nan=False))
    with (output/'oof_predictions.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=['procedure','held_person','target','probability','prediction','k','C','features'])
        writer.writeheader()
        for procedure, data in results.items():
            for fold in data['folds']:
                writer.writerow(dict(procedure=procedure, **{k: fold[k] for k in ['held_person','target','probability','prediction','k','C']},
                                     features='|'.join(fold['features'])))
    return summary


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',type=Path,default=Path.cwd())
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    policy=args.output/'POLICY.md'
    if policy.exists():
        assert policy.read_text()==POLICY, 'Do not overwrite another analysis policy'
    else:
        policy.write_text(POLICY)
    print(json.dumps(run(args.repo.resolve(),args.output.resolve()),indent=2))
