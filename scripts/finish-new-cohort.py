"""Finish the current local extraction jobs, then run the cohort ML pipeline."""
from pathlib import Path
import json
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
AUDIT = ROOT / '.local-data/extraction-audit/new-cohort-2026-12-07'
RAW = ROOT / '.local-data/results/new-cohort-2026-12-07'
FEATURES = ROOT / '.local-data/results/cohort-three-person-features-2026-12-07'
MODELS = ROOT / '.local-data/models/cohort-three-person-2026-12-07'
sources = [RAW / 'P06', RAW / 'P03']


def save(name, data):
    (AUDIT / name).write_text(json.dumps(data, indent=2) + '\n')


def main():
    print('Waiting for both ongoing research-profile source extractions.', flush=True)
    while True:
        states = {}
        for source in sources:
            path = source / 'batch.json'
            if path.exists():
                states[source.name] = json.loads(path.read_text())
        save('finish-progress.json', {'stage': 'source_extraction',
             'finished_sources': {name: row['status'] for name, row in states.items()}})
        failed = {name: row for name, row in states.items() if row['status'] != 'complete'}
        if failed:
            raise RuntimeError('An extraction source finished incompletely: ' + json.dumps(failed))
        if len(states) == len(sources):
            break
        time.sleep(20)
    from pilot_features.research_pipeline import build_research_dataset
    from pilot_features.two_stage import run_two_stage
    save('finish-progress.json', {'stage': 'combine_research_features'})
    print('All new recordings extracted; combining old and new source-bound features.', flush=True)
    if (FEATURES / 'run.json').exists():
        feature_result = json.loads((FEATURES / 'run.json').read_text())
    else:
        feature_result = build_research_dataset([ROOT / '.local-data/results/397_MMLA', *sources], FEATURES)
    if feature_result['status'] != 'complete':
        raise RuntimeError('Combined research features are incomplete')
    save('finish-progress.json', {'stage': 'participant_held_out_models', 'feature_counts': feature_result['counts']})
    print('Training on the combined cohort with participant-held-out folds.', flush=True)
    if (MODELS / 'run.json').exists():
        result = json.loads((MODELS / 'run.json').read_text())
    else:
        result = run_two_stage(FEATURES, MODELS)
    audits = []
    for name in ('verify_combined.py', 'audit_ml.py'):
        path = AUDIT / name
        if path.exists():
            print('Running independent audit: ' + name, flush=True)
            completed = subprocess.run([sys.executable, str(path)], cwd=ROOT, capture_output=True, text=True)
            (AUDIT / (name + '.log')).write_text(completed.stdout + completed.stderr)
            audits.append({'script': name, 'returncode': completed.returncode})
            if completed.returncode:
                raise RuntimeError('Independent audit needs inspection: ' + name)
    save('finish-progress.json', {'stage': 'completed', 'models': str(MODELS), 'features': str(FEATURES),
                                  'counts': result['counts'], 'stage2': result['stage2'], 'audits': audits})
    print(json.dumps({'features': str(FEATURES), 'models': str(MODELS), 'stage2': result['stage2']}, indent=2), flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        save('finish-error.json', {'error_type': type(exc).__name__, 'error': str(exc)})
        raise
