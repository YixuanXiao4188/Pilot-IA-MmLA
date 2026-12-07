"""Finish the seven-person cohort from sealed completed local raw inference.

Raw partial flags are preserved. Only explicitly supported ASR alignment
partials are admitted to a new, provenance-bound research derivation.
"""
from pathlib import Path
import json
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / '.local-data/extraction-audit/new-cohort-2026-12-07'
RAW = ROOT / '.local-data/results/new-cohort-2026-12-07'
FEATURES = ROOT / '.local-data/results/cohort-seven-person-features-2026-12-07'
MODELS = ROOT / '.local-data/models/cohort-seven-person-2026-12-07'
DELIVERY = ROOT / 'deliverables/cohort-seven-person-2026-12-07'
SOURCES = [RAW / name for name in ('P06', 'P03', 'P04', 'P05', 'P02', 'P01')]


def save(data):
    path = AUDIT / 'finish-progress.json'
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def command(name, arguments):
    print('Running ' + name, flush=True)
    with (AUDIT / (name + '.log')).open('w') as log:
        result = subprocess.run([sys.executable, *map(str, arguments)], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f'{name} failed ({result.returncode}); inspect its saved log')


def main():
    print('Waiting for six new source exports; prior development source is preserved.', flush=True)
    while True:
        states = {}
        for source in SOURCES:
            path = source / 'batch.json'
            if path.is_file():
                state = json.loads(path.read_text())
                if state.get('failures'):
                    raise RuntimeError('Raw extraction failures: ' + json.dumps(state['failures']))
                clips = state.get('clips', [])
                paths = [Path(clip['receipt']) for clip in clips]
                if (len(clips) != 15 or len({clip['response_id'] for clip in clips}) != 15
                        or not all(path.is_file() for path in paths)):
                    raise RuntimeError(f'{source.name}: expected15 canonical source receipts in the terminal batch')
                canonical = [json.loads(path.read_text()) for path in paths]
                if len({row['source']['sha256'] for row in canonical}) != 15:
                    raise RuntimeError('A terminal batch duplicates source footage: ' + source.name)
                if any(row.get('extractors_completed') is not True for row in canonical):
                    raise RuntimeError('A terminal batch still contains a failed raw engine: ' + source.name)
                states[source.name] = {'original_status': state['status'], 'canonical_receipts': len(paths),
                                       'preserved_attempt_receipts': len(list((source / 'clips').rglob('extraction.json')))}
        save({'stage': 'source_extraction', 'expected_new_exports': 6, 'finished_sources': states})
        if len(states) == len(SOURCES):
            break
        time.sleep(20)

    from pilot_features.research_pipeline import build_research_dataset
    from pilot_features.two_stage import run_two_stage
    save({'stage': 'combine_research_features', 'finished_sources': states})
    if (FEATURES / 'run.json').is_file():
        features = json.loads((FEATURES / 'run.json').read_text())
    else:
        features = build_research_dataset([ROOT / '.local-data/results/397_MMLA', *SOURCES], FEATURES,
                                          allow_partial_derivations=True)
    if features['status'] != 'complete' or features['counts']['participants'] != 7 or features['counts']['clips'] != 105:
        raise RuntimeError('Combined feature derivation did not finish with all105sources/7people')
    save({'stage': 'participant_held_out_models', 'feature_counts': features['counts']})
    if (MODELS / 'run.json').is_file():
        model = json.loads((MODELS / 'run.json').read_text())
    else:
        model = run_two_stage(FEATURES, MODELS)
    save({'stage': 'independent_audits', 'feature_counts': features['counts'], 'model_counts': model['counts']})
    command('verify_combined', [AUDIT / 'verify_combined.py', '--root', FEATURES, '--model-root', MODELS,
                                '--verify-derived', '--require-complete'])
    command('audit_ml', [AUDIT / 'audit_ml.py', MODELS])
    save({'stage': 'package_results', 'feature_counts': features['counts'], 'stage2': model['stage2']})
    command('package-cohort', [ROOT / 'scripts/package-cohort-results.py', '--features', FEATURES,
                              '--models', MODELS, '--out', DELIVERY, '--audit-root', AUDIT])
    save({'stage': 'completed', 'features': str(FEATURES), 'models': str(MODELS), 'delivery': str(DELIVERY),
          'feature_counts': features['counts'], 'model_counts': model['counts'], 'stage2': model['stage2'],
          'stage2_recording_unit': model.get('stage2_recording_unit')})
    print(json.dumps({'features': str(FEATURES), 'models': str(MODELS), 'delivery': str(DELIVERY),
                      'stage2': model['stage2']}, indent=2), flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        (AUDIT / 'finish-error.json').write_text(json.dumps({'error_type': type(exc).__name__, 'error': str(exc)}, indent=2)+'\n')
        raise
