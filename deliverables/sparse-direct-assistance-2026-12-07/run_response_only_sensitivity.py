"""Post hoc response-window scope sensitivity; same selection algorithm."""
import hashlib
import json
from pathlib import Path
import sys

repo = Path.cwd().resolve()
sys.path.insert(0, str(repo))
from analysis.pilot_features.sparse_direct_assistance import evaluate, KS, FROZEN_STAGE1_FEATURES

output = Path(__file__).resolve().parent/'selected_window_sensitivity'
output.mkdir(exist_ok=True)
policy = '''# Post hoc response-only scope sensitivity

The primary full1487-window sparse results (all four procedures3/7) were seen
before this supplementary scope was added. The earlier feature-association
tables used1410 selected response windows; prompt-region handling is a known
confound. Therefore apply the IDENTICAL sparse selection algorithm to those
existing response-window participant summaries. Do not expand candidates,
change C/k/rank/cutoff, reverse scores, select a winner or replace primary.
Always report all four variants and both scopes. This is not newly prespecified
or independent confirmation. No final deployment model is needed here.
'''
p = output/'POLICY.md'
if p.exists():
    assert p.read_text()==policy
else:
    p.write_text(policy)
source=repo/'.local-data/analysis/direct-feature-assistance-2026-12-07/direct_vs_two_stage/supplementary_selected_1410/participant_rows.json'
rows=json.loads(source.read_text());names=list(FROZEN_STAGE1_FEATURES)
results={f'fixed_k{k}_C1':evaluate(rows,names,nested=False,fixed_k=k) for k in KS}
results['nested_k_C']=evaluate(rows,names,nested=True)
summary=dict(role='Posthocresponse-window sensitivity afterprimaryresults; notprimaryorwinnerselection',
             independent_people=7,windows=1410,recordings=83,source=str(source),
             source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
             parent_implementation_sha256=hashlib.sha256((repo/'analysis/pilot_features/sparse_direct_assistance.py').read_bytes()).hexdigest(),
             policy_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
             results={k:dict(metrics=v['metrics'],selected_feature_frequency=v['selected_feature_frequency'],
                            chosen_k_by_outer_fold=[f['k'] for f in v['folds']],
                            chosen_C_by_outer_fold=[f['C'] for f in v['folds']]) for k,v in results.items()})
(output/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
(output/'full_results.json').write_text(json.dumps(results,indent=2,allow_nan=False))
(output/'participant_rows.json').write_text(json.dumps(rows,indent=2,allow_nan=False))
print(json.dumps(summary,indent=2))
