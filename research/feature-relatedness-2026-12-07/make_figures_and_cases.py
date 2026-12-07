"""Publication-support figures and a descriptive representation-disagreement table."""
import csv,json,hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
EN={
 'conditional_phrase_candidate_count':'Conditional-expression candidates',
 'model_gaze_pitch_mean_deg':'Camera-relative gaze pitch',
 'immediate_repetition_count':'Immediate token repetitions',
 'head_relative_hold_fraction':'Head relative low-motion fraction',
 'model_gaze_yaw_mean_deg':'Camera-relative gaze yaw',
 'silent_pause_fraction':'Internal pause fraction',
 'model_gaze_speed_mean_deg_s':'Model gaze angular speed',
 'silent_pause_count':'Internal pause count',
 'silent_pause_rate_per_valid_minute':'Internal pause rate',
 'head_pitch_mean_deg':'Head pitch', 'head_yaw_mean_deg':'Head yaw',
 'relative_gaze_return_count':'Gaze baseline-return count',
 'phrase_repetition_count':'Phrase repetitions',
 'tentative_phrase_candidate_count':'Tentative-expression candidates',
 'head_speed_mean_deg_s':'Head angular speed',
 'relative_gaze_excursion_count':'Gaze excursion count',
 'relative_gaze_excursion_during_nonvad_fraction':'Non-VAD gaze excursion fraction',
 'relative_gaze_excursion_occupancy':'Overall gaze excursion occupancy'}

def read(path):
 with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def main():
 rows=json.loads((OUT/'ranking/feature_ranking.json').read_text())
 fig,ax=plt.subplots(figsize=(10.5,8.5),layout='constrained')
 for i,r in enumerate(rows):
  ax.plot([r['loo_score_min'],r['loo_score_max']],[i,i],color='#aaaaaa',linewidth=3,zorder=1)
  ax.scatter(r['observed_rank_separation_0_to_100'],i,color='#0072B2',s=38,zorder=3)
 ax.set_yticks(range(len(rows)),[EN[r['feature'].split('.')[-1]] for r in rows],fontsize=9)
 ax.invert_yaxis();ax.set_xlim(-2,103);ax.grid(axis='x',alpha=.2)
 ax.set_xlabel('Observed rank separation (0–100); not predictive accuracy')
 ax.set_title('A few descriptors show most of the observed condition separation')
 ax.spines[['top','right']].set_visible(False)
 fig.supxlabel('Seven people. Points: full cohort. Lines: range after omitting each person, not confidence intervals. Scores do not prove unique contribution.',fontsize=8)
 for suffix in ['png','pdf']:fig.savefig(OUT/f'feature_rank_separation.{suffix}',dpi=180,facecolor='white')
 plt.close(fig)
 profiles=read(OUT/'reported-modes/participant_mode_profiles.csv')
 modes=[('taking-in','Taking in information'),('remembering','Remembering'),('working-out','Working out an answer'),
        ('wording','Choosing wording'),('following','Following existing wording'),('mixed','Mixed activity')]
 fig,axes=plt.subplots(2,3,figsize=(11.5,7.2),layout='constrained',sharey=True)
 for ax,(mode,label) in zip(axes.flat,modes):
  for group,color,marker in [(0,'#0072B2','o'),(1,'#D55E00','^')]:
   own=sorted([r for r in profiles if int(r['target'])==group],key=lambda r:r['alias'])
   yy=[100*float(r[mode]) for r in own];xx=group+np.linspace(-.16,.16,len(own))
   ax.scatter(xx,yy,color=color,marker=marker,s=36,zorder=3)
   ax.hlines(np.mean(yy),group-.24,group+.24,color='#222222',linewidth=2)
  ax.set_title(label,fontsize=11);ax.set_xticks([0,1],['Unassisted(n=4)','Assigned-assisted(n=3)'],fontsize=8)
  ax.set_ylim(-2,65);ax.grid(axis='y',alpha=.2);ax.spines[['top','right']].set_visible(False)
 for ax in axes[:,0]:ax.set_ylabel('Reported time share (%)')
 fig.suptitle('Retrospective mode profiles differ within this pilot sample',fontsize=13)
 fig.supxlabel('Each point is one person; bars are means. Denominator: time covered by six protocol reports; labels can overlap. No corrected significant group effects.',fontsize=8)
 for suffix in ['png','pdf']:fig.savefig(OUT/f'reported_mode_profiles.{suffix}',dpi=180,facecolor='white')
 plt.close(fig)
 ref_path=OUT/'reported-modes/retrospective_report_reference.json'
 direct_path=ROOT/'deliverables/sparse-direct-assistance-2026-12-07/selected_window_sensitivity/full_results.json'
 mode_path=ROOT/'.local-data/models/cohort-seven-person-2026-12-07/stage2_evaluation.json'
 report=json.loads(ref_path.read_text())['folds']
 direct={r['held_person']:r for r in json.loads(direct_path.read_text())['nested_k_C']['folds']}
 estimated={r['participant_id']:r for r in json.loads(mode_path.read_text())['held_out_predictions']}
 cases=[]
 for r in report:
  d=direct[r['held_person']];e=estimated[r['held_person']]
  assert r['target']==d['target']==e['target']
  cases.append(dict(alias=r['held_alias'],target=r['target'],raw_response_prediction=d['prediction'],
                    reported_mode_reference_prediction=r['prediction'],estimated_mode_pipeline_prediction=e['prediction'],
                    raw_probability=d['probability'],reported_probability=r['probability'],estimated_probability=e['probability'],
                    scope_warning='Representations and recording/time support differ; descriptive error comparison, not paired superiority or a selected fusion rule'))
 with (OUT/'representation_case_matrix.csv').open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,fieldnames=list(cases[0]));w.writeheader();w.writerows(cases)
 (OUT/'figure_case_receipt.json').write_text(json.dumps(dict(people=7,features=18,modes=6,
      case_rows=len(cases),no_fusion_trained=True,
      source_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [ref_path,direct_path,mode_path]},
      code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2))
 print({'figures':2,'case_rows':len(cases)})

if __name__=='__main__':main()
