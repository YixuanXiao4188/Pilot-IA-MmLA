"""Exploratory task normalization, influence diagnostics and manuscript figures."""
import csv,hashlib,json
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[3];OUT=Path(__file__).resolve().parent

def read(p):
 with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def write(p,rows):
 with p.open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
 source=ROOT/'deliverables/direct-feature-assistance-2026-12-07/native_token_normalization/recording_rates.csv'
 raw=read(source);g=defaultdict(list)
 for r in raw:
  if r['candidates_per_100_recognized_tokens']!='':
   g[r['feature'],r['participant_id'],r['alias'],r['assigned_condition'],r['question_id'].split('-')[0]].append(float(r['candidates_per_100_recognized_tokens']))
 persons=[dict(feature=k[0],participant_id=k[1],alias=k[2],assigned_condition=k[3],task=k[4],
               value_per100tokens=float(np.mean(v)),recordings=len(v)) for k,v in sorted(g.items())]
 groups=[]
 for feature in sorted({r['feature'] for r in persons}):
  for task in ['case','fermi','logic','behavioral']:
   a=[r['value_per100tokens'] for r in persons if r['feature']==feature and r['task']==task and r['assigned_condition']=='assisted']
   u=[r['value_per100tokens'] for r in persons if r['feature']==feature and r['task']==task and r['assigned_condition']=='unassisted']
   groups.append(dict(feature=feature,task=task,n_assisted=len(a),n_unassisted=len(u),
                      assisted_per100tokens=float(np.mean(a)),unassisted_per100tokens=float(np.mean(u)),
                      difference_per100tokens=float(np.mean(a)-np.mean(u))))
 write(OUT/'task_token_normalized_participants.csv',persons)
 write(OUT/'task_token_normalized_groups.csv',groups)
 contrasts=[r for r in read(OUT/'interview_minus_reading_participants.csv')
            if r['feature']=='research_visual.model_gaze_pitch_mean_deg']
 influence=[]
 for omit in [None]+[r['participant_id'] for r in contrasts]:
  kept=[r for r in contrasts if r['participant_id']!=omit]
  a=[float(r['value']) for r in kept if r['target']=='1'];u=[float(r['value']) for r in kept if r['target']=='0']
  influence.append(dict(omitted_participant=omit or 'none',omitted_alias=next((r['alias'] for r in contrasts if r['participant_id']==omit),'none'),
                        n_assisted=len(a),n_unassisted=len(u),assisted_task_change=float(np.mean(a)),
                        unassisted_task_change=float(np.mean(u)),difference=float(np.mean(a)-np.mean(u))))
 write(OUT/'gaze_task_contrast_leave_one_person.csv',influence)
 result=dict(exploratory=True,no_significance_tests=True,
             scope='Task-normalized rates are post hoc extensions of previously selected two lexical fields, not additional confirmatory tests.',
             source_token_rates_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
             source_gaze_contrasts_sha256=hashlib.sha256((OUT/'interview_minus_reading_participants.csv').read_bytes()).hexdigest(),
             task_groups=groups,gaze_case_influence=influence)
 (OUT/'extended_results.json').write_text(json.dumps(result,indent=2))
 figures(persons,contrasts)
 print(json.dumps({'task_rows':len(persons),'group_rows':len(groups),'influence_rows':len(influence)}))

def figures(persons,contrasts):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,ax=plt.subplots(figsize=(8.5,5.8),layout='constrained')
 for r in contrasts:
  y=[float(r['interview']),float(r['reading'])];group=int(r['target'])
  ax.plot([0,1],y,color='#D55E00' if group else '#0072B2',marker='^' if group else 'o',alpha=.85,
          label=('Assigned-assisted (n=3)' if group else 'Unassisted (n=4)') if r['alias'] in ['P01','P02'] else None)
  ax.annotate(r['alias'],(0,y[0]),xytext=(-26,3),textcoords='offset points',fontsize=9)
  dy={'P02':7,'P04':-11,'P03':-11,'P06':6,'P07':17}.get(r['alias'],3)
  ax.annotate(r['alias'],(1,y[1]),xytext=(7,dy),textcoords='offset points',fontsize=9)
 ax.set_xticks([0,1],['Interview response windows','Final reading / paraphrasing task'])
 ax.set_xlim(-.18,1.20);ax.set_ylabel('Camera-relative model gaze pitch (degrees; uncalibrated)')
 ax.set_title('Model gaze pitch differs between interview and final-task recordings')
 ax.grid(axis='y',alpha=.25);ax.spines[['top','right']].set_visible(False);ax.legend(loc='lower left',fontsize=9)
 fig.supxlabel('Within-person task contrast; final reading is not pretreatment calibration. Lines are individual people.',fontsize=9)
 for suffix in ['png','pdf']:fig.savefig(OUT/f'gaze_interview_reading.{suffix}',dpi=180,facecolor='white')
 plt.close(fig)
 fig,axes=plt.subplots(1,4,figsize=(13,4.7),layout='constrained',sharey=True)
 for ax,task in zip(axes,['case','fermi','logic','behavioral']):
  rr=[r for r in persons if r['task']==task and r['feature']=='research_speech.conditional_phrase_candidate_count']
  for group,color,marker in [('unassisted','#0072B2','o'),('assisted','#D55E00','^')]:
   rs=sorted([r for r in rr if r['assigned_condition']==group],key=lambda r:r['alias']);center=int(group=='assisted')
   xx=center+np.linspace(-.14,.14,len(rs)); yy=[r['value_per100tokens']*10 for r in rs]
   ax.scatter(xx,yy,color=color,marker=marker,s=35,zorder=3)
   ax.hlines(np.mean(yy),center-.23,center+.23,color='#222222',linewidth=2)
  ax.set_xticks([0,1],['Unassisted','Assisted'],rotation=15);ax.set_title(task.capitalize());ax.grid(axis='y',alpha=.2)
  ax.spines[['top','right']].set_visible(False)
 axes[0].set_ylabel('Conditional-expression candidates / 1,000 ASR tokens')
 fig.suptitle('The lexical group pattern changes across question families',fontsize=13)
 fig.supxlabel('Each point is one person (3 assigned-assisted, 4 unassisted); bars are means. Fixed task order; exploratory, no significance tests.',fontsize=9)
 for suffix in ['png','pdf']:fig.savefig(OUT/f'conditional_by_task.{suffix}',dpi=180,facecolor='white')
 plt.close(fig)

if __name__=='__main__':main()
