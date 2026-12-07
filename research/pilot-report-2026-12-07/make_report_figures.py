"""Print-sized figures compiled from sealed pilot analyses; no model fitting."""
import json, csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent/'figures'
NUM=json.loads((Path(__file__).resolve().parent/'contributions/numeric-manifest.json').read_text())
plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],'font.size':10,'axes.titlesize':11,'axes.labelsize':10,'xtick.labelsize':9,'ytick.labelsize':9,'savefig.dpi':240})
EN={'conditional_phrase_candidate_count':'Conditional-expression candidates','model_gaze_pitch_mean_deg':'Camera-relative gaze pitch','immediate_repetition_count':'Immediate token repetitions','head_relative_hold_fraction':'Head relative low-motion fraction','model_gaze_yaw_mean_deg':'Camera-relative gaze yaw','silent_pause_fraction':'Internal pause fraction','model_gaze_speed_mean_deg_s':'Gaze angular speed','silent_pause_count':'Internal pause count','silent_pause_rate_per_valid_minute':'Internal pause rate','head_pitch_mean_deg':'Head pitch','head_yaw_mean_deg':'Head yaw','relative_gaze_return_count':'Gaze baseline-return count','phrase_repetition_count':'Phrase repetitions','tentative_phrase_candidate_count':'Tentative-expression candidates','head_speed_mean_deg_s':'Head angular speed','relative_gaze_excursion_count':'Gaze excursion count','relative_gaze_excursion_during_nonvad_fraction':'Non-VAD excursion fraction','relative_gaze_excursion_occupancy':'Gaze excursion occupancy'}
def save(fig,name):
    fig.savefig(OUT/(name+'.png'),facecolor='white',bbox_inches='tight');plt.close(fig)

fig,ax=plt.subplots(figsize=(6.4,4.3));ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis('off')
def box(x,y,w,h,label):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.012',facecolor='#F1F3F5',edgecolor='#444444',linewidth=.7));ax.text(x+w/2,y+h/2,label,ha='center',va='center',fontsize=10)
def arrow(a,b):ax.annotate('',xy=b,xytext=a,arrowprops={'arrowstyle':'->','color':'#333333','lw':1})
box(.05,.81,.9,.15,'Seven participants: 3 assigned assisted, 4 unassisted\n12 fixed-order interview questions per person')
box(.05,.56,.42,.15,'Camera + microphone\n5-second feature windows')
box(.54,.56,.41,.15,'Retrospective interval reports\nSix overlapping protocol modes')
arrow((.3,.81),(.26,.71));arrow((.72,.81),(.74,.71))
box(.05,.30,.42,.15,'Stage 1: features → mode scores\nParticipant-held-out prediction')
arrow((.26,.56),(.26,.45));arrow((.73,.56),(.47,.4))
box(.05,.04,.42,.15,'Stage 2: mode-score summaries\n→ assigned condition')
arrow((.26,.30),(.26,.19))
box(.54,.30,.41,.15,'Direct route: sparse features\n→ assigned condition')
arrow((.47,.63),(.74,.45))
box(.54,.04,.41,.15,'Complementary analyses\nReports, context, gaze, redundancy')
arrow((.74,.30),(.74,.19))
save(fig,'pipeline')

profiles=NUM['original_reported_profiles']['participant_profiles']
modes=[('taking-in','Taking in information'),('remembering','Remembering'),('working-out','Working out an answer'),('wording','Choosing wording'),('following','Following wording'),('mixed','Mixed activity')]
fig,axes=plt.subplots(2,3,figsize=(6.4,5.1),layout='constrained',sharey=True)
for ax,(mode,label) in zip(axes.flat,modes):
    for group,color,marker in [(0,'#0072B2','o'),(1,'#D55E00','^')]:
        own=[r for r in profiles if int(r['target'])==group]; y=[100*float(r[mode]) for r in own]
        ax.scatter(group+np.linspace(-.14,.14,len(y)),y,color=color,marker=marker,s=25,zorder=3)
        ax.hlines(np.mean(y),group-.23,group+.23,color='black',lw=1.4)
    ax.set_title(label,fontsize=10);ax.set_xticks([0,1],['U (4)','A (3)']);ax.set_ylim(-2,61);ax.grid(axis='y',alpha=.2);ax.spines[['top','right']].set_visible(False)
for ax in axes[:,0]:ax.set_ylabel('Reported share (%)')
save(fig,'reported_modes')

rows=NUM['original18_ranking']['rows']
fig,ax=plt.subplots(figsize=(6.4,6.2),layout='constrained')
for i,r in enumerate(rows):
    ax.plot([r['loo_score_min'],r['loo_score_max']],[i,i],color='#BBBBBB',lw=3)
    ax.scatter(r['observed_rank_separation_0_to_100'],i,color='#0072B2',s=26,zorder=3)
ax.set_yticks(range(18),[EN[r['feature'].split('.')[-1]] for r in rows],fontsize=9.2)
ax.invert_yaxis();ax.set_xlim(-2,103);ax.set_xlabel('Observed rank separation (0–100)');ax.grid(axis='x',alpha=.2);ax.spines[['top','right']].set_visible(False)
save(fig,'feature_ranking')

ex=json.loads((ROOT/'research/pilot-report-readiness-2026-12-07/data-diagnostics/extended_results.json').read_text())
task=[r for r in ex['task_groups'] if r['feature'].endswith('conditional_phrase_candidate_count')]
fig,ax=plt.subplots(figsize=(6.4,3.5),layout='constrained');x=np.arange(4)
ax.bar(x-.17,[r['unassisted_per100tokens']*10 for r in task],width=.34,color='#0072B2',label='Unassisted (4)')
ax.bar(x+.17,[r['assisted_per100tokens']*10 for r in task],width=.34,color='#D55E00',label='Assigned assisted (3)')
ax.set_xticks(x,[r['task'].title() for r in task]);ax.set_ylabel('Candidates / 1,000 recognized tokens');ax.legend(frameon=False,fontsize=9);ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.15)
save(fig,'task_conditional')

cases=list(csv.DictReader((ROOT/'research/pilot-report-readiness-2026-12-07/data-diagnostics/participant_role_means.csv').open())) if (ROOT/'research/pilot-report-readiness-2026-12-07/data-diagnostics/participant_role_means.csv').exists() else []
print({'figures':[p.name for p in OUT.glob('*.png')]})
