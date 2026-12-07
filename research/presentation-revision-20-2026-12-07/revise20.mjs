// Revision of the existing editable deck: 20 slides total, no backups.
import fs from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
const DIR=path.dirname(fileURLToPath(import.meta.url));
const BG=JSON.parse(await fs.readFile(path.join(DIR,'motivation-background.json'),'utf8'));
const LEGACY=JSON.parse(await fs.readFile(path.join(DIR,'../presentation-release-2026-12-07/slide-content.json'),'utf8'));
const SKILL=(typeof process==='undefined'?null:process.env.PILOT_PRESENTATIONS_SKILL)||'/Users/yixuanxiao/.codex/plugins/cache/openai-primary-runtime/presentations/26.1205.12249/skills/presentations';
const {fillLayoutSlot}=await import(path.join(SKILL,'container_tools/native_layout_slots.mjs'));
const {makeSpeakerNotesParagraphs}=await import(path.join(SKILL,'container_tools/artifact_tool_utils.mjs'));
const C={navy:'#102D3C',teal:'#16788B',muted:'#526671',ink:'#152E3A',pale:'#F1F5F6'};
const map=[1,null,3,null,2,5,7,8,9,10,11,13,14,16,17,18,20,null,22,null];
const titles={
1:'AI assistance in\nmock interviews',2:'Why study AI assistance in interviews?',3:'IA explains thinking displays and coordination',4:'MMLA and AI research motivate our approach',5:'We test behavior and reported activity',6:'Seven people answered twelve fixed-order questions',7:'A 20-field core qualifies in 90.2% of windows',8:'We compare two-stage and direct models',9:'The assisted group reported more wording',10:'Unassisted P01 reported the most following',11:'Two features show the strongest group ordering',12:'Conditional-language differences reverse by task',13:'The 3.61° gaze gap has unresolved setup effects',14:'Mode recognition misses many reported windows',15:'Two-stage finds 1/3 assisted, sparse finds 2/3',16:'Sparse response features improve 1/7 to 5/7',17:'82% of reports last nearly ten seconds',18:'What we found and what it may mean',19:'Seven people limit predictive and causal claims',20:'Verify source events and test a new cohort'};
const subtitles={
2:'Practical motivation and the academic question',3:'Heller (2021) and Nielsen (2021) provide the empirical foundations',4:'Prior work supports multimodal measurement and task-specific explanations',5:'Three relationships connect measured behavior, participant reports and condition',6:'3 assigned assisted, 4 unassisted. 84 interview responses, 127.43 media minutes',7:'64 observed behavioral fields, 13 unavailable fields and 2 quality diagnostics',8:'Five-second features, L2 logistic models and participant holdout',9:'Wording: 30.73% versus 10.82%. Working out: 12.97% versus 34.28%',10:'P01: 54.11%, exceeding all assisted participants’ following-wording shares',11:'Conditional-expression candidates and camera-relative gaze pitch rank first',12:'Conditional-expression candidates per 1,000 recognized tokens',13:'Group differences persist in the final task and depend strongly on P05',14:'Lowering the prediction threshold raises recall but also false positives',15:'Both routes correctly classify 5/7 people overall, with different class outcomes',16:'The improvement depends on selecting response windows',17:'96.31% coverage coexists with an interval cap and delayed annotation',18:'Observed patterns generate explanations to test, rather than causal conclusions',19:'Results concern assigned condition within this corpus',20:'Targeted validation will strengthen the pilot more than another broad model search'};
const qualifies={
2:'Our recorded target is assigned condition. Actual suggestion exposure and uptake were not captured',
3:'These studies do not validate our six retrospective labels or a detector of private thought',
4:'Our gap: validated links among interview behavior, reported activity and assigned assistance',
6:'Researcher-assigned groups. External randomization is undocumented. Question family and order are confounded',
7:'Coverage establishes computability. Human event and gaze-angle accuracy remain unvalidated',
8:'Seven people remain seven independent observations. Unknown reports are excluded from mode fitting and metrics',
9:'Shares use six-protocol-reported time. No mode contrast survives correction: wording BH q = .3429',
10:'Retrospective reports and assigned condition are different evidence sources',
11:'Separation describes ordering in seven people. No raw-feature effect survives multiplicity correction',
12:'Assisted rates are higher in Fermi/logic and lower in case/behavioral questions. Fixed order remains confounded',
13:'Camera-relative model estimates. Screen position, viewing targets and psychological mechanisms remain unresolved',
14:'All six models have worse cross-entropy than training-report priors. Stage 2 still uses continuous scores',
15:'Assigned-condition prediction, seven people, no untouched test cohort or independently calibrated probabilities',
16:'Feature selection occurs inside training folds. Repeated cohort inspection keeps this comparison exploratory',
17:'678/827 intervals last at least 9.9 seconds. These are elapsed first-add delays, not active review durations',
18:'None of these patterns confirms reduced thinking, a psychological gaze mechanism or reliable actual-use detection',
19:'Recruitment, demographics, external allocation and ethics documentation also require completion',
20:'Pupil response remains a future extension requiring validated diameter and luminance/baseline controls'};
function tx(s,name,t,x,y,w,h,size='22pt',color=C.ink,bold=false){const a=s.shapes.add({name,geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{style:'solid',fill:'none',width:0}});a.text=t;a.text.style={typeface:'Arial',fontSize:size,color,bold,insets:0,autoFit:'none',verticalAlignment:'top'};return a;}
function all(s){return [...s.shapes.items,...s.placeholders.items];}
function named(s,name){const a=all(s).find(x=>x.name===name);if(!a)throw new Error('Missing '+name);return a;}
function set(s,name,value){named(s,name).text=value;}
function table(s,headers,rows,widths,h=370,size='21pt'){
 const vals=[headers,...rows];const t=s.tables.add({rows:vals.length,columns:headers.length,left:72,top:210,width:1136,height:h,columnWidths:widths,values:vals});t.borders.assign({style:'solid',fill:'#D1DBDF',width:.6});
 t.cells.block({row:0,column:0,rowCount:vals.length,columnCount:headers.length}).assign({margins:{top:8,bottom:8,left:12,right:12}});
 for(let i=0;i<vals.length;i++){t.rows[i].height=h/vals.length;for(let j=0;j<headers.length;j++){const c=t.getCell(i,j);c.fill=i===0?C.navy:(i%2===0?C.pale:'#FFFFFF');c.text.style={typeface:'Arial',fontSize:size,color:i===0?'#FFFFFF':C.ink,bold:i===0,alignment:'left',verticalAlignment:'middle'};}}
 return t;
}
function slots(s,layout,n){
 const vals=[titles[n],subtitles[n],'Source: Pilot study report and audited analyses, 7 December 2026',n<=4?'Motivation and background':n<=8?'Study and approach':n<=17?'Findings':'Discussion and next steps'];
 for(let i=0;i<4;i++)fillLayoutSlot(s,layout.placeholders.getAll().find(x=>x.placeholderIndex===i),vals[i]);
}
function notes(s,n,cues,extra=[]){
 const legacy=map[n-1]?LEGACY.slides[map[n-1]-1]:null;
 const sources=legacy?[...legacy.citations.map(x=>x.reference),...legacy.source_locators]:[];
 s.speakerNotes.text=makeSpeakerNotesParagraphs({cues,sources:[...sources,...extra]});
}
function background(s,n){const b=BG.slides.find(x=>x.position===n);slots(s,s.layout,n);
 if(n===2){b.visible_blocks.forEach((v,i)=>{const y=212+i*118;tx(s,'Panel heading',v.label,72,y,300,42,'23pt',C.teal,true);tx(s,'Motivation statement',v.text,400,y,800,95,'25pt');});}
 else if(n===4){table(s,['Foundation','What it contributes'],[
 ['MMLA and EZ-MMLA','Ochoa & Worsley (2016), Schneider et al. (2022): combine synchronized signals and check accuracy'],
 ['Cognitive offloading','Risko & Gilbert (2016): external resources can redistribute cognitive work'],
 ['AI-assisted work','Dell’Acqua et al. (2026): outcomes depend on the task and how support is used']],[350,786],355,'22pt');}
 notes(s,n,b.notes.cues,[...b.notes.sources.map(x=>x.full_citation),...b.notes.source_report_locators.map(x=>'Pilot study report '+x)]);
 set(s,'Source',n===4?'Sources: Ochoa & Worsley (2016), Schneider et al. (2022), Risko & Gilbert (2016), Dell’Acqua et al. (2026)':'Source: Pilot study report, sections 1–3');
}
export async function revise20({presentation}){
 if(presentation.slides.items.length!==32)throw new Error('Revision requires the original32-slide deck');
 const old=presentation.slides.items.slice();const layout=old[1].layout;const ordered=[];
 for(let n=1;n<=20;n++){
  let s;
  if(map[n-1])s=old[map[n-1]-1];else{s=presentation.slides.add({layoutId:layout.id,width:1280,height:720});s.background.fill='#FFFFFF';}
  ordered.push(s);
  if(n===1)continue;
  if(map[n-1]){set(s,'Title',titles[n]);set(s,'Subtitle',subtitles[n]);set(s,'Kicker',n<=4?'Motivation and background':n<=8?'Study and approach':n<=17?'Findings':'Discussion and next steps');}
  if(n===2||n===4)background(s,n);
  if(n===3){
   const changes=[['Panel heading','Heller (2021): doing thinking'],['Point 1','Talk, gaze and posture in children’s argumentative activities'],['Point 2','Displays gain meaning through activity sequence and others’ responses']];
   const heads=s.shapes.items.filter(x=>x.name==='Panel heading');heads[0].text=changes[0][1];heads[1].text='Nielsen (2021): talk and notes';
   const p1=s.shapes.items.filter(x=>x.name==='Point 1');p1[0].text=changes[1][1];p1[1].text='Talk and note-taking in institutional encounters';
   const p2=s.shapes.items.filter(x=>x.name==='Point 2');p2[0].text=changes[2][1];p2[1].text='Concurrent activity, suspension and resumption';
   set(s,'Interpretation limit','Our question: does assistance reorganize observable activity configurations?');
   notes(s,n,BG.slides[1].notes.cues,BG.slides[1].notes.sources.map(x=>x.full_citation));
  }
  if(n===5){const t=s.tables.items[0];const headers=['Background','Study and approach','Findings','Discussion'];const vals=['2–4','5–8','9–17','18–20'];for(let j=0;j<4;j++){t.getCell(0,j).value=headers[j];t.getCell(1,j).value=vals[j];}}
  if(n===6){set(s,'Procedure note','12 responses per person. Camera/audio capture, replay reports, then reading/paraphrase');}
  if(n===11){set(s,'Ranking note','Both top fields enter all 7 training-fold top-three sets. 12/18 descriptors never enter them');}
  if(n===12){set(s,'Unit','Native lexical candidates; source-event accuracy is not yet validated');}
  if(n===13){set(s,'Rival explanations','Omitting P05 changes the task-change contrast from +1.93° to −0.10°');notes(s,n,[...LEGACY.slides[13].notes,...LEGACY.slides[14].notes],LEGACY.slides[14].source_locators);}
  if(n===15){const t=s.tables.items[0];t.deleteRows({index:2,count:1});for(let i=0;i<4;i++)t.rows[i].height=78;set(s,'Reading the metric','5/7 = total correct. Assisted detections: 1/3 two-stage, 2/3 sparse');}
  if(n===16){const t=s.tables.items[0];t.deleteRows({index:3,count:2});const rows=[['All 18 inputs','1/7','1/7'],['Within-fold top 1, 2 or 3','3/7','5/7'],['Nested k = 1–3 and C','3/7','5/7']];for(let i=0;i<3;i++)for(let j=0;j<3;j++)t.getCell(i+1,j).value=rows[i][j];for(let i=0;i<4;i++)t.rows[i].height=82;}
  if(n===17){set(s,'Coverage distinction','Coverage alone does not verify precise timing or immediate recall');}
  if(n===18){slots(s,layout,n);table(s,['Observed finding','Interpretation to test'],[
   ['Wording +19.91 pp; working-out −21.31 pp','Assistance may shift activity toward formulation'],
   ['Conditional-language differences reverse by task','Question demands may shape language'],
   ['Gaze gap also appears in the final task','Participant and screen setup may explain it'],
   ['Both model routes classify 5/7 people','Different errors guide contextual case analysis']],[530,606],380,'20pt');notes(s,n,['Separate observed associations from explanations. None of these hypotheses is confirmed. Mode shares are retrospective and conditional. The gaze comparison is neither calibrated nor pretreatment. Five of seven does not establish generalization.'],['Pilot study report sections6–9','research/feature-relatedness-2026-12-07/RELATEDNESS-AND-INSIGHTS.md']);}
  if(n===19){const vals=['7 people, one condition each, no untouched test cohort','Task family is confounded with fixed question order','No authenticated AI-use or screen-target reference','Independent coding, event accuracy and answer-quality scores are unavailable'];for(let i=0;i<4;i++)set(s,'Point '+(i+1),vals[i]);}
  if(n===20){slots(s,layout,n);const steps=[['1. Verify the measurements','Review 117 lexical candidates and sample non-events'],['2. Explain activity in context','Build IA cases from reports, visible conduct and model errors'],['3. Test generalization','Freeze compact models before evaluating new participants']];steps.forEach((a,i)=>{const y=215+i*107;tx(s,'Panel heading',a[0],72,y,440,45,'24pt',C.teal,true);tx(s,'Next action',a[1],560,y,645,83,'23pt');});tx(s,'Closing finding','Extraction works. Reliable actual-use detection remains unestablished',72,553,1136,48,'22pt',C.navy,true);notes(s,n,['The next steps address concrete validity gaps, not just another hyperparameter search. Candidate review estimates precision; non-event sampling is required for missed events. Prospective data should document actual assistance exposure and screen geometry. Pupil response requires a new validated measurement setup.'],['Pilot study report sections8–10']);}
  if(n===18)s.tables.items[0].cells.block({row:0,column:0,rowCount:5,columnCount:2}).assign({margins:{top:2,bottom:2,left:12,right:12}});
  const q=all(s).find(x=>x.name==='Evidence qualification');if(qualifies[n]){if(q)q.text=qualifies[n];else tx(s,'Evidence qualification',qualifies[n],72,610,1136,50,'15.5pt',C.muted);}
 }
 const keep=new Set(ordered.map(s=>s.id));for(const s of old)if(!keep.has(s.id))presentation.delete('sl/'+s.id);
 presentation.slides.reorder(ordered.map(s=>'sl/'+s.id));
 if(presentation.slides.items.length!==20)throw new Error('Slide count violated');
 return {slides:20,backup_slides:0,table_slides:[4,5,11,13,15,16,17,18],chart_slides:[7,9,10,12,14],source_map:map,titles};
}
