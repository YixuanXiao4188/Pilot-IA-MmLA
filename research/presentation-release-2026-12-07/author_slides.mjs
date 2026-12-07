// Editable academic deck. Run appendBatch through Artifact Session with its
// callback-scoped presentation. Source data and captions are versioned JSON.
import fs from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
const here=path.dirname(fileURLToPath(import.meta.url));
const source=JSON.parse(await fs.readFile(path.join(here,'slide-content.json'),'utf8'));
const SKILL=process.env.PILOT_PRESENTATIONS_SKILL||'/Users/yixuanxiao/.codex/plugins/cache/openai-primary-runtime/presentations/26.1205.12249/skills/presentations';
const {defineLayoutSlot,fillLayoutSlot,addSlideNumber}=await import(path.join(SKILL,'container_tools/native_layout_slots.mjs'));
const {makeSpeakerNotesParagraphs,applyPresentationChartFont}=await import(path.join(SKILL,'container_tools/artifact_tool_utils.mjs'));
const C={navy:'#102D3C',teal:'#16788B',orange:'#D56B35',muted:'#526671',gray:'#E5EBED',pale:'#F1F5F6',blue:'#0072B2',ink:'#152E3A'};
const FONT='Arial';
const titles={
2:'How does assistance change answering?',3:'Thinking displays need interactional context',4:'MMLA and AI research frame our approach',5:'Seven participants, twelve interview questions',6:'The corpus contains 84 interview responses',7:'A 20-field core qualifies in 90.2% of windows',8:'We compare two-stage and direct models',9:'The assisted group reported more wording',10:'Following wording appears in unassisted reports',11:'Conditional language and gaze lead the ranking',12:'Ranking depends on scope and sample size',13:'Conditional language varies by question family',14:'Interview gaze pitch differs by 3.61°',15:'P05 strongly influences the gaze-change contrast',16:'Mode recognition misses many reported windows',17:'Three routes reach 5/7 with different outcomes',18:'Sparse inputs improve the observed direct result',19:'Equal accuracy conceals different errors',20:'The reporting procedure shapes the reference',21:'The findings generate several testable hypotheses',22:'Seven people and missing references limit inference',23:'Validate measurements, then test new participants',24:'What this pilot establishes',25:'Eligible populations differ across analyses',26:'All eighteen descriptor rankings, 1 of 2',27:'All eighteen descriptor rankings, 2 of 2',28:'Mode cross-entropy trails simple priors',29:'The model and evaluation unit change the result',30:'Unavailable fields require additional references',31:'Selected research foundations',32:'Questions about the results'};
const subtitles={
2:'Three relationships connect observable behavior, participant reports and assigned condition',
4:'Prior work motivates measurement and task-sensitive explanations',
7:'64 observed behavioral fields, 13 unavailable fields and 2 quality diagnostics',
9:'Group means use time covered by the six protocol reports. Labels may overlap',
10:'P01’s following-wording share exceeds the shares of all three assisted participants',
11:'Selected-response person summaries, three assigned assisted and four unassisted',
12:'Small-sample diagnostics qualify the interpretation of feature relatedness',
14:'A smaller orientation difference also appears during the final reading/paraphrase task',
15:'The final task provides a second context with instructions to stop assistance',
16:'Recall against retrospective reports at prediction thresholds .5 and .3',
17:'Participant-level decisions at the saved .5 condition threshold',
18:'Feature selection stays inside training folds. Source-window scope matters',
20:'High coverage coexists with a ten-second interval cap and delayed report additions',
22:'The outcome is assigned condition. Actual suggestion exposure and uptake remain unverified',
23:'Prioritize source verification and contextual explanation before another model search',
25:'Unknown reports are excluded from supervised mode fitting and metrics',
26:'Separation describes observed ordering. One-field results use participant holdout',
27:'A zero score does not establish that a feature is universally unrelated',
28:'Lower loss is better. Stage 1 uses soft occupancy targets',
29:'Person-descriptor and person-balanced recording models are different learners',
31:'Full citations and source-reading scope appear in the report and speaker notes',
32:'Answers preserve the target, denominator and exploratory scope'};
const qualify={
5:'Target: assigned condition. Actual AI suggestions, reading and uptake were not recorded',
7:'Coverage establishes computability. Independent event and angular-accuracy validation remains unfinished',
8:'The independent sample remains seven people, regardless of the number of windows',
9:'Exploratory. No mode contrast survives six-mode correction. Wording p = .0571, BH q = .3429',
10:'A retrospective mode report does not authenticate external assistance',
11:'A score of 100 means complete observed cross-group rank ordering. It is not predictive accuracy',
12:'No corrected raw-feature effect is established. Low marginal ordering does not prove irrelevance',
13:'Descriptive rates. Question family, item and fixed order remain confounded',
14:'Model-estimated camera-relative angles have no calibrated screen target or established psychological meaning',
15:'P05 stays in the primary analysis. The omission is a descriptive influence check',
16:'Lowering the threshold changes displayed labels, while Stage 2 keeps the same continuous scores',
17:'The reported-mode reference requires retrospective reports. All results use seven people',
18:'Repeated inspection of this cohort makes the comparison exploratory, despite selection inside folds',
19:'A = assisted, U = unassisted. Sources and representations differ. No ensemble was evaluated',
21:'These explanations are generated hypotheses, not confirmed causal or psychological mechanisms',
23:'Pupil response is a future extension requiring validated diameter and recording controls',
26:'No corrected raw-feature effect is established. Source scope: 1,410 selected-response windows',
27:'No corrected raw-feature effect is established. Source scope: 1,410 selected-response windows'};
function text(s,name,t,x,y,w,h,size='20pt',color=C.ink,bold=false){
 const a=s.shapes.add({name,geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{style:'solid',fill:'none',width:0}});
 a.text=String(t);a.text.style={typeface:FONT,fontSize:size,color,bold,insets:0,autoFit:'none',verticalAlignment:'top'};return a;
}
function rect(s,name,x,y,w,h,fill=C.pale){return s.shapes.add({name,geometry:'rect',position:{left:x,top:y,width:w,height:h},fill,line:{style:'solid',fill:'none',width:0}});}
function line(s,name,x,y,w,h=0,color=C.muted,width=1){return s.shapes.add({name,geometry:'line',position:{left:x,top:y,width:w,height:h},line:{style:'solid',fill:color,width}});}
function paragraphList(s,items,x=72,y=205,w=1136,step=90,size='23pt'){
 items.forEach((v,i)=>text(s,`Point ${i+1}`,v,x,y+i*step,w,step-12,size));
}
function callout(s,big,label,x,y,w=330,color=C.teal){text(s,'Callout value',big,x,y,w,74,'40pt',color,true);text(s,'Callout explanation',label,x,y+82,w,100,'20pt',C.ink);}
function table(s,headers,rows,widths=null,opts={}){
 const x=opts.x??72,y=opts.y??205,w=opts.w??1136,h=opts.h??Math.min(400,(rows.length+1)*57),size=opts.size??'18pt';
 const vals=[headers,...rows].map(r=>r.map(v=>v===null?'—':String(v)));
 const t=s.tables.add({rows:vals.length,columns:headers.length,left:x,top:y,width:w,height:h,columnWidths:widths||headers.map(()=>w/headers.length),values:vals});
 t.borders.assign({style:'solid',fill:'#D1DBDF',width:.6});
 t.cells.block({row:0,column:0,rowCount:vals.length,columnCount:headers.length}).assign({textStyle:{typeface:FONT,fontSize:size,color:C.ink},margins:{top:8,bottom:8,left:12,right:12},anchor:'center'});
 const numeric=headers.map((_,j)=>rows.filter(r=>/^[+−\-\d]/.test(String(r[j]))).length>=rows.length/2);
 for(let i=0;i<vals.length;i++){t.rows[i].height=h/vals.length;for(let j=0;j<headers.length;j++){const c=t.getCell(i,j);c.fill=i===0?C.navy:(i%2===0?C.pale:'#FFFFFF');c.text.style={typeface:FONT,fontSize:size,color:i===0?'#FFFFFF':C.ink,bold:i===0,verticalAlignment:'middle',alignment:j>0&&numeric[j]?'right':'left'};}}
 return t;
}
function bars(s,categories,series,{x=72,y=205,w=1136,h=385,percent=false,horizontal=false,max=null,labels=true,min=0}={}){
 const chart=s.charts.add('bar',{position:{left:x,top:y,width:w,height:h},categories,series:series.map((r,i)=>({name:r.name,values:r.values,fill:r.color||(i===0?C.orange:C.blue),valuesFormatCode:percent?'0.0%':'0.00'})),hasLegend:series.length>1,legend:{position:'top',overlay:false,textStyle:{typeface:FONT,fontSize:'16pt',color:C.muted}},barOptions:{direction:horizontal?'bar':'column',grouping:'clustered',gapWidth:horizontal?60:80},xAxis:{textStyle:{typeface:FONT,fontSize:horizontal?'16pt':'17pt',color:C.ink},line:{style:'solid',fill:C.gray,width:1}},yAxis:{min,...(max===null?{}:{max}),numberFormatCode:percent?'0%':'0.0',textStyle:{typeface:FONT,fontSize:'15pt',color:C.muted},majorGridlines:{style:'solid',fill:C.gray,width:1}},dataLabels:{showValue:labels,showSeriesName:false,showCategoryName:false,showPercent:false,showLegendKey:false,showBubbleSize:false,position:'outEnd',numberFormatCode:percent?'0.0%':'0.0',numberFormatSourceLinked:false,textStyle:{typeface:FONT,fontSize:'15pt',color:C.ink}},chartFill:'#FFFFFF',plotAreaFill:'#FFFFFF',chartLine:{style:'solid',fill:'none',width:0}});
 applyPresentationChartFont(chart,{fontFamily:FONT});return chart;
}
function stage(s,label,x,y,w=250,h=70){rect(s,'Process step',x,y,w,h);const a=text(s,'Process label',label,x+12,y+12,w-24,h-24,'20pt',C.ink);a.text.alignment='center';a.text.verticalAlignment='middle';}
function footer(r){
 if(r.number===3)return 'Sources: Heller (2021), Nielsen (2021), pilot study report';
 if(r.number===4)return 'Sources: MMLA, cognitive-offloading and AI studies. Full citations in speaker notes';
 return 'Source: Pilot study report and audited analyses, 7 December 2026';
}
function decorate(s,r,layout){
 const slots=layout.placeholders.getAll();
 fillLayoutSlot(s,slots.find(a=>a.placeholderIndex===0),titles[r.number]||r.title);
 fillLayoutSlot(s,slots.find(a=>a.placeholderIndex===1),subtitles[r.number]||r.subtitle);
 fillLayoutSlot(s,slots.find(a=>a.placeholderIndex===2),footer(r));
 fillLayoutSlot(s,slots.find(a=>a.placeholderIndex===3),r.kind==='backup'?'Backup':r.section);
 if(qualify[r.number])text(s,'Evidence qualification',qualify[r.number],72,610,1135,50,'15.5pt',C.muted);
 const srcs=[...r.citations.map(c=>c.reference),...r.source_locators];
 s.speakerNotes.text=makeSpeakerNotesParagraphs({cues:r.notes,sources:srcs});
}
function body(s,r){
 const d=r.chart_or_table_data,n=r.number;
 switch(n){
 case 2:
  stage(s,'Measured behavior',72,220,315);stage(s,'Reported activity',482,220,315);stage(s,'Assigned condition',892,220,315);
  line(s,'Recognition path',387,255,95);line(s,'Report reference path',797,255,95);
  text(s,'Relationship label','Mode recognition',390,302,210,50,'17pt',C.muted);text(s,'Relationship label','Profile reference',821,302,240,50,'17pt',C.muted);
  text(s,'Direct relationship','Direct models connect measured behavior with assigned condition',72,382,1100,60,'24pt',C.teal,true);
  table(s,['Foundations','Design and pipeline','Findings','Discussion'],[['3–4','5–8','9–20','21–24']],[284,284,284,284],{y:495,h:105,size:'18pt'});break;
 case 3:
  d.columns.forEach((c,i)=>{const x=72+590*i;text(s,'Panel heading',c.heading,x,215,540,45,'25pt',C.navy,true);paragraphList(s,c.items,x,294,530,100,'24pt');});
  text(s,'Interpretation limit','The six modes are retrospective reports from our local codebook',72,520,1120,60,'23pt',C.teal,true);break;
 case 4:
  paragraphList(s,[['MMLA and EZ-MMLA','Synchronize behavioral sources and evaluate measurement validity'],['Cognitive offloading','Study how external resources redistribute answering work'],['AI writing and consulting studies','Examine task demands and how a person incorporates support']].map(x=>x.join('\n')),72,204,1136,126,'23pt');break;
 case 5:
  callout(s,'3 assisted','Cluely free plan\nFresh-session confirmations',72,208,440,C.orange);callout(s,'4 unassisted','External assistance instructed closed\nBoth groups could write notes',660,208,520,C.blue);
  ['Case ×3','Fermi ×3','Logic ×3','Behavioral ×3'].forEach((t,i)=>stage(s,t,72+i*287,460,260,76));
  text(s,'Procedure note','Fixed order across all participants. Replay reports followed answers',72,558,1120,45,'20pt',C.muted);break;
 case 6:
  table(s,['Source role','Movies','Media minutes'],d.rows.map(r=>[r[0].replace('device test source files','Device tests'),r[1],Number(r[2]).toFixed(2)]),[355,130,205],{w:690,h:330});
  callout(s,'1,487','Full five-second\ninterview windows',838,205,360);callout(s,'1,410','Selected-response\nsensitivity windows',838,415,360);break;
 case 7:
  bars(s,d.categories,[{name:'Fields',values:d.values,color:C.teal}],{w:710,h:360,max:79});callout(s,'90.2%','20 fields jointly qualified\n1,272 / 1,410 windows',842,220,360);
  text(s,'Coverage caveat','The original fitted 18-field model has a different joint-coverage scope',72,574,1120,38,'18pt',C.muted);break;
 case 8:
  text(s,'Panel heading','Two-stage route',72,203,1120,40,'24pt',C.navy,true);
  ['Feature windows','Six mode scores','Sequence summaries','Condition call'].forEach((t,i)=>{stage(s,t,72+i*288,266,255,76);if(i<3)line(s,'Process connection',327+i*288,304,33);});
  text(s,'Panel heading','Direct route',72,385,1120,40,'24pt',C.navy,true);
  ['Feature windows','Person summaries','Fold-only selection','Condition call'].forEach((t,i)=>{stage(s,t,72+i*288,447,255,76);if(i<3)line(s,'Process connection',327+i*288,485,33);});
  text(s,'Learner','L2 logistic models. Nested participant cross-fitting protects held-out people',72,557,1120,39,'19pt',C.muted);break;
 case 9:
  {const c=bars(s,['Taking in','Remembering','Working out','Wording','Following','Mixed'],d.series.map(r=>({name:r.name,values:r.values.map(v=>v/100)})),{w:900,h:385,percent:true,max:.45});
   c.series.getItemAt(0).dataLabelOverrides.add(0).showValue=false;c.series.getItemAt(1).dataLabelOverrides.add(0).showValue=false;
   text(s,'Taking-in assisted data label','20.9%',132,347,74,30,'15pt',C.ink,true);text(s,'Taking-in unassisted data label','21.2%',219,320,74,30,'15pt',C.ink,true);line(s,'Taking-in label leader',237,350,0,27,C.blue,.7);}
  text(s,'Effect contrast','+19.91 pp\nwording\n\n−21.31 pp\nworking out',1010,267,210,270,'24pt',C.teal,true);break;
 case 10:
  bars(s,d.people.map(r=>r.alias),[{name:'Following-wording share',values:d.people.map(r=>r.value/100),color:C.teal}],{w:795,h:385,percent:true,max:.6});
  text(s,'Negative case','P01\n54.11%\n\nAssigned\nunassisted',938,262,280,290,'27pt',C.navy,true);break;
 case 11:
  table(s,['Descriptor','Separation','One-field correct'],d.rows.slice(0,5).map(x=>[x.feature,x.score.toFixed(0),`${x.single_feature_correct_people}/7`]),[520,190,250],{w:960,h:350,size:'19pt'});
  text(s,'Ranking note','Both top-ranked fields enter every training-fold top three. Full eighteen-field ranking in backup',72,574,1120,40,'18pt',C.muted);break;
 case 12:
  table(s,d.columns,d.rows,[600,390],{w:990,h:290,size:'20pt'});
  text(s,'Redundancy evidence','Redundancy is selective: only 3 of 153 feature pairs have |Spearman ρ| ≥ .90',72,536,1120,58,'21pt',C.teal,true);
  s.speakerNotes.append('\nRedundancy source: research/feature-relatedness-2026-12-07/redundancy/. Pause count and pause rate have Spearman correlation1.0 across seven person summaries.');break;
 case 13:
  bars(s,d.categories,d.series,{h:382,max:20});text(s,'Unit','Conditional-expression candidates per 1,000 recognized tokens',72,580,1120,35,'18pt',C.muted);break;
 case 14:
  table(s,['Context','A mean','U mean','A − U'],d.rows.map((r,i)=>[i===0?'Interview':i===1?'Final reading/paraphrase':'Interview minus final',...r.slice(1).map(x=>(x>=0?'+':'')+x.toFixed(2)+'°')]),[490,210,210,226],{h:276,size:'22pt'});
  text(s,'Rival explanations','Possible explanations include screen geometry, stable orientation and task-specific consultation',72,535,1120,63,'23pt',C.teal,true);break;
 case 15:
  {const c=bars(s,d.rows.map(r=>r.omitted==='none'?'All seven':'Omit '+r.omitted),[{name:'Group task-change contrast',values:d.rows.map(r=>r.value),color:C.teal}],{h:350,min:-.4,max:3.5});c.series.getItemAt(0).dataLabelOverrides.add(5).showValue=false;}
  text(s,'Influence interpretation','Full group contrast +1.93°. Omitting P05 gives −0.10°',72,574,1120,40,'23pt',C.navy,true);break;
 case 16:
  bars(s,['Taking in','Remembering','Working out','Wording','Following','Mixed'],d.series.map(r=>({name:r.name,values:r.values.map(v=>v/100)})),{h:350,percent:true,max:.45});
  text(s,'Tagging frequency','Any predicted mode: 20.5% of windows at .5, 76.5% at .3',72,568,1120,42,'22pt',C.navy,true);break;
 case 17:
  table(s,d.columns,d.rows.map(r=>r.map((x,i)=>i===4?x.toFixed(3):x)),[430,165,190,170,181],{h:330,size:'20pt'});
  text(s,'Reading the metric','5/7 counts all correct people. Assisted recall is shown separately as 1/3 or 2/3',72,563,1120,43,'20pt',C.muted);break;
 case 18:
  table(s,['Input policy','Full windows','Selected windows'],d.rows,[560,288,288],{h:364,size:'21pt'});break;
 case 19:{
  const t=table(s,d.columns,d.rows,[126,155,285,285,285],{h:383,size:'20pt'});
  for(let i=0;i<d.rows.length;i++)for(let j=2;j<5;j++)if(d.rows[i][j]!==d.rows[i][1]){t.getCell(i+1,j).fill='#FBE6DC';t.getCell(i+1,j).text.color='#9C3D15';t.getCell(i+1,j).text.bold=true;}
  break;}
 case 20:
  table(s,d.columns,d.rows,[620,516],{h:330,size:'22pt'});
  text(s,'Coverage distinction','96.31% union coverage does not establish precise or immediate reporting',72,565,1120,44,'23pt',C.teal,true);break;
 case 21:
  table(s,['Observed evidence','Generated explanation'],d.rows,[520,616],{h:385,size:'20pt'});break;
 case 22:
  paragraphList(s,r.main_evidence.map((v,i)=>i===2?'Screen geometry, independent validation, answer-quality scores and ethics documentation are missing':v),72,207,1125,95,'23pt');break;
 case 23:
  d.steps.forEach((v,i)=>{const y=208+i*94;text(s,'Priority',String(v.priority),74,y,50,54,'28pt',C.teal,true);text(s,'Next study action',v.action,144,y,440,48,'23pt',C.navy,true);text(s,'Evidence needed',v.needed,626,y,570,70,'21pt',C.ink);});break;
 case 24:
  paragraphList(s,['The pipeline computes a substantial qualified feature set','Reported activity, task-specific language and gaze yield distinct exploratory findings','Two-stage and sparse selected-window models reach 5/7 with different errors'],72,213,1120,112,'25pt');
  text(s,'Conclusion boundary','Reliable detection of actual assistance remains unestablished',72,573,1120,52,'24pt',C.teal,true);break;
 case 25:table(s,d.columns,d.rows,[390,320,426],{h:400,size:'18pt'});break;
 case 26:case 27:
  table(s,['#','Descriptor','Score','Correct','Top-3 folds'],d.rows,[75,510,170,170,211],{h:402,size:'17pt'});break;
 case 28:table(s,d.columns,d.rows.map(r=>r.map((x,i)=>i?x.toFixed(3):x)),[380,189,189,189,189],{h:390,size:'19pt'});break;
 case 29:
  table(s,['Model and unit','Accuracy','Balanced acc.','A recall','Brier'],d.rows.map(r=>r.map((x,i)=>x===null?'—':i===2||i===3?Number(x).toFixed(1)+'%':i===4?Number(x).toFixed(3):x)),[455,195,175,145,166],{h:380,size:'17pt'});break;
 case 30:table(s,d.columns,d.rows,[440,696],{h:380,size:'20pt'});break;
 case 31:paragraphList(s,r.main_evidence,72,200,1120,57,'21pt');break;
 case 32:{const t=table(s,d.columns,[
  ['Does 5/7 mean five assisted people?','Five correct calls among seven people. Assisted recall is 1/3 or 2/3, depending on the route.'],
  ['Does score 100 mean perfect prediction?','It means complete observed group ordering. LOPO prediction can still be 4/7 or 5/7.'],
  ['Were unlabeled windows negative labels?','Unknown references are excluded from supervised mode fitting and metrics. Inference can score them.'],
  ['Is the 1/7 direct model reversed?','The coding audit confirms assisted = 1. Flipping probabilities after seeing answers is invalid.'],
  ['Are low-ranked features unrelated?','We have not established absence. Their marginal group ordering is weak in this small sample.'],
  ['Does gaze establish a psychological effect?','Screen geometry, task context and person effects remain unresolved.']
 ],[390,746],{h:390,size:'17pt'});t.cells.block({row:0,column:0,rowCount:7,columnCount:2}).assign({margins:{top:3,bottom:3,left:12,right:12}});break;}
 default:paragraphList(s,r.main_evidence,72,220,1120,95,'24pt');
 }
}
export async function appendBatch({presentation,input}){
 const start=input.start,end=input.end;
 if(presentation.slides.items.length!==start-1)throw new Error(`Expected ${start-1}saved slides before batch, found ${presentation.slides.items.length}`);
 let layout;
 if(input.layoutId)layout=presentation.layouts.getById(input.layoutId);
 else{
  const master=presentation.masters.add('Pilot study body master');
  layout=presentation.layouts.add('Pilot research body');layout.setParentLayoutId(master.id);
  const common={typeface:FONT,color:C.navy,insets:0,autoFit:'none',verticalAlignment:'top'};
  defineLayoutSlot(layout,{name:'Title',type:'title',index:0,position:{left:72,top:54,width:1136,height:58},style:{...common,fontSize:'32pt',bold:true}});
  defineLayoutSlot(layout,{name:'Subtitle',type:'subtitle',index:1,position:{left:72,top:122,width:1136,height:62},style:{...common,fontSize:'20pt',color:C.muted}});
  defineLayoutSlot(layout,{name:'Source',type:'body',index:2,position:{left:72,top:673,width:1050,height:30},style:{...common,fontSize:'10.5pt',color:C.muted}});
  defineLayoutSlot(layout,{name:'Kicker',type:'body',index:3,position:{left:72,top:20,width:1100,height:26},style:{...common,fontSize:'12pt',color:C.muted}});
  addSlideNumber(master,{position:{left:1170,top:673,width:38,height:30},style:{typeface:FONT,fontSize:'10.5pt',color:C.muted,alignment:'right',insets:0}});
 }
 const created=[];
 for(let i=start;i<=end;i++){
  const r=source.slides[i-1];if(!r)throw new Error('Missing slide '+i);
  const title=titles[i]||r.title;if(title.endsWith('.')||(subtitles[i]||r.subtitle).endsWith('.'))throw new Error('Trailing heading period');
  const s=presentation.slides.add({layoutId:layout.id,width:1280,height:720});s.background.fill='#FFFFFF';decorate(s,r,layout);body(s,r);created.push({number:i,id:s.id,title});
 }
 return {layoutId:layout.id,created,total:presentation.slides.items.length};
}

// Local repository export uses the same editable construction as the saved deck.
export function addCover(presentation){
 const s=presentation.slides.add({width:1280,height:720});s.background.fill=C.navy;
 text(s,'Kicker','ACADEMIC PILOT STUDY',68,78,1120,34,'17pt','#A8CDD4');
 text(s,'Title','AI assistance in\nmock interviews',68,171,1120,183,'46pt','#FFFFFF',true);
 text(s,'Subtitle','Observable behavior, reported activity\nand assistance classification',72,389,1110,96,'25pt','#DDE9ED');
 const date=text(s,'Date','7 December 2026',72,600,800,36,'18pt','#DDE9ED');date.text.italic=true;
 s.speakerNotes.text=makeSpeakerNotesParagraphs({cues:source.slides[0].notes,sources:source.slides[0].source_locators});
 return s;
}
