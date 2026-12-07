// Targeted revision of the existing 20-slide deck. Numeric exhibits are unchanged.
import fs from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
const dir=path.dirname(fileURLToPath(import.meta.url));
const root=path.resolve(dir,'../..');
const skill=(typeof process==='undefined'?null:process.env.PILOT_PRESENTATIONS_SKILL)||'/Users/yixuanxiao/.codex/plugins/cache/openai-primary-runtime/presentations/26.1205.12249/skills/presentations';
const {makeSpeakerNotesParagraphs}=await import(path.join(skill,'container_tools/artifact_tool_utils.mjs'));
const argument=JSON.parse(await fs.readFile(path.join(dir,'argument-map.json'),'utf8'));
const script=await fs.readFile(path.join(root,'deliverables/pilot-presentation-2026-12-07/SPEAKING-SCRIPT.md'),'utf8');
const blocks=[...script.matchAll(/^## Slide (\d+)\. (.+)\n([\s\S]*?)(?=^## |$(?![\s\S]))/gm)].map(m=>({slide:Number(m[1]),title:m[2],paragraphs:m[3].trim().split(/\n\s*\n/).filter(Boolean)}));
if(blocks.length!==20||blocks.some((b,i)=>b.slide!==i+1))throw new Error('Expected 20 consecutive spoken script blocks');
const C={ink:'#152E3A',navy:'#102D3C',teal:'#16788B',muted:'#526671'};
const SPEAKERS=[{person:1,start:1,end:6,role:'Motivation and study design',minutes:'4–4.5'},{person:2,start:7,end:10,role:'Measurement and activity reports',minutes:'3–3.5'},{person:3,start:11,end:14,role:'Behavioral context and mode recognition',minutes:'4–4.5'},{person:4,start:15,end:20,role:'Condition prediction and conclusions',minutes:'4–5'}];
const titles={3:'IA informs how we interpret observable conduct',5:'Three questions connect motivation to evidence',13:'The 3.61° gaze gap needs contextual checks',18:'What the pilot answers',19:'What must change before actual-use detection',20:'Validate the links before testing new participants'};
const subtitles={
 2:'Interpreting interview performance motivates three pilot questions',
 3:'Heller (2021) and Nielsen (2021) motivate context and sequence',
 5:'F: feasibility. B: behavioral associations. M: recognition and prediction',
 7:'F: Joint availability establishes extraction feasibility, with accuracy still to validate',
 8:'M: Five-second features, regularized logistic models and participant holdout',
 10:'B: Following existing wording does not uniquely identify assistance',
 11:'B/M: Ranking prioritizes candidate cues for validation and compact models',
 12:'B: Language cues depend on task. Rates per 1,000 recognized tokens',
 13:'B: Test whether the group contrast is specific to assisted answering',
 14:'M: Mode recognition remains a bottleneck for the intermediate route',
 15:'M: Equal 5/7 accuracy hides different errors. Actual use remains unverified',
 16:'M: Compact inputs and response-window selection matter together',
 17:'F/M: 96.31% coverage leaves reference timing and label validity unresolved',
 18:'Feasible measurements, contextual associations and exploratory prediction',
 19:'Event accuracy, contextual cases and authenticated AI use need stronger references',
 20:'Each next step addresses a specific finding and the longer-term detection goal'
};
const qualifications={
 2:'Current target: assigned condition. Actual suggestion exposure and uptake were not captured',
 3:'Neither study validates our six report categories or a direct measure of private thought',
 4:'F/B: Prior work motivates inputs and hypotheses. It does not validate interview-assistance signatures',
 5:'Reported profiles are an initial step toward coordination analysis. The current target is assigned condition',
 9:'B: A formulation-shift hypothesis. Reported-time shares only. No corrected mode effect (wording BH q = .3429)',
 10:'B: Specificity matters for detection. This report alone does not identify the followed source',
 11:'Separation orders seven observed people. Score 100 is not 100% accuracy. No corrected raw-feature effect',
 12:'B: Assisted rates reverse by task. Candidate accuracy, item effects and fixed order still require checks',
 13:'Camera-relative estimates. Screen targets, personal viewing habits and psychological mechanisms remain unresolved',
 14:'All six modes have worse cross-entropy than training-frequency baselines. Stage 2 uses continuous scores',
 15:'Seven assigned-condition decisions. Mode-score meaning, model superiority and actual-use detection remain unvalidated',
 16:'Selection stays inside training folds. Repeated cohort inspection keeps the 1/7 to 5/7 comparison exploratory',
 17:'678/827 intervals last at least 9.9 seconds. Delay means elapsed time to first additions, not active review',
 18:'Group patterns remain descriptive. Temporal coordination, causal change and actual-use detection remain unvalidated'
};
function all(s){return [...new Map([...s.shapes.items,...s.placeholders.items].map(x=>[x.id,x])).values()];}
function named(s,name){const a=all(s).find(x=>x.name===name);if(!a)throw new Error('Missing element '+name);return a;}
function set(s,name,value){named(s,name).text=value;}
function tx(s,name,text,x,y,w,h,size='22pt',color=C.ink,bold=false){const a=s.shapes.add({name,geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{style:'solid',fill:'none',width:0}});a.text=text;a.text.style={typeface:'Arial',fontSize:size,color,bold,insets:0,autoFit:'none',verticalAlignment:'top'};return a;}
function table(s,values,left,top,width,height,widths,rowHeights){const t=s.tables.add({rows:values.length,columns:values[0].length,left,top,width,height,columnWidths:widths,values});t.borders.assign({style:'solid',fill:'#D1DBDF',width:.6});t.cells.block({row:0,column:0,rowCount:values.length,columnCount:values[0].length}).assign({margins:{top:2,bottom:2,left:12,right:12}});for(let i=0;i<values.length;i++){t.rows[i].height=rowHeights[i];for(let j=0;j<values[0].length;j++){const c=t.getCell(i,j);c.fill=i===0?C.navy:(i%2===0?'#F1F5F6':'#FFFFFF');c.text.style={typeface:'Arial',fontSize:'20pt',color:i===0?'#FFFFFF':C.ink,bold:i===0,alignment:'left',verticalAlignment:'middle'};}}return t;}
function sourceNotes(s){const text=String(s.speakerNotes.text);const pos=text.indexOf('\nSources\n');return pos<0?[]:[...new Set(text.slice(pos+9).split('\n').map(x=>x.trim()).filter(Boolean))];}
export async function reviseFourSpeakers({presentation}){
 if(presentation.slides.items.length!==20)throw new Error('The source must have exactly 20 slides');
 const previousSources=presentation.slides.items.map(sourceNotes);
 const evidence=await presentation.inspect({select:'$.slides[4].elements[*]',include:['id','name','kind','position']});
 const agendaRecord=evidence.records.find(e=>e.kind==='table'&&e.position?.top>=490);
 if(!agendaRecord)throw new Error('Missing speaker agenda table');
 const agenda=presentation.resolve(agendaRecord.id);
 for(const e of evidence.records)if(e.position?.top>=190&&e.position.top<490)presentation.delete(e.id);
 for(let n=1;n<=20;n++){
  const s=presentation.slides.items[n-1],speaker=SPEAKERS.find(p=>n>=p.start&&n<=p.end);
  if(n===1){set(s,'Kicker','IA-INFORMED MMLA PILOT');set(s,'Subtitle','Measurement feasibility, behavioral patterns\nand assigned-condition prediction');const assignment=all(s).find(x=>x.name==='Speaker assignment');if(assignment)assignment.text='Person 1 opens. Four speakers, 15–18 minutes';else tx(s,'Speaker assignment','Person 1 opens. Four speakers, 15–18 minutes',72,548,1110,32,'16pt','#C0D1D8');}
  else {set(s,'Kicker',`Person ${speaker.person}: ${speaker.role}`);if(titles[n])set(s,'Title',titles[n]);if(subtitles[n])set(s,'Subtitle',subtitles[n]);}
  if(qualifications[n]){const q=all(s).find(x=>x.name==='Evidence qualification');if(q)q.text=qualifications[n];else tx(s,'Evidence qualification',qualifications[n],72,610,1136,50,'15.5pt',C.muted);}
  if(n===2){const labels=all(s).filter(x=>x.name==='Panel heading'),body=all(s).filter(x=>x.name==='Motivation statement');const vals=argument.recommended_copy['2'].blocks;for(let i=0;i<3;i++){labels[i].text=vals[i].label;body[i].text=vals[i].text;}}
  if(n===3){set(s,'Interpretation limit','IA-informed measurements. Sequence analysis remains future work');named(s,'Interpretation limit').text.style={typeface:'Arial',fontSize:'22pt',color:C.teal,bold:true};}
  if(n===5){table(s,[['Question','What this pilot tests','Evidence'],['F  Feasibility','Which measurements are available under quality rules?','7, 17'],['B  Behavior','Which reports and behaviors differ across assigned groups?','9–13'],['M  Modeling','Can we recognize reported modes and predict held-out participants’ condition?','14–16']],72,195,1136,290,[215,761,160],[44,82,82,82]);const headers=['Person 1','Person 2','Person 3','Person 4'],ranges=['1–6','7–10','11–14','15–20'];for(let j=0;j<4;j++){agenda.getCell(0,j).value=headers[j];agenda.getCell(1,j).value=ranges[j];for(let i=0;i<2;i++)agenda.getCell(i,j).text.style={typeface:'Arial',fontSize:'18pt',alignment:'center',verticalAlignment:'middle',color:i===0?'#FFFFFF':C.ink,bold:i===0};}}
  if(n===10){set(s,'Subtitle','B: Following existing wording does not uniquely identify assistance');}
  if(n===12)set(s,'Unit','Contribution: task context changes the direction of the observed association');
  if(n===15)set(s,'Reading the metric','5/7 = total correct people. Always predicting unassisted gives 4/7');
  if(n===17)set(s,'Coverage distinction','Reference quality limits what mode recognition can establish');
  if(n===18){const t=s.tables.items[0];const rows=[['Question and evidence','Contribution to the motivation'],['F: 20 fields qualify in 90.2% of windows','Feasible inputs for a follow-up study'],['B: Wording +19.91 pp\nWorking-out −21.31 pp','Hypothesis: answering activity is redistributed'],['B: Language and gaze vary by context','Check task, person and setup explanations'],['M: Weak mode recall, condition calls 5/7','Validate reports and test compact models']];for(let i=0;i<5;i++)for(let j=0;j<2;j++)t.getCell(i,j).value=rows[i][j];}
  if(n===19){const p=['7 people, one condition each, no untouched test cohort','Task family and fixed question order remain confounded','Actual suggestion exposure and screen targets are unverified','Event accuracy, independent coding and answer quality need validation'];for(let i=0;i<4;i++)set(s,'Point '+(i+1),p[i]);}
  if(n===20){const heads=all(s).filter(x=>x.name==='Panel heading'),texts=all(s).filter(x=>x.name==='Next action');const steps=[['F. Verify measurements','Review 117 lexical candidates and sample non-events'],['B. Explain activity in context','Build sequence-level IA cases and record actual assistance exposure'],['M. Test generalization','Freeze compact models before testing new participants']];for(let i=0;i<3;i++){heads[i].text=steps[i][0];texts[i].text=steps[i][1];}set(s,'Closing finding','Feasible measurements and candidate patterns guide a stronger test');}
  const a=argument.slides[n-1];
  s.speakerNotes.text=makeSpeakerNotesParagraphs({cues:[`Presenter guidance, not spoken: Person ${speaker.person}, slides ${speaker.start}–${speaker.end}, approximately ${speaker.minutes} minutes for the section.`,...blocks[n-1].paragraphs,`Research link, not spoken: ${a.question}. ${a.contribution}`,`Claim boundary, not spoken: ${a.claim_boundary}`],sources:[...previousSources[n-1],'deliverables/pilot-presentation-2026-12-07/SPEAKING-SCRIPT.md','research/presentation-revision-20-2026-12-07/argument-map.json']});
 }
 return {slides:20,backup_slides:0,speakers:SPEAKERS,questions:argument.question_definitions,table_slides:[4,5,11,13,15,16,17,18],chart_slides:[7,9,10,12,14],titles:presentation.slides.items.map((s,i)=>({slide:i+1,title:String(named(s,'Title').text),speaker:SPEAKERS.find(p=>i+1>=p.start&&i+1<=p.end).person,question:argument.slides[i].question})),script_blocks:blocks};
}
