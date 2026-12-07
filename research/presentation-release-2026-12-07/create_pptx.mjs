// Repository copy: complete literal source values and editable shapes/charts.
import fs from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath,pathToFileURL} from 'node:url';
import {execFileSync} from 'node:child_process';
const root=path.resolve(path.dirname(fileURLToPath(import.meta.url)),'../..');
const runtime=process.env.PILOT_RUNTIME_DEPENDENCIES||'/Users/yixuanxiao/.cache/codex-runtimes/codex-primary-runtime/dependencies';
process.env.RUNTIME_NODE_MODULES=path.join(runtime,'node/node_modules');
const skill=process.env.PILOT_PRESENTATIONS_SKILL||'/Users/yixuanxiao/.codex/plugins/cache/openai-primary-runtime/presentations/26.1205.12249/skills/presentations';
const {Presentation,PresentationFile}=await import(pathToFileURL(path.join(runtime,'node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs')).href);
const {appendBatch,addCover}=await import('./author_slides.mjs');
const {finalizePresentation}=await import(pathToFileURL(path.join(skill,'container_tools/artifact_tool_utils.mjs')).href);
const build=path.join(root,'.local-data/presentation-build');await fs.mkdir(build,{recursive:true});
const out=path.join(root,'deliverables/pilot-presentation-2026-12-07');await fs.mkdir(out,{recursive:true});
const p=Presentation.create({slideSize:{width:1280,height:720}});addCover(p);
let r=await appendBatch({presentation:p,input:{start:2,end:32}});
const candidate=path.join(build,'candidate.pptx');const raw=path.join(build,'raw-export.pptx');await(await PresentationFile.exportPptx(p)).save(raw);
execFileSync(path.join(runtime,'python/bin/python3'),[path.join(root,'research/presentation-release-2026-12-07/annotate_chart_workbooks.py'),raw,candidate],{stdio:'inherit'});
const final=path.join(out,process.env.PILOT_PPTX_NAME||'Pilot-Study-Presentation.pptx');
const sources={};for(const[i,label]of['Feature inventory:64observed,13unavailable,2quality','Six reported-mode group profiles','Following-wording individual profiles','Conditional candidates per1000ASRtokens by task','Gaze-change group contrast, leave-one-person diagnostics','Mode recall at.5and.3'].entries())sources[`ppt/charts/chart${i+1}.xml`]=`Pilot study report, 7 December2026. ${label}. Source data:research/presentation-release-2026-12-07/slide-content.json. Literal snapshot, no upstream workbook formulas.`;
await finalizePresentation({workspaceDir:root,candidatePath:candidate,finalPath:final,pythonExecutable:path.join(runtime,'python/bin/python3'),integrityValidatorPath:path.join(skill,'container_tools/inspect_presentation_package_integrity.py'),layoutValidatorPath:path.join(skill,'container_tools/inspect_presentation_layout_geometry.py'),layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-bullet-geometry',...[2,6,11,12,14,17,18,19,20,21,25,26,27,28,29,30,32].flatMap(n=>['--require-native-table-slide',String(n)])],requiredNativeTableOwnerSlides:[2,6,11,12,14,17,18,19,20,21,25,26,27,28,29,30,32],requiredNativeChartOwnerSlides:[7,9,10,13,15,16],fontPolicy:{basis:'design',families:['Arial']},verifyArtifactToolImport:true,receiptPath:path.join(build,'presentation-validation.json')});
for(let i=0;i<32;i++){const b=await p.export({format:'png',slide:p.slides.getItem(i),scale:1});await fs.writeFile(path.join(build,`local-slide-${i+1}.png`),new Uint8Array(await b.arrayBuffer()));}
console.log(JSON.stringify({final,slides:r.total}));
