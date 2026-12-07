import fs from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath,pathToFileURL} from 'node:url';
import {execFileSync} from 'node:child_process';
const root=path.resolve(path.dirname(fileURLToPath(import.meta.url)),'../..');
const runtime=process.env.PILOT_RUNTIME_DEPENDENCIES||'/Users/yixuanxiao/.cache/codex-runtimes/codex-primary-runtime/dependencies';
const skill=process.env.PILOT_PRESENTATIONS_SKILL||'/Users/yixuanxiao/.codex/plugins/cache/openai-primary-runtime/presentations/26.1205.12249/skills/presentations';
process.env.RUNTIME_NODE_MODULES=path.join(runtime,'node/node_modules');
const {PresentationFile,FileBlob}=await import(pathToFileURL(path.join(runtime,'node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs')).href);
const {finalizePresentation}=await import(pathToFileURL(path.join(skill,'container_tools/artifact_tool_utils.mjs')).href);
const {revise20}=await import('./revise20.mjs');
const build=path.join(root,'.local-data/presentation-20-build');await fs.mkdir(build,{recursive:true});
const source=path.join(root,'deliverables/pilot-presentation-2026-12-07/Pilot-Study-Presentation.pptx');
const original=path.join(build,'original-32.pptx');try{await fs.access(original);}catch{await fs.copyFile(source,original);}
const p=await PresentationFile.importPptx(await FileBlob.load(original));
const result=await revise20({presentation:p});
const raw=path.join(build,'raw20.pptx'),candidate=path.join(build,'candidate20.pptx');
await(await PresentationFile.exportPptx(p)).save(raw);
execFileSync(path.join(runtime,'python/bin/python3'),[path.join(root,'research/presentation-revision-20-2026-12-07/chart_sources20.py'),raw,candidate,original],{stdio:'inherit'});
const out=path.join(root,'deliverables/pilot-presentation-2026-12-07');
const final=path.join(out,process.env.PILOT_PPTX_NAME||'Pilot-Study-Presentation-20-Slides.pptx');
const receipt=path.join(build,path.basename(final,'.pptx')+'-validation.json');
await finalizePresentation({workspaceDir:root,candidatePath:candidate,finalPath:final,pythonExecutable:path.join(runtime,'python/bin/python3'),integrityValidatorPath:path.join(skill,'container_tools/inspect_presentation_package_integrity.py'),layoutValidatorPath:path.join(skill,'container_tools/inspect_presentation_layout_geometry.py'),explicitTotalSlideCount:20,maxTotalSlideCount:20,requiredNativeTableOwnerSlides:result.table_slides,requiredNativeChartOwnerSlides:result.chart_slides,fontPolicy:{basis:'design',families:['Arial']},layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-bullet-geometry',...result.table_slides.flatMap(n=>['--require-native-table-slide',String(n)])],verifyArtifactToolImport:true,receiptPath:receipt});
for(let i=0;i<20;i++){const b=await p.export({format:'png',slide:p.slides.getItem(i),scale:1});await fs.writeFile(path.join(build,`slide-${i+1}.png`),new Uint8Array(await b.arrayBuffer()));}
await fs.writeFile(path.join(build,'outline20.json'),JSON.stringify(result,null,2));
console.log(JSON.stringify({final,slides:result.slides}));
