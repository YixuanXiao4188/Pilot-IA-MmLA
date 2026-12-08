// Author notes with Artifact Tool, then retain only those note parts in the
// existing package so every visible slide, chart and workbook stays unchanged.
import fs from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath,pathToFileURL} from 'node:url';
import {execFileSync} from 'node:child_process';
const root=path.resolve(path.dirname(fileURLToPath(import.meta.url)),'../..');
const runtime=process.env.PILOT_RUNTIME_DEPENDENCIES||'/Users/yixuanxiao/.cache/codex-runtimes/codex-primary-runtime/dependencies';
const {PresentationFile,FileBlob}=await import(pathToFileURL(path.join(runtime,'node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs')).href);
const work=path.join(root,'.local-data/script-only-notes');await fs.mkdir(work,{recursive:true});
const source=process.argv[2]||path.join(work,'source.pptx');
const output=process.argv[3]||path.join(work,'script-only.pptx');
const md=await fs.readFile(path.join(root,'deliverables/pilot-presentation-2026-12-07/SPEAKING-SCRIPT.md'),'utf8');
const scripts=[...md.matchAll(/^## Slide (\d+)\. (.+)\n([\s\S]*?)(?=^## |$(?![\s\S]))/gm)].map(m=>({slide:Number(m[1]),script:m[3].trim()}));
if(scripts.length!==20)throw new Error('Expected twenty scripts');
const p=await PresentationFile.importPptx(await FileBlob.load(source));
if(p.slides.items.length!==20)throw new Error('Expected twenty slides');
for(let i=0;i<20;i++)p.slides.items[i].speakerNotes.text=scripts[i].script.split(/\n\s*\n/).flatMap((text,n)=>[...(n?[{runs:[]}]:[]),{runs:[{run:text,style:{typeface:'Arial',fontSize:'12pt',bold:false,italic:false,color:'#000000'}}],marginLeft:0,indent:0}]);
const raw=path.join(work,'authored-notes.pptx');await(await PresentationFile.exportPptx(p)).save(raw);
await fs.writeFile(path.join(work,'scripts.json'),JSON.stringify(scripts,null,2));
execFileSync(path.join(runtime,'python/bin/python3'),[path.join(root,'research/presentation-revision-20-2026-12-07/retain-script-only-notes.py'),source,raw,output,path.join(work,'scripts.json'),path.join(work,'package-check.json')],{stdio:'inherit'});
