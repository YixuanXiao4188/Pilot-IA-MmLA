from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import subprocess,json,hashlib
ROOT=Path(__file__).resolve().parent.parent
items={
'F01_Heller.pdf':'https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2021.636671/pdf',
'F02_Nielsen.pdf':'https://reference-global.com/download/article/10.2478/plc-2021-0007.pdf',
'R16_Meziere.html':'https://pmc.ncbi.nlm.nih.gov/articles/PMC13132886/',
'R18_Mathot.html':'https://journalofcognition.org/articles/10.5334/joc.18',
'R06.pdf':'https://www-psych.stanford.edu/~herb/2000s/Clark.FoxTree.02.pdf',
'R10.html':'https://pmc.ncbi.nlm.nih.gov/articles/PMC3499954/',
'R01.pdf':'https://link.springer.com/content/pdf/10.3758/BF03211385.pdf',
'R02.pdf':'https://link.springer.com/content/pdf/10.3758/BF03195338.pdf',
'R03.pdf':'https://storre.stir.ac.uk/bitstream/1893/361/1/gazeaversionpaper9.pdf',
'R05.pdf':'https://watarts.uwaterloo.ca/~oops/publish/psys368063.pdf'}
def one(item):
 name,url=item;p=ROOT/'sources'/name
 r=subprocess.run(['/usr/bin/curl','--fail','--location','--max-time','45','--retry','1','--silent','--show-error','--user-agent','Mozilla/5.0',url,'-o',str(p)],capture_output=True,text=True)
 status='fetched' if r.returncode==0 and p.exists() else 'failed'
 if status=='fetched' and name.endswith('.pdf') and p.read_bytes()[:4]!=b'%PDF':status='not_pdf'
 return {'id':name.split('.')[0],'file':str(p),'url':url,'status':status,'bytes':p.stat().st_size if p.exists() else 0,'sha256':hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None,'error':r.stderr[:500]}
with ThreadPoolExecutor(max_workers=5) as pool:records=list(pool.map(one,items.items()))
(ROOT/'protocol/root-retrieval-log.json').write_text(json.dumps({'search_date':'2026-12-06','records':records},indent=2)+'\n')
for r in records:print(json.dumps({k:r[k] for k in ['id','status','bytes','error']}),flush=True)
