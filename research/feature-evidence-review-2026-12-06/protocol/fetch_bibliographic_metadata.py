from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote
import subprocess,json
ROOT=Path(__file__).resolve().parent.parent
out=ROOT/'sources/metadata';out.mkdir(exist_ok=True)
items=json.loads((ROOT/'protocol/doi-list.json').read_text())
def one(x):
 id,doi=x
 if not doi:return {'id':id,'doi':None,'status':'NoDOIestablished;useoriginalpermalink'}
 p=out/(id+'.json');url='https://api.crossref.org/works/'+quote(doi,safe='/')
 r=subprocess.run(['/usr/bin/curl','-fL','--silent','--show-error','--max-time','30',url,'-o',str(p)],capture_output=True,text=True)
 try:m=json.loads(p.read_text())['message'];status='retrieved' if m.get('DOI','').lower()==doi.lower() else 'mismatch'
 except Exception:status='failed'
 return {'id':id,'doi':doi,'url':url,'status':status,'file':str(p),'error':r.stderr[:120]}
records=list(ThreadPoolExecutor(max_workers=5).map(one,items));(ROOT/'protocol/bibliographic-retrieval.json').write_text(json.dumps(records,indent=2)+'\n')
for r in records:print(r['id'],r['status'])
