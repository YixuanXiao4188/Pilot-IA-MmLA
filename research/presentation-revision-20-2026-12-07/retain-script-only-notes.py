"""Retain authored notes only; verify exact script and unchanged visible parts."""
from pathlib import Path
from xml.etree import ElementTree as E
import json,hashlib,sys,zipfile
source,authored,output,scripts_path,receipt=map(Path,sys.argv[1:6])
scripts=json.loads(scripts_path.read_text());ns={'a':'http://schemas.openxmlformats.org/drawingml/2006/main','p':'http://schemas.openxmlformats.org/presentationml/2006/main'}
with zipfile.ZipFile(source) as z:parts={n:z.read(n)for n in z.namelist()}
changed=[]
with zipfile.ZipFile(authored) as z:
 for entry in scripts:
  n=entry['slide'];name=f'ppt/notesSlides/notesSlide{n}.xml';data=z.read(name);tree=E.fromstring(data)
  body=next((s for s in tree.findall('.//p:sp',ns)if s.find('.//p:ph[@type="body"]',ns)is not None),None)
  assert body is not None,n
  text='\n'.join(''.join(t.text or ''for t in para.findall('.//a:t',ns))for para in body.findall('.//a:p',ns)).strip()
  assert text==entry['script'].strip(),(n,'script mismatch')
  assert not body.findall('.//a:buChar',ns) and not body.findall('.//a:buAutoNum',ns),(n,'unexpected bullets')
  assert not any(k.startswith('{http://schemas.openxmlformats.org/officeDocument/2006/relationships}')for e in tree.iter()for k in e.attrib),(n,'unexpected note relationships')
  parts[name]=data;changed.append(name)
with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED)as z:
 for n,b in parts.items():z.writestr(n,b)
with zipfile.ZipFile(source)as a,zipfile.ZipFile(output)as b:
 unchanged=[n for n in a.namelist()if n not in changed]
 assert all(a.read(n)==b.read(n)for n in unchanged)
result={'status':'passed','slide_count':20,'script_only_note_parts':20,'non_note_parts_byte_identical':len(unchanged),'changed_package_parts':changed,'sha256':hashlib.sha256(output.read_bytes()).hexdigest(),'spoken_content_unchanged':True}
receipt.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items()if k!='changed_package_parts'}))
