"""Restore unchanged native chart packages from the pre-revision 20-slide input.

Artifact Tool imports preserve caches but can drop Edit Data workbooks. Retain
the existing formulas, cached values, data-label formatting and workbook bytes.
"""
import json,sys,zipfile
from pathlib import Path
from xml.etree import ElementTree as E
raw,out,source=map(Path,sys.argv[1:4])
with zipfile.ZipFile(raw) as z: parts={n:z.read(n) for n in z.namelist()}
with zipfile.ZipFile(source) as z:
    retained={n:z.read(n) for n in z.namelist() if n.startswith('ppt/slides/charts/')}
assert sum(n.endswith('.xlsx') for n in retained)==5
assert sum('/_rels/' not in n and n.endswith('.xml') for n in retained)==5
parts.update(retained)
ctns='http://schemas.openxmlformats.org/package/2006/content-types'
ct=E.fromstring(parts['[Content_Types].xml']);E.register_namespace('',ctns)
if not any(c.get('Extension')=='xlsx' for c in ct):
    E.SubElement(ct,'{'+ctns+'}Default',{'Extension':'xlsx','ContentType':'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'})
parts['[Content_Types].xml']=E.tostring(ct,encoding='utf-8',xml_declaration=True)
with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
    for n,b in parts.items():z.writestr(n,b)
print(json.dumps({'retained_native_charts':5,'retained_workbooks':5,'chart_workbook_bytes_unchanged':True}))
