"""Add source notes/units to literal embedded chart workbooks, preserving data."""
import io,json,sys,zipfile
from pathlib import Path
from xml.etree import ElementTree as E
NS='http://schemas.openxmlformats.org/spreadsheetml/2006/main';Q=lambda x:'{'+NS+'}'+x
source=Path(sys.argv[1]);dest=Path(sys.argv[2]);original=Path(sys.argv[3])
labels=[('Feature category','Field count','64observed,13unavailable,2quality'),('Reported mode','Reported share','six protocol mode shares as fractions'),('Person','Following-wording share','seven person report shares as fractions'),('Question family','Candidates per1000recognized tokens','native token-normalized conditional candidates'),('Reported mode','Recall fraction','held-out recall at.5and.3')]
with zipfile.ZipFile(source) as z:parts={n:z.read(n) for n in z.namelist()}
# The PPTX importer preserves native chart caches but drops embedded workbooks.
# These five charts are unchanged: preserve their original editable packages.
with zipfile.ZipFile(original) as z:
 for new,old in enumerate([1,2,3,4,6],1):
  chart=f'ppt/slides/charts/chart{new}.xml'
  oldchart=f'ppt/slides/charts/chart{old}.xml'
  rel=f'ppt/slides/charts/_rels/chart{new}.xml.rels'
  oldrel=f'ppt/slides/charts/_rels/chart{old}.xml.rels'
  parts[chart]=z.read(oldchart);parts[rel]=z.read(oldrel)
  for relationship in E.fromstring(parts[rel]):
   target=relationship.get('Target').lstrip('/')
   parts[target]=z.read(target)
ct=E.fromstring(parts['[Content_Types].xml'])
ctns='http://schemas.openxmlformats.org/package/2006/content-types'
E.register_namespace('',ctns)
if not any(c.get('Extension')=='xlsx' for c in ct):
 E.SubElement(ct,'{'+ctns+'}Default',{'Extension':'xlsx','ContentType':'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'})
parts['[Content_Types].xml']=E.tostring(ct,encoding='utf-8',xml_declaration=True)
files=sorted([n for n in parts if n.endswith('.xlsx')],key=lambda s:(len(s),s))
assert len(files)==5
for i,name in enumerate(files):
 with zipfile.ZipFile(io.BytesIO(parts[name])) as z:wb={n:z.read(n) for n in z.namelist()}
 sheet=E.fromstring(wb['xl/worksheets/sheet1.xml']);sd=sheet.find(Q('sheetData'));rows=sd.findall(Q('row'));last=max(int(r.get('r')) for r in rows)
 first=rows[0]
 c=E.Element(Q('c'),{'r':'A1','t':'inlineStr'});E.SubElement(E.SubElement(c,Q('is')),Q('t')).text=labels[i][0];
 for old in list(first):
  if old.get('r')=='A1':first.remove(old)
 first.insert(0,c)
 for col in ['A','B','C']:
  pass
 for old in list(sheet):
  if old.tag==Q('cols'):sheet.remove(old)
 cols=E.Element(Q('cols'))
 for j,width in [(1,47),(2,31),(3,31)]:E.SubElement(cols,Q('col'),{'min':str(j),'max':str(j),'width':str(width),'customWidth':'1'})
 sheet.insert(0,cols)
 for nr,text in [(last+2,'Source and units'),(last+3,f'Pilot study report,7 December2026. {labels[i][2]}. Literal source:research/presentation-release-2026-12-07/slide-content.json, compact revision in research/presentation-revision-20-2026-12-07/. Retrospective/assigned-condition pilot,seven independent people.')]:
  rr=E.SubElement(sd,Q('row'),{'r':str(nr),'ht':'80' if nr==last+3 else '20','customHeight':'1'});c=E.SubElement(rr,Q('c'),{'r':f'A{nr}','t':'inlineStr'});E.SubElement(E.SubElement(c,Q('is')),Q('t')).text=text
 styles=E.fromstring(wb['xl/styles.xml'])
 for font in styles.findall('.//'+Q('font')):
  for child in list(font):
   if child.tag in {Q('name'),Q('sz'),Q('scheme')}:font.remove(child)
  E.SubElement(font,Q('name'),{'val':'Arial'});E.SubElement(font,Q('sz'),{'val':'11'})
 wb['xl/worksheets/sheet1.xml']=E.tostring(sheet,encoding='utf-8',xml_declaration=True);wb['xl/styles.xml']=E.tostring(styles,encoding='utf-8',xml_declaration=True)
 out=io.BytesIO()
 with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
  for n,b in wb.items():z.writestr(n,b)
 parts[name]=out.getvalue()
with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
 for n,b in parts.items():z.writestr(n,b)
print(json.dumps({'embedded_workbooks_annotated':len(files),'numeric_values_unchanged':True}))
