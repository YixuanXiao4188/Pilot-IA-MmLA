from pathlib import Path
import json,re,subprocess,shutil
from docx import Document
from docx.shared import Inches,Pt,RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.style import WD_STYLE_TYPE
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT=Path(__file__).resolve().parent.parent
OUT=ROOT/'outputs';OUT.mkdir(exist_ok=True)
PYTHON='/Users/yixuanxiao/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3'
SKILL=Path('/Users/yixuanxiao/.codex/plugins/cache/openai-primary-runtime/documents/26.1205.12249/skills/documents')
PAPERS={}
for id in ['H01','N01']+[f'R{i:02}' for i in range(1,19)]:
 path=ROOT/('records' if id in {f'R{i:02}' for i in range(6,11)} else 'appraisals')/(id+'.json')
 PAPERS[id]=json.loads(path.read_text())
LOC={
'H01':'pp.4–5,13,18–19','N01':'pp.148–150,154–160','R01':'pp.652–657; Note2p.658','R02':'Methods/Results, phase comparisons','R03':'Methods/Results and developmental comparison','R04':'author postprint physicalPDFpp.6–12,18–23','R05':'Methods/Results, pp.786–789','R06':'pp.82,94,97–98','R07':'pp.135–138','R08':'pp.751–755','R09':'author manuscript pp.10–13; figures unavailable','R10':'SectionsII,V and Discussion','R11':'pp.3–7','R12':'pp.334–350','R13':'pp.1563–1566','R14':'pp.6–18, Tables1–6','R15':'author preprint pp.8–22, Tables5–6','R16':'Table3, Methods, Limitations and Study2','R17':'authorPDFpp.7–10,15–17,27–28','R18':'psychosensory response and Summary'}
def clean(s):
 replacements={'appraises20':'appraises 20','plus18':'plus 18','proposes18':'proposes 18','not18':'not 18','Heller’s57':'Heller’s 57','in32':'in 32','all27':'all 27','selected186':'selected 186','versus2.38':'versus 2.38','per100':'per 100','not77':'not 77','machineAUC':'machine AUC','nine-observerAUC':'nine-observer AUC','fusionAUC':'fusion AUC','at least1second':'at least 1 second','within10seconds':'within 10 seconds','fixed12+2':'fixed 12+2','Communication25':'Communication 25','Interaction29':'Interaction 29','Cognition54':'Cognition 54','Cognition1':'Cognition 1','1–33.':'1–33.','one-second':'one-second'}
 for a,b in replacements.items():s=s.replace(a,b)
 s=s.replace('online17October2025','online 17 October 2025')
 s=re.sub(r',(?=\S)',', ',s)
 s=re.sub(r'(pp\.|p\.|Tables?|Figures?|Sections?|Article)(?=\d)',r'\1 ',s)
 s=re.sub(r'\b([A-Z])\.(?=[A-Z])',r'\1. ',s)
 return s

def setup(title,subtitle,chinese=False):
 d=Document();sec=d.sections[0];sec.page_width=Inches(8.5);sec.page_height=Inches(11)
 sec.top_margin=sec.bottom_margin=Inches(1);sec.left_margin=sec.right_margin=Inches(1)
 for name in ['Normal','Title','Subtitle','Heading 1','Heading 2','Caption']:
  st=d.styles[name];st.font.name='Times New Roman';st.font.color.rgb=RGBColor(0,0,0)
  rpr=st.element.get_or_add_rPr();fonts=rpr.find(qn('w:rFonts'))
  if fonts is None:fonts=OxmlElement('w:rFonts');rpr.insert(0,fonts)
  
  for attr in ['asciiTheme','hAnsiTheme','eastAsiaTheme','cstheme','csTheme']:
   fonts.attrib.pop(qn('w:'+attr),None)
  fonts.set(qn('w:eastAsia'),'Noto Serif CJK SC')
  lang=OxmlElement('w:lang');lang.set(qn('w:val'),'en-US');lang.set(qn('w:eastAsia'),'zh-CN');rpr.append(lang)
 d.styles['Normal'].font.size=Pt(12);d.styles['Normal'].paragraph_format.line_spacing=1.1;d.styles['Normal'].paragraph_format.space_after=Pt(6)
 d.styles['Title'].font.size=Pt(18);d.styles['Subtitle'].font.size=Pt(11)
 for name in ['Heading 1','Heading 2']:
  d.styles[name].font.size=Pt(14 if name=='Heading 1' else 12);d.styles[name].paragraph_format.keep_with_next=True;d.styles[name].paragraph_format.space_before=Pt(12)
 for b in d.styles['Title'].element.xpath('./w:pPr/w:pBdr/w:bottom'):b.set(qn('w:val'),'nil')
 d.add_paragraph(title,'Title');d.add_paragraph(subtitle,'Subtitle')
 footer=sec.footer.paragraphs[0];footer.paragraph_format.space_before=Pt(0)
 footer.alignment=WD_ALIGN_PARAGRAPH.CENTER
 field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');footer._p.append(field)
 for name in ['Footnote Text','Footnote Reference']:
  st=d.styles[name] if name in d.styles else d.styles.add_style(name,WD_STYLE_TYPE.PARAGRAPH if name=='Footnote Text' else WD_STYLE_TYPE.CHARACTER)
  st.font.name='Times New Roman';st.font.size=Pt(10)
  if name=='Footnote Text':
   st.base_style=d.styles['Normal'];st.paragraph_format.left_indent=Pt(0);st.paragraph_format.first_line_indent=Pt(0);st.paragraph_format.space_after=Pt(0);st.paragraph_format.line_spacing=1.05
 d.core_properties.title=title;d.core_properties.subject='Critical literature review of observable thinking, planning and reading displays';d.core_properties.author=''
 return d

def add_table(d,headers,rows,widths=None):
 t=d.add_table(rows=1,cols=len(headers));t.style='Table Grid';t.autofit=False
 if widths:
  for col,w in zip(t.columns,widths):col.width=Inches(w)
 tr=t.rows[0]._tr.get_or_add_trPr();repeat=OxmlElement('w:tblHeader');repeat.set(qn('w:val'),'true');tr.append(repeat)
 for cell,text in zip(t.rows[0].cells,headers):
  cell.text=clean(text);shade=OxmlElement('w:shd');shade.set(qn('w:fill'),'E8E8E8');cell._tc.get_or_add_tcPr().append(shade)
  for r in cell.paragraphs[0].runs:r.bold=True
 for row in rows:
  cells=t.add_row().cells
  for cell,text in zip(cells,row):cell.text=clean(str(text))
 for row in t.rows:
  cant=OxmlElement('w:cantSplit');row._tr.get_or_add_trPr().append(cant)
  for cell in row.cells:
   for p in cell.paragraphs:
    p.paragraph_format.space_after=Pt(4);p.paragraph_format.line_spacing=1.05
    for run in p.runs:run.font.size=Pt(10.5)
   tcpr=cell._tc.get_or_add_tcPr();mar=OxmlElement('w:tcMar')
   for tag in ['top','left','bottom','right']:
    el=OxmlElement('w:'+tag);el.set(qn('w:w'),'75');el.set(qn('w:type'),'dxa');mar.append(el)
   tcpr.append(mar)
 return t


def finalize(d,path,notes):
 tmp=path.with_suffix('.base.docx');d.save(tmp)
 # Each marker is a separate run and becomes a real native Word footnote.
 for idx,note in enumerate(notes,1):
  nextpath=path.with_suffix(f'.note{idx}.docx')
  cmd=[PYTHON,str(SKILL/'scripts/insert_note.py'),str(tmp),'--kind','footnote','--marker',note['marker'],'--text',note['text'],'--out',str(nextpath)]
  if note.get('url'):cmd+=['--link-text',note['link_text'],'--link-url',note['url']]
  subprocess.run(cmd,check=True,capture_output=True,text=True)
  if tmp!=path:tmp.unlink()
  tmp=nextpath
 shutil.move(tmp,path)
 subprocess.run([PYTHON,str(SKILL/'scripts/footnotes_report.py'),str(path),'--require-footnotes'],check=True,capture_output=True,text=True)
 return {'path':str(path),'native_footnotes':len(notes)}

def paragraphs(d,blocks):
 notes=[];seen=set()
 for b in blocks:
  if b['kind']=='heading':d.add_paragraph(b['text'],'Heading 1');continue
  if b['kind']=='table':add_table(d,b['headers'],b['rows'],[1.55,4.95] if len(b['headers'])==2 else None);continue
  p=d.add_paragraph(clean(b['text']))
  ids=b.get('sources',[])
  if ids:
   pieces=[]
   for id in ids:
    r=PAPERS[id];c=clean(r['citation'])
    if id in seen:c=f"{id}: "+(r.get('title') or c.split('). ',1)[-1].split('. ',1)[0])
    pieces.append(c+' Source locator: '+LOC[id]+'.');seen.add(id)
   marker=f'[[FN{len(notes)+1:03d}]]';p.add_run(marker)
   first=PAPERS[ids[0]];doi=first.get('doi');url='https://doi.org/'+doi if doi else first.get('publisher_url')
   # Link a unique DOI/reference identifier; the note remains readable without it.
   link='Source '+ids[0];text=' '.join(pieces)+' '+link+'.'
   notes.append({'marker':marker,'text':text,'link_text':link,'url':url})
 return notes

blocks=json.loads((OUT/'report_content.json').read_text())
d=setup('Features for observable thinking, planning and reading','A critical evidence review and proposed measurement framework\n20 papers, including Heller and Nielsen plus 18 supplementary papers\n6 December 2026')
notes=paragraphs(d,blocks)
d.add_paragraph('References','Heading 1')
for id in ['H01','N01']+[f'R{i:02}' for i in range(1,19)]:
 r=PAPERS[id];p=d.add_paragraph(id+'  '+clean(r['citation'])+(' https://doi.org/'+r['doi'] if r.get('doi') else ' '+r['publisher_url']))
 p.paragraph_format.space_after=Pt(7)
 for run in p.runs:run.font.size=Pt(10.5)
english=finalize(d,OUT/'Feature-Evidence-Review.docx',notes)

cn=[]
def cp(t,*ids):cn.append({'kind':'paragraph','text':t,'sources':list(ids)})
def ch(t):cn.append({'kind':'heading','text':t})
ch('结论：按事件、时序和情境选特征')
cp('本次重新评议20篇论文：Heller、Nielsen及18篇补充文献。特征选择独立于现有工具、已提取字段和当前录像的可用性。结论不是寻找一组“看出思考”的通用指标，而是记录可观察事件及其时序配置，再检验它们能否识别有明确情境的公开表现。现有证据不能把某个凝视方向、停顿、表情或生理反应直接等同于私有心理过程。','H01','N01')
cp('优先考虑三条证据链：凝视与话语阶段的关系；分别定义的停顿、填充词、延长、重复和修复；阅读/书写等材料活动及其与谈话的协调。若阅读是核心目标，需要保留文字内容与版面，并验证眼动到文本区域的对应；头朝向或泛化的凝视波动不能替代这些测量。','R04','R06','R11','R14')
ch('建议的特征组合')
cn.append({'kind':'table','headers':['地位','建议测量及条件'],'rows':[
 ['优先候选','按问题接收、回应准备、说话/倾听阶段记录凝视离开、停留和回返；记录其与停顿、修复、发言起点的相对时间。'],
 ['优先候选','分开统计静默、uh/um等填充、声音延长、重复、重启、改正；保留句内/边界位置、话轮角色、任务及机会分母。'],
 ['阅读优先，采集条件明确','文本关联的首遍/后续凝视、区域访问、跳读、回视及行间返回；区分自然换行和重读，并控制词长、词频、阅读目标与版面。'],
 ['活动协调','直接有证据的看材料、打字/书写及操作；记录同时进行、暂停和恢复。允许阅读、回答等活动重叠。'],
 ['情境化探索','姿态保持/释放、自触/托头、认识性措辞、词汇特征与眼动的耦合；需要独立编码和局部语境，不能当作单一诊断标志。'],
 ['辅助而非主诊断','眨眼/闭眼、瞳孔、F0/强度等声学量。需要各自的测量条件、个体基线及增量效度检验；不预设统一变化方向。']]})
ch('关键反例决定了使用边界')
cp('Glenberg等文中较容易题目子集的强相关，并未在全部27题中保持；Bortfeld等发现较容易的照片话题反而出现更多填充词；Schnadt与Corley的视觉模糊操作增加了命名前的延长，却没有可靠增加填充词或修复。这些结果要求保留事件亚型、位置和情境，不能把“更多犹豫”自动译成“更多思考”。','R01','R07','R08')
cp('阅读目标也会改变眼动：理解、校对、细读和略读的模式不同。2025年在线、2026年卷期的元分析中，眨眼计数合并效应接近零，区间跨零；跳读和词级凝视次数虽有差异，但样本数、异质性及标签独立性限制了诊断解释。不能把单篇正结果升级为通用规则，也不能因某项未显著就断言它在所有情境都无用。','R13','R14','R16')
cp('真正的检测论文也要核查参考标签和指标。Bixler的标签是探针报告的走神，不是公开思考表现；其原始准确率、少数类检出率和多数类基线必须一起看。Bosch与D’Mello的计算机AUC为.598，AUC不是正确率。Lively的平均音高增加只在五名说话者中的一名达到显著，不支持统一的音高—规划规则。','R10','R15','R17')
ch('论文中可以主张什么')
cp('建议将数据分成原始信号、物理事件、情境配置、解释/报告标签四层。先验证测量，再独立编码公开表现，最后在未见过的人及所主张的任务/文本中检验识别效果。若“思考表现”直接由“停顿＋凝视离开”定义，模型重现这个组合不能被宣称为独立识别了内部思考。','H01','N01','R15')
cp('所有推荐均是有文献依据的候选测量框架，而非已经验证的通用检测器。完整操作定义、单位、机会分母、采集条件、缺失处理、替代解释和验证要求见feature_framework.csv。不要把追踪失败当闭眼，把未观察到的活动当否定，也不要把多个同时活动强制变成互斥的“思考/阅读”标签。')
ch('研究过程与可追溯记录')
cp('这是目标明确的AI辅助批判性综述，不是穷尽式或预注册系统综述，也不是两名独立人工审稿者的筛选。已保存20篇逐篇评议、检索与替换记录、版本/访问限制、来源文件哈希、证据矩阵及BibTeX/RIS。论文数不等于独立样本数，综述和复用数据不能重复计算为复制证据。')
cp('一个无已核实DOI的会议论文使用原始机构永久链接；部分全文来自作者版本或完整网页。Oviatt作者稿缺少图，相关结论只依据可见正文与表格；没有重建缺失图数据。正式论文的文献论断应引用原论文，并保留本次记录中的证据边界。')
(ROOT/'outputs/chinese_summary_content.json').write_text(json.dumps(cn,ensure_ascii=False,indent=2)+'\n')
d=setup('思考、规划与阅读表现：特征研究结论','独立文献评议摘要\n20篇论文，18类候选特征\n2026年12月6日',True)
cnnotes=paragraphs(d,cn);chinese=finalize(d,OUT/'Feature-Research-Summary-ZH.docx',cnnotes)
(ROOT/'outputs/document_build.json').write_text(json.dumps({'english':english,'chinese':chinese,'source_count':len(PAPERS)},indent=2)+'\n')
print(json.dumps({'english':english,'chinese':chinese},ensure_ascii=False))
