"""Build20 references using reviewed papers, with checked Crossref support.
No network. Dedicated overrides below preserve paper-author lists and issue years
where registry data are absent, incomplete or use the online year.
"""
from pathlib import Path
import json,hashlib,re,html
ROOT=Path(__file__).resolve().parent.parent
OUT=ROOT/'outputs'
data=json.loads((OUT/'evidence_matrix.json').read_text())
rows={r['ID']:r for r in data['records']}
# Manually transcribed from reviewed citation/source records. Initials remain
# initials unless the primary metadata actually establishes a full given name.
fallback={
'H01':dict(author=[('Heller','Vivien')],year=2021,title='Embodied Displays of “Doing Thinking.” Epistemic and Interactive Functions of Thinking Displays in Children’s Argumentative Activities',journal='Frontiers in Psychology',volume='12',article_number='636671'),
'N01':dict(author=[('Nielsen','Søren Beck')],year=2021,title='Interactional Integration of Talk and Note-Taking',journal='Psychology of Language and Communication',volume='25',issue='1',pages='145-167'),
'R01':dict(author=[('Glenberg','A. M.'),('Schroeder','J. L.'),('Robertson','D. A.')],year=1998,title='Averting the gaze disengages the environment and facilitates remembering',journal='Memory & Cognition',volume='26',issue='4',pages='651-658'),
'R02':dict(author=[('Doherty-Sneddon','G.'),('Phelps','F. G.')],year=2005,title='Gaze aversion: A response to cognitive or social difficulty?',journal='Memory & Cognition',volume='33',issue='4',pages='727-733'),
'R03':dict(author=[('Doherty-Sneddon','G.'),('Bruce','V.'),('Bonner','L.'),('Longbotham','S.'),('Doyle','C.')],year=2002,title='Development of gaze aversion as disengagement from visual information',journal='Developmental Psychology',volume='38',issue='3',pages='438-445'),
'R04':dict(author=[('Servais','A.'),('Préa','N.'),('Hurter','C.'),('Barbeau','E. J.')],year=2023,title='Why and when do you look away when trying to remember? Gaze aversion as a marker of the attentional switch to the internal world during memory retrieval',journal='Acta Psychologica',volume='240',article_number='104041'),
'R05':dict(author=[('Smilek','D.'),('Carriere','J. S. A.'),('Cheyne','J. A.')],year=2010,title='Out of mind, out of sight: Eye blinking as indicator and embodiment of mind wandering',journal='Psychological Science',volume='21',issue='6',pages='786-789'),
'R06':dict(author=[('Clark','H. H.'),('Fox Tree','J. E.')],year=2002,title='Using uh and um in spontaneous speaking',journal='Cognition',volume='84',issue='1',pages='73-111'),
'R07':dict(author=[('Bortfeld','H.'),('Leon','S. D.'),('Bloom','J. E.'),('Schober','M. F.'),('Brennan','S. E.')],year=2001,title='Disfluency rates in conversation: Effects of age, relationship, topic, role, and gender',journal='Language and Speech',volume='44',issue='2',pages='123-147'),
'R08':dict(author=[('Schnadt','Michael J.'),('Corley','Martin')],year=2006,title='The influence of lexical, conceptual and planning based factors on disfluency production',booktitle='Proceedings of the Annual Meeting of the Cognitive Science Society',volume='28',pages='750-755',entry_type='inproceedings'),
'R09':dict(author=[('Oviatt','S.')],year=1995,title='Predicting spoken disfluencies during human–computer interaction',journal='Computer Speech & Language',volume='9',issue='1',pages='19-35'),
'R10':dict(author=[('Lively','S. E.'),('Pisoni','D. B.'),('Van Summers','W.'),('Bernacki','R. H.')],year=1993,title='Effects of cognitive workload on speech production: Acoustic analyses and perceptual consequences',journal='The Journal of the Acoustical Society of America',volume='93',issue='5',pages='2962-2973'),
'R11':dict(author=[('Rayner','K.')],year=2009,title='Eye movements in reading: Models and data',journal='Journal of Eye Movement Research',volume='2',issue='5',article_number='2',pages='1-10'),
'R12':dict(author=[('Just','M. A.'),('Carpenter','P. A.')],year=1980,title='A theory of reading: From eye fixations to comprehension',journal='Psychological Review',volume='87',issue='4',pages='329-354'),
'R13':dict(author=[('Kaakinen','J. K.'),('Hyönä','J.')],year=2010,title='Task effects on eye movements during reading',journal='Journal of Experimental Psychology: Learning, Memory, and Cognition',volume='36',issue='6',pages='1561-1566'),
'R14':dict(author=[('Strukelj','A.'),('Niehorster','D. C.')],year=2018,title='One page of text: Eye movements during regular and thorough reading, skimming, and spell checking',journal='Journal of Eye Movement Research',volume='11',issue='1',article_number='1',pages='1-22'),
'R15':dict(author=[('Bixler','R.'),('D’Mello','S.')],year=2016,title='Automatic gaze-based user-independent detection of mind wandering during computerized reading',journal='User Modeling and User-Adapted Interaction',volume='26',issue='1',pages='33-68',online_year=2015),
'R16':dict(author=[('Mézière','Diane C.'),('Hautala','Niilo E.'),('Heikkilä','Timo T.'),('Kaakinen','Johanna K.')],year=2026,title='Eye-movement markers of mind wandering during reading: A meta-analysis',journal='Memory & Cognition',volume='54',issue='3',pages='1064-1089',online_year=2025),
'R17':dict(author=[('Bosch','Nigel'),('D’Mello','Sidney K.')],year=2022,title='Can computers outperform humans in detecting user zone-outs? Implications for intelligent interfaces',journal='ACM Transactions on Computer-Human Interaction',volume='29',issue='2',article_number='10',pages='1-33'),
'R18':dict(author=[('Mathôt','Sebastiaan')],year=2018,title='Pupillometry: Psychology, physiology, and function',journal='Journal of Cognition',volume='1',issue='1',article_number='16'),
}

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def clean(s):return html.unescape(str(s))
def bib(s):
    s=str(s).replace('\\','\\textbackslash{}')
    for a,b in [('&','\\&'),('%','\\%'),('#','\\#'),('_','\\_')]:s=s.replace(a,b)
    return s

author_overrides={'R06':'Crossref lists only H Clark; reviewed original paper/citation lists Clark and Fox Tree, both preserved.',
                  'R08':'Full names Michael J. Schnadt and Martin Corley verified on archived eScholarship PDF cover.'}
notes={
'R03':'Author manuscript cover page range438–455 is erroneous; verified final range438–445 used.',
'R04':'Final published title used; detailed critique refers to author postprint with title/abstract differences.',
'R08':'No DOI established from reviewed sources; original repository permalink used.',
'R09':'Critique reads author manuscript with absent Figures1–4; final journal citation metadata retained.',
'R11':'Article publication/citation year2009 retained despite issue header2008.',
'R15':'Issue year2016; first published online2015. Critique reads author-distributed preprint.',
'R16':'Issue year2026; first published online17October2025.',
'R17':'Final article has33pages; critique reads35-page author-distributed version.',
}
result=[]
for id,r in rows.items():
    b=dict(fallback[id]); provenance={k:'reviewed citation/source fallback' for k in b}
    mp=ROOT/'sources/metadata'/(id+'.json')
    metadata=None
    if mp.exists():
        doc=json.loads(mp.read_text());metadata=doc.get('message')
        assert metadata and metadata['DOI'].lower()==r['DOI'].lower()
        # Crossref supports bibliographic identity, not an automatic override of
        # verified author lists, article numbers, physical-source versions or years.
        for mk,bk in [('title','title'),('container-title','journal'),('volume','volume'),('issue','issue'),('page','pages'),('article-number','article_number')]:
            if mk in metadata:
                value=metadata[mk][0] if isinstance(metadata[mk],list) else metadata[mk]
                if bk=='pages' and value==b.get('article_number'):
                    continue
                b[bk]=clean(value).rstrip('.') if bk=='title' else clean(value)
                provenance[bk]='Crossref metadata corroborated against reviewed citation'
        if id not in author_overrides:
            authors=metadata.get('author',[])
            assert len(authors)==len(b['author']),('AUTHOR_COUNT_DISAGREEMENT',id)
            b['author']=[(clean(x['family']),clean(x.get('given',''))) for x in authors]
            provenance['author']='Crossref authors; count checked against reviewed citation'
    # Final citation years and article numbers remain the paper-verified fallback.
    b['ID']=id;b['DOI']=r['DOI'];b['URL']=r['canonical_permalink']
    if id=='R08':assert b['DOI'] is None and b['URL']=='https://escholarship.org/uc/item/9337x2hk'
    b['entry_type']=b.get('entry_type','article')
    b['note']=notes.get(id)
    b['field_provenance']=provenance
    b['input_record']=r['raw_record_file'];b['input_record_sha256']=r['raw_record_sha256']
    b['metadata_file']=str(mp.relative_to(ROOT)) if metadata else None
    b['metadata_file_sha256']=sha(mp) if metadata else None
    b['metadata_status']='retrieved and selectively checked' if metadata else 'registry lookup unavailable/not applicable; reviewed paper citation/source used'
    b['author_override_note']=author_overrides.get(id)
    result.append(b)

assert len(result)==20 and sum(x['DOI'] is not None for x in result)==19
assert {x['ID'] for x in result}==set(rows)
assert next(x for x in result if x['ID']=='R06')['author']==[('Clark','H. H.'),('Fox Tree','J. E.')]
assert next(x for x in result if x['ID']=='R11')['year']==2009
assert next(x for x in result if x['ID']=='R16')['year']==2026
bibs=[];ris=[]
for b in result:
    fields={'author':' and '.join(f'{f}, {g}' for f,g in b['author']),
            'title':b['title'],'year':b['year']}
    for k in ['journal','booktitle','volume','pages']:
        if k in b:fields[k]=b[k].replace('-','--') if k=='pages' else b[k]
    if b.get('issue'):fields['number']=b['issue']
    if b.get('article_number'):fields['eid']=b['article_number']
    if b.get('DOI'):fields['doi']=b['DOI']
    fields['url']=b['URL']
    if b.get('note'):fields['note']=b['note']
    bibs.append('@'+b['entry_type']+'{'+b['ID']+',\n'+',\n'.join('  '+k+' = {'+bib(v)+'}' for k,v in fields.items())+'\n}\n')
    lines=['TY  - '+('CPAPER' if b['entry_type']=='inproceedings' else 'JOUR'),'ID  - '+b['ID']]
    lines += ['AU  - '+f+', '+g for f,g in b['author']]
    lines += ['TI  - '+b['title'],'PY  - '+str(b['year']),('T2  - ' if b['entry_type']=='inproceedings' else 'JO  - ')+b.get('journal',b.get('booktitle'))]
    if b.get('volume'):lines.append('VL  - '+b['volume'])
    if b.get('issue'):lines.append('IS  - '+b['issue'])
    if b.get('pages'):
        lo,sep,hi=b['pages'].partition('-');lines.append('SP  - '+lo)
        if sep:lines.append('EP  - '+hi)
    elif b.get('article_number'):lines.append('SP  - '+b['article_number'])
    if b.get('DOI'):lines.append('DO  - '+b['DOI'])
    lines.append('UR  - '+b['URL'])
    note='; '.join(x for x in [('Article '+b['article_number']) if b.get('article_number') else None,b.get('note')] if x)
    if note:lines.append('N1  - '+note)
    lines += ['ER  - ','']
    ris.append('\n'.join(lines))
(OUT/'references.bib').write_text('\n'.join(bibs))
(OUT/'references.ris').write_text('\n'.join(ris))
(OUT/'bibliography_records.json').write_text(json.dumps({'created_from':'reviewed individual records plus archived Crossref metadata; no new retrieval','records':result},ensure_ascii=False,indent=2,allow_nan=False)+'\n')
assert len(re.findall(r'^@(?:article|inproceedings)\{', (OUT/'references.bib').read_text(),re.M))==20
assert (OUT/'references.bib').read_text().count('{')==(OUT/'references.bib').read_text().count('}')
rr=(OUT/'references.ris').read_text();assert rr.count('TY  - ')==rr.count('ER  - ')==20 and rr.count('DO  - ')==19
assert re.search(r'ID  - R08\n(?:(?!ER  -).)*DO  -',rr,re.S) is None
print(json.dumps({'references':20,'DOIs':19,'Crossref_records_used':sum(x['metadata_file'] is not None for x in result),'fallback_only':[x['ID'] for x in result if x['metadata_file'] is None],'author_override':author_overrides,'files':{p.name:sha(p) for p in [OUT/'references.bib',OUT/'references.ris',OUT/'bibliography_records.json']}},ensure_ascii=False,indent=2))
