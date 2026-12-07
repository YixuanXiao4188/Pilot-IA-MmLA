"""Check reviewed artifact consistency and package review-owned work, not papers."""
from pathlib import Path
import csv
import hashlib
import json
import re
import zipfile
from datetime import datetime, timezone
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'outputs'
IDS = ['H01', 'N01'] + [f'R{i:02}' for i in range(1, 19)]
W = '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
# These exact DOCX bytes were rendered and visually inspected on every page.
REVIEWED = {
    'Feature-Evidence-Review.docx': {
        'sha256': '11a22b2641afd6ccf51fb75a326abed8e94b8b70bf440d22aff3d0c2e139d93b',
        'native_footnotes': 26, 'pages': 10, 'render_dir': 'english-final',
        'visual_review': 'All final pages 1–5 and 6–10 inspected individually by two AI review agents; footnote 16 inspected enlarged. No blocking layout defects.',
    },
    'Feature-Research-Summary-ZH.docx': {
        'sha256': '380164ab8936692bb4e8654337f9587a13105b4be4585613ef925751e5a2aa25',
        'native_footnotes': 6, 'pages': 4, 'render_dir': 'chinese-final',
        'visual_review': 'All four final pages inspected individually by the primary AI reviewer. Chinese glyphs, tables, notes and centered footers readable.',
    },
}

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read_json(path):
    return json.loads(path.read_text())

def read_csv(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))

def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')

checks = []
matrix = read_json(OUT / 'evidence_matrix.json')['records']
assert [x['ID'] for x in matrix] == IDS
assert len(read_csv(OUT / 'evidence_matrix.csv')) == 20
assert len({x['identity_key'] for x in matrix}) == 20
assert len({x['DOI'].lower() for x in matrix if x['DOI']}) == 19
assert next(x for x in matrix if x['ID'] == 'R08')['canonical_permalink'] == 'https://escholarship.org/uc/item/9337x2hk'
for record in matrix:
    assert sha(ROOT / record['raw_record_file']) == record['raw_record_sha256']
    assert (ROOT / 'appraisals' / (record['ID'] + '.md')).is_file()
checks.append('20 distinct papers, 18 additional to Heller/Nielsen; 20 appraisal texts; raw individual record hashes unchanged')

sources = read_csv(OUT / 'source_register.csv')
for row in sources:
    assert sha(ROOT / row['source_file']) == row['sha256_current'], row['source_file']
checks.append(f'All {len(sources)} registered local source/support artifact hashes match')
prior_receipt = read_json(OUT / 'normalization_receipt.json')
for name, expected in prior_receipt['output_sha256'].items():
    assert sha(OUT / name) == expected, name
checks.append('Normalized output hashes match the normalization receipt')

framework = read_json(OUT / 'feature_framework.json')['features']
assert [x['feature_id'] for x in framework] == [f'FE{i:02}' for i in range(1, 19)]
assert read_csv(OUT / 'feature_framework.csv') == framework
referenced = set()
for feature in framework:
    supporting = set(feature['supporting_paper_ids'].split(','))
    assert supporting <= set(IDS)
    referenced |= supporting
    assert all(str(v).strip() for v in feature.values())
assert referenced == set(IDS)
checks.append('18 complete feature families; CSV/JSON agree; every feature source ID resolves; all 20 papers represented')

bib = (OUT / 'references.bib').read_text()
ris = (OUT / 'references.ris').read_text()
assert set(re.findall(r'@\w+\{([^,]+),', bib)) == set(IDS)
assert len(re.findall(r'^TY  - ', ris, re.M)) == 20
assert len(re.findall(r'^ER  -', ris, re.M)) == 20
assert len(read_json(OUT / 'bibliography_records.json')['records']) == 20
checks.append('BibTeX, RIS and structured bibliography each contain 20 paper records')

document_checks = {}
for name, reviewed in REVIEWED.items():
    path = OUT / name
    assert sha(path) == reviewed['sha256'], 'Document changed: render and visually inspect the new bytes before updating REVIEWED'
    with zipfile.ZipFile(path) as archive:
        body = ET.fromstring(archive.read('word/document.xml'))
        notes = ET.fromstring(archive.read('word/footnotes.xml'))
        refs = [int(x.attrib[W + 'id']) for x in body.iter(W + 'footnoteReference')]
        note_ids = [int(x.attrib[W + 'id']) for x in notes.findall(W + 'footnote') if int(x.attrib[W + 'id']) > 0]
        assert len(refs) == reviewed['native_footnotes']
        assert set(refs) == set(note_ids) and len(refs) == len(set(refs))
        text = ''.join(x.text or '' for x in body.iter(W + 't'))
        assert '[[FN' not in text
        assert not any(token in text for token in ['TODO', 'TBD', 'codex-file-citation', 'turn0search'])
        for note in notes.findall(W + 'footnote'):
            if int(note.attrib[W + 'id']) > 0:
                assert ''.join(x.text or '' for x in note.iter(W + 't')).strip()
    rendered = ROOT / 'rendered' / reviewed['render_dir']
    assert len(list(rendered.glob('page-*.png'))) == reviewed['pages']
    document_checks[name] = reviewed
checks.append('Native footnote references, nonempty note contents and final rendered page counts verified against visually inspected DOCX hashes')

receipt = {
    'created_utc': datetime.now(timezone.utc).isoformat(),
    'status': 'passed',
    'counts': {'papers': 20, 'additional_papers': 18, 'feature_families': 18,
               'established_DOIs': 19, 'source_support_artifacts': len(sources)},
    'checks': checks,
    'documents': document_checks,
    'interpretation': 'Structural consistency and AI visual review only; not independent human screening, scientific validation, diagnostic validation or an exhaustive systematic search.',
}
write_json(OUT / 'final_audit_receipt.json', receipt)

# Include own research artifacts and logs. Keep collected papers and large font/render derivatives local.
selected = []
for path in ROOT.rglob('*'):
    if not path.is_file():
        continue
    rel = path.relative_to(ROOT)
    if any(part in {'sources', 'rendered', 'fonts', '__pycache__', '.DS_Store'} for part in rel.parts):
        continue
    if rel.name in {'Feature-Research-Package.zip', 'research-package-manifest.json'}:
        continue
    if path.suffix.lower() not in {'.docx', '.csv', '.json', '.jsonl', '.md', '.py', '.txt', '.bib', '.ris'}:
        continue
    selected.append(path)
selected.sort()
manifest = {
    'created_utc': datetime.now(timezone.utc).isoformat(),
    'source_archive_excluded': True,
    'note': 'Source URLs/versions/read scopes/hashes are retained in source_register.csv. Registered sources themselves, internal renders and font binaries remain in the original local research directory.',
    'files': [{'path': str(p.relative_to(ROOT)), 'bytes': p.stat().st_size, 'sha256': sha(p)} for p in selected],
}
manifest_path = OUT / 'research-package-manifest.json'
write_json(manifest_path, manifest)
package = OUT / 'Feature-Research-Package.zip'
with zipfile.ZipFile(package, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
    for path in selected + [manifest_path]:
        archive.write(path, arcname=str(Path(ROOT.name) / path.relative_to(ROOT)))
with zipfile.ZipFile(package) as archive:
    assert archive.testzip() is None
    assert not any('/sources/' in x or '/rendered/' in x or '/fonts/' in x for x in archive.namelist())
print(json.dumps({'status': 'passed', 'package': str(package), 'bytes': package.stat().st_size,
                  'package_sha256': sha(package), 'packaged_files': len(selected) + 1,
                  'checks': checks}, ensure_ascii=False, indent=2))
