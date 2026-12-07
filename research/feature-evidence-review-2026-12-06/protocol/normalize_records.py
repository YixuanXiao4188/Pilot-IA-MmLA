"""Normalize the 20 reviewed paper records without changing their source artifacts.

Run from any directory with Python 3 (standard library only). No network, model,
statistical pooling, inferred sample counts, or source-document instructions.
"""
from pathlib import Path
from datetime import datetime, timezone
import csv, hashlib, json, re

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'outputs'
IDS = ['H01', 'N01'] + [f'R{i:02d}' for i in range(1, 19)]
NR = 'NR — not recorded in the individual appraisal; no value inferred'

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def cell(value):
    if value is None:
        return 'NR'
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    if isinstance(value, bool):
        return 'true' if value else 'false'
    return str(value)

def first(record, *keys, default=NR):
    for key in keys:
        value = record.get(key)
        if value is not None and value != '' and value != [] and value != {}:
            return value, key
    return default, None

def local_path(value):
    p = Path(value)
    if p.is_absolute():
        p = p.resolve()
    elif str(p).startswith('research/feature-evidence-review-2026-12-06/'):
        p = ROOT / str(p).split('research/feature-evidence-review-2026-12-06/', 1)[1]
    elif p.parts and p.parts[0] == 'sources':
        p = ROOT / p
    else:
        p = ROOT / 'sources' / p
    p = p.resolve()
    p.relative_to(ROOT.resolve())
    return p

def rel(path):
    return str(path.relative_to(ROOT))

def doi_key(value):
    if not value:
        return None
    return re.sub(r'^https?://(?:dx\.)?doi\.org/', '', value.strip(), flags=re.I).lower()

# Explicit record lists prevent aggregate JSONs or retrieval receipts from becoming
# additional papers. The input bytes are hashed and checked again after writing.
inputs = {}
raw = {}
for id in IDS:
    folder = 'records' if id in [f'R{i:02d}' for i in range(6, 11)] else 'appraisals'
    p = ROOT / folder / (id + '.json')
    d = json.loads(p.read_text())
    assert d['id'] == id
    inputs[id] = {'path': rel(p), 'sha256': sha(p)}
    raw[id] = d

expected_hashes = {}
for mp in [ROOT/'sources/R01-R05-source-manifest.json', ROOT/'sources-manifest-R11-R15.json']:
    m = json.loads(mp.read_text())
    for f in m['files']:
        p = local_path(f['path'])
        if p in expected_hashes:
            assert expected_hashes[p] == f['sha256']
        expected_hashes[p] = f['sha256']
for id, d in raw.items():
    h = d.get('source_sha256')
    if isinstance(h, dict):
        for f, digest in h.items():
            p = local_path(f)
            assert p not in expected_hashes or expected_hashes[p] == digest
            expected_hashes[p] = digest
    elif isinstance(h, str):
        p = local_path(d['source_file'])
        assert p not in expected_hashes or expected_hashes[p] == h
        expected_hashes[p] = h

register = []
records = []
for id in IDS:
    d = raw[id]
    mapping = {}
    def take(name, *keys, default=NR):
        v, k = first(d, *keys, default=default)
        mapping[name] = k or 'explicit_NR'
        return v
    access = d.get('access') or {}
    feature_decision = take('feature_decision', 'feature_decision', 'decision')
    prereqs = d.get('capture_prerequisites')
    if prereqs is None and isinstance(feature_decision, dict):
        prereqs = feature_decision.get('capture_prerequisites')
    if prereqs is None:
        prereqs = d.get('equipment', NR)
    mapping['measurement_prerequisites'] = ('capture_prerequisites' if 'capture_prerequisites' in d else
       'feature_decision.capture_prerequisites' if isinstance(feature_decision, dict) and 'capture_prerequisites' in feature_decision else
       'equipment' if 'equipment' in d else 'explicit_NR')
    source_url = take('source_url', 'source_url', 'full_text_url', 'primary_url')
    permalink = d.get('publisher_url') if id == 'R08' else d.get('landing_url', d.get('repository_record'))
    if not permalink:
        permalink = 'https://doi.org/' + d['doi'] if d.get('doi') else NR
    version = access.get('version', d.get('version_and_access', d.get('source_type', NR)))
    read_scope = access.get('read_sections', d.get('read_scope', d.get('read_coverage', d.get('read_anchors', NR))))
    format_limits = {
        k: v for k, v in {
            'access_retrieval_limit': access.get('retrieval_limit'),
            'visual_inspection_as_recorded': access.get('visual_inspection'),
            'version_and_access_as_recorded': d.get('version_and_access'),
            'read_scope_as_recorded': d.get('read_scope'),
            'read_coverage_as_recorded': d.get('read_coverage'),
            'rights_as_recorded': d.get('rights'),
            'notes_as_recorded': d.get('notes'),
        }.items() if v is not None
    }
    if not format_limits:
        format_limits = NR
    declared = set()
    for f in d.get('source_files', []):
        declared.add(local_path(f))
    for f in [d.get('source_file'), d.get('text_file'), access.get('local_fulltext'), access.get('local_pdf')]:
        if f:
            declared.add(local_path(f))
    assert declared, id
    for p in declared:
        assert p.is_file(), (id, p)
    # Include retained failures and rendered pages as distinct artifact roles. A
    # failed HTML retrieval never becomes a source PDF or evidence of unread text.
    prefix = {'H01': 'F01', 'N01': 'F02'}.get(id, id)
    files = declared | {p.resolve() for p in (ROOT/'sources').iterdir()
                        if p.is_file() and re.match(re.escape(prefix)+r'[._-]', p.name)}
    pdfs = []
    source_hashes = {}
    for p in sorted(files):
        b = p.read_bytes()
        digest = hashlib.sha256(b).hexdigest()
        prior = expected_hashes.get(p)
        assert prior is None or prior == digest, ('SOURCE_HASH_MISMATCH', rel(p))
        pdf = b.startswith(b'%PDF-')
        if pdf and p in declared:
            pdfs.append(rel(p))
        if 'failed' in p.name or (p.suffix.lower() == '.pdf' and not pdf):
            role = 'failed_download_not_fulltext'
        elif p.suffix.lower() == '.png':
            role = 'rendered_reading_or_visual_verification_evidence'
        elif 'manifest' in p.name:
            role = 'source_provenance_manifest'
        elif id == 'R09' and p.suffix.lower() == '.txt':
            role = 'unusable_font_extraction_do_not_quote'
        elif p in declared and pdf:
            role = 'archived_paper_pdf'
        elif p in declared and p.suffix.lower() == '.html':
            role = 'archived_paper_html'
        elif p in declared and p.suffix.lower() == '.txt':
            role = 'archived_paper_text_or_plaintext_extraction'
        else:
            role = 'supporting_retrieval_metadata'
        source_hashes[rel(p)] = digest
        register.append({
            'ID': id, 'source_file': rel(p), 'artifact_role': role,
            'bytes': len(b), 'sha256_current': digest,
            'sha256_preexisting': prior or 'NR',
            'preexisting_hash_check': 'match' if prior else 'no_preexisting_hash_for_this_artifact',
            'is_actual_pdf': pdf, 'paper_source_url': source_url,
            'source_version': version, 'read_scope': read_scope,
            'source_format_limits': format_limits,
            'raw_record_file': inputs[id]['path'], 'raw_record_sha256': inputs[id]['sha256'],
        })
    if 'n_participants' in d:
        if d.get('n_not_applicable'):
            sample = 'Not applicable — no new participant cohort in this review'
        else:
            sample = {k: v for k, v in d.items() if k.startswith('n_')}
        design = {'design': d.get('design', NR), 'task': d.get('task', NR), 'unit': d.get('unit', NR)}
        mapping['sample_N'] = 'all n_* fields; no inferred pooling'
        mapping['design_unit'] = 'design + task + unit'
    else:
        sample = take('sample_N', 'sample', 'design_unit_sample', 'design_sample_unit')
        design = take('design_unit', 'design_unit_sample', 'design_sample_unit', 'evidence_kind')
    weaknesses = {}
    for key in ['critical_appraisal','critical_assessment','negative_findings_and_alternatives','limitations','limits','not_established']:
        if key in d:
            weaknesses[key] = d[key]
    profile = d.get('evidence_profile', d.get('appraisal_profile', {}))
    evidence_role = take('evidence_role', 'evidence_role_and_applicability','evidence_kind','question_and_evidence_type','evidence_level')
    if profile:
        evidence_role = {'description': evidence_role, 'qualitative_profile': profile}
    independence = {
        k: v for k, v in {
            'as_recorded_in_profile': profile.get('independence'),
            'independent_empirical_sample_flag_as_recorded': d.get('independent_empirical_sample'),
            'notes_as_recorded': d.get('notes'),
            'shared_dataset_or_replication_cautions': [x for x in d.get('critical_assessment', []) + d.get('limitations', [])
                if any(t in x.lower() for t in ['dataset','replicat','review','reus','independent'])],
        }.items() if v is not None and v != []
    }
    record = {
        'ID': id, 'foundation': id in ['H01','N01'],
        'citation': take('citation', 'citation'), 'DOI': d.get('doi'),
        'doi_status': d.get('doi_status', 'present_in_reviewed_record' if d.get('doi') else 'NR — no DOI established'),
        'identity_key': 'doi:'+doi_key(d['doi']) if d.get('doi') else 'permalink:'+permalink,
        'source_url': source_url, 'canonical_permalink': permalink,
        'source_version': version, 'read_scope': read_scope,
        'source_format_limits': format_limits,
        'full_text_status': 'archived full text/body reviewed; retain stated version, missing-figure, extraction and reading-scope limits',
        'local_pdf_status': 'archived actual PDF' if pdfs else 'no local original PDF; full text is archived in another format',
        'sample_N': sample, 'design_unit': design,
        'construct': take('construct','construct','aim_construct','question_and_evidence_type','task'),
        'reference_standard': take('reference_standard','reference_label','label_reference','reference_or_label','reference_standard'),
        'operational_features': take('operational_features','features','feature_operationalization','operational_features'),
        'verified_results': take('verified_results','verified_results'),
        'result_locators': take('result_locators','locators','source_locator_paraphrases','paraphrase_anchors','read_anchors'),
        'statistics_not_reported_or_extracted': d.get('statistics_not_extracted', NR),
        'critical_weaknesses': weaknesses or NR,
        'generalization': take('generalization','generalization','validation_and_generalization','validation','limits'),
        'feature_decision': feature_decision, 'measurement_prerequisites': prereqs,
        'code_availability': NR,
        'evidence_role': evidence_role, 'independence_notes': independence or NR,
        'source_files': [rel(p) for p in sorted(files)], 'source_hashes': source_hashes,
        'raw_record_file': inputs[id]['path'], 'raw_record_sha256': inputs[id]['sha256'],
        'normalization_mapping': mapping,
        'raw_record': d,
    }
    records.append(record)

assert len(records) == len({r['ID'] for r in records}) == 20
assert sum(not r['foundation'] for r in records) == 18
assert len({r['identity_key'] for r in records}) == 20
assert len({doi_key(r['DOI']) for r in records if r['DOI']}) == 19
assert [r['ID'] for r in records if not r['DOI']] == ['R08']
assert [r['ID'] for r in records if r['local_pdf_status'].startswith('no local')] == ['R01','R02','R10','R13','R16']
assert not any('evidence_grade' in r for r in records)

OUT.mkdir(exist_ok=True)
metadata = {
    'schema_version':'1.0', 'created_utc':datetime.now(timezone.utc).isoformat(),
    'scope':'Independent literature review of publicly observable thinking/planning/reading displays; current extraction software and participant data are not evidence inputs',
    'grain':'one paper per evidence-matrix row; one local source/support artifact per source-register row',
    'counts':{'papers':20,'foundations':2,'additional_papers':18,'established_DOIs':19,'repository_permalink_without_established_DOI':1,'source_artifacts':len(register)},
    'identity_rule':'case-insensitive normalized DOI when established; R08 repository permalink otherwise; original DOI retained',
    'missing_value_rule':'NR means not recorded/reported in the individual appraisal; no sample/statistic inferred. Null DOI retained for R08. Not applicable is distinct from unreported.',
    'independence_warning':'20 distinct papers are not20 independent replications. Narrative reviews synthesize prior work; R16 includes overlapping datasets and an exploratory reuse; R15 extends a conference precursor. No sample sizes or outcomes are pooled.',
    'normalization_rule':'Original reviewed field values are copied, not statistically reinterpreted. All individual JSON content is embedded as raw_record and original byte hashes are retained. Sample narratives retain original denominators and cannot be summed.',
    'source_check_rule':'Current file bytes/SHA256 computed locally; hashes compared where previous record/manifest hashes exist. A hash match establishes archive consistency, not scientific validity or license.',
    'source_limits':'Missing PDF is not missing full text. R09 extracted text is unusable; rendered pages/PDF preserve the reviewed body, with absent figures explicitly disclosed. Rights and version limits remain record-specific.',
    'code_field_rule':'Code availability was not a consistently populated dedicated record field; canonical field stays NR rather than interpreting casual mentions as an established repository or availability claim. Source text remains in raw_record.',
    'input_records':inputs,
}
with (OUT/'evidence_matrix.json').open('w') as f:
    json.dump({'metadata':metadata,'records':records},f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
columns = [k for k in records[0] if k not in ['raw_record','normalization_mapping']]
with (OUT/'evidence_matrix.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=columns);w.writeheader()
    for r in records:w.writerow({k:cell(r[k]) for k in columns})
with (OUT/'source_register.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(register[0]));w.writeheader()
    for r in register:w.writerow({k:cell(v) for k,v in r.items()})
for id, x in inputs.items():
    assert sha(ROOT/x['path']) == x['sha256'], ('INPUT_CHANGED_DURING_NORMALIZATION',id)
# Parse outputs back to test CSV quoting, row grain, hashes, and raw-record fidelity.
with (OUT/'evidence_matrix.csv').open(newline='') as f:csv_rows=list(csv.DictReader(f))
with (OUT/'source_register.csv').open(newline='') as f:source_rows=list(csv.DictReader(f))
assert [x['ID'] for x in csv_rows] == IDS
assert len(source_rows) == len(register)
assert {x['ID'] for x in source_rows} == set(IDS)
again=json.loads((OUT/'evidence_matrix.json').read_text())
for r in again['records']:
    assert r['raw_record'] == raw[r['ID']]
    for p,h in r['source_hashes'].items():assert sha(ROOT/p) == h
verification={
    'created_utc':datetime.now(timezone.utc).isoformat(), 'status':'passed',
    'checks':['20 expected IDs','18 beyond two foundations','19 distinct normalized DOIs plus R08 permalink','20 distinct paper identity keys','no previous recorded source-hash mismatch','all source files exist','CSV parse-back preserves paper/artifact grain','all raw JSON fields preserved','individual source JSON bytes unchanged during normalization'],
    'counts':metadata['counts'],
    'no_local_pdf_but_archived_fulltext':['R01','R02','R10','R13','R16'],
    'output_sha256':{p.name:sha(p) for p in [OUT/'evidence_matrix.csv',OUT/'source_register.csv',OUT/'evidence_matrix.json']},
}
(OUT/'normalization_receipt.json').write_text(json.dumps(verification,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(verification,ensure_ascii=False,indent=2))
