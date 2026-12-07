"""Inspect and package the completed local research-feature run for immediate ML."""
from pathlib import Path
import csv
import gzip
import hashlib
import json
import math
import sys
import zipfile

from pilot_features.common import code_fingerprint, read_jsonl

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT / '.local-data/results/literature-features-2026-12-07'
run = json.loads((OUT / 'run.json').read_text())
assert run['status'] == 'complete'
assert run['code_fingerprint'] == code_fingerprint(), 'Production code changed after extraction'
framework = json.loads((ROOT / 'research/feature-evidence-review-2026-12-06/outputs/feature_framework.json').read_text())['features']
dictionary = json.loads((OUT / 'feature_dictionary.json').read_text())

def csv_rows(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))

def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

coverage = csv_rows(OUT / 'coverage_interview.csv')
selection = json.loads((OUT / 'ml/feature_selection.json').read_text())
core_names = selection['core']
core = csv_rows(OUT / 'ml/X_core.csv')
complete = csv_rows(OUT / 'ml/X_core_complete.csv')
identities = csv_rows(OUT / 'ml/rows.csv')
assert len(core) == len(identities) == run['counts']['interview_windows']
assert len(core_names) > 0 and len(complete) == run['counts']['ml_joint_complete_windows']
assert all(set(row) == set(core_names) for row in core)
assert all(all(value and math.isfinite(float(value)) for value in row.values()) for row in complete)
assert len(complete) / len(core) >= .90
for name in core_names:
    assert sum(bool(row[name]) for row in core) / len(core) >= .90
assert not any(key in core_names for key in ['participant_id', 'question_id', 'target', 'assigned_condition'])
source_rows = list(read_jsonl(OUT / 'all_source_windows.jsonl.gz'))
analysis_rows = list(read_jsonl(OUT / 'analysis_windows.jsonl.gz'))
keys = [(r['source_sha256'], r['start'], r['end']) for r in source_rows]
assert len(set(keys)) == len(keys) == run['counts']['all_source_windows']
assert sum(r['analysis_selected'] for r in source_rows) == len(analysis_rows) == run['counts']['analysis_windows']
assert all(r['end'] - r['start'] == 5 for r in source_rows)
for row in source_rows:
    for name, value in row['features'].items():
        if value is not None:
            assert row['qualification'][name] is True
            assert isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)

# Independent arithmetic replay of fully observed, bookended VAD pauses.
from pilot_features.intervals import duration, intersect, union
pause_checks = 0
for record in run['recordings']:
    receipt = json.loads(Path(record['parent_receipt']).read_text())
    valid = union(receipt['audio']['valid_intervals'])
    speech = union(receipt['audio']['speech_intervals'])
    pauses = [[stop, start] for (_, stop), (start, _) in zip(speech, speech[1:])
              if start-stop >= .2-1e-7 and duration(intersect([[stop,start]], valid)) >= start-stop-1e-6]
    for row in source_rows:
        if row['source_sha256'] != record['source_sha256']:
            continue
        name = 'research_speech.silent_pause_count'
        if row['qualification'][name]:
            expected = sum(row['start'] <= a < row['end'] for a,b in pauses)
            assert row['features'][name] == expected
            pause_checks += 1

STATUS = {
 'FE01': ('partial_proxy', '相对凝视离开/回返可提取；真实目标凝视不可用', '无已验证的屏幕/对象目标坐标和凝视校准；相对角度不等于离开材料或对方。'),
 'FE02': ('partial_proxy', '头部姿态与模型凝视分别提取', '无验证过的共同坐标转换，不能把两个角度相减称为眼在头内的运动。'),
 'FE03': ('partial_proxy', '相对凝视与VAD语音的重叠和时差', 'VAD不是说话者身份、倾听、规划或轮次的独立标签；事件时差仅在边界可见时计算。'),
 'FE04': ('conditional', '已观测的起声/词语与自动匹配提示之间的时差', '自动提示边界未经独立核验；实质回答起点缺语义参考，不能称为真实规划时间。'),
 'FE05': ('measured_descriptor', '有完整语音边界的停顿计数、占比、时长和机会分母', '静默由VAD定义；句法位置来自ASR标点候选，未区分呼吸和语调功能。'),
 'FE06': ('implemented_but_constant_draft', '已实现ASR填充词类型/时长/前后静默；本批识别计数全0', 'Whisper可能省略填充词；全0不是实际无填充词的证据。当前常数列不进入ML矩阵。'),
 'FE07': ('partial_draft', '重复、重启、修复词和长词/稳定发声候选已实现', '重复不等于修复，普通长词也可触发延长候选；缺逐音素/修复参考，不能称为已确认犹豫。'),
 'FE08': ('partial_draft', '带邻近词与时序的暂定/条件等措辞候选', '词汇命中不等于交互立场；无法确定自言自语、引述或修辞功能。'),
 'FE09': ('conditional_proxy', '相对局部运动基线的头部/上身保持与释放', '头部保持覆盖较高；肩部/手部受裁切，完整身体配置多数窗口不可评估。'),
 'FE10': ('conditional_proxy', '可见手的二维近脸/近下巴候选', '手部视野有限；投影靠近不能确认触碰或承重，确认自触字段保持缺失。'),
 'FE11': ('blocked_capture', '当前录像不能可靠提取真实阅读/书写/打字活动', '没有可独立确认的材料/屏幕/手部动作轨迹；任务名、物体框和低头不能作为直接活动证据。'),
 'FE12': ('blocked_capture', '当前不能提取材料活动与谈话的真实重叠/暂停/恢复', '缺FE11的直接活动事件；保留VAD/图像覆盖及任务上下文，但不伪造材料活动。'),
 'FE13': ('blocked_capture', '词/行级注视和首遍/后续停留不可用', '缺文本版面/AOI、显示或滚动时钟、校准和足够精度的凝视映射。'),
 'FE14': ('blocked_capture', '真实跳读、回视、换行和扫描顺序不可用', '没有文本注册眼动；5Hz泛化模型凝视不能替代阅读眼动序列。'),
 'FE15': ('blocked_capture', '词汇属性与凝视耦合、纠正回视不可用', '缺词级凝视配对和足够的有效词级观测；不能从几秒泛化凝视估计此参数。'),
 'FE16': ('conditional_candidate', '完整可见眨眼/持续闭眼候选及有效眼部暴露分母', '眼镜/头部旋转和缺帧会降低可评估率；规则候选未经独立事件准确率验证。'),
 'FE17': ('blocked_capture', '瞳孔反应不可用', '现有轨迹没有验证过的瞳孔直径、亮度/距离控制及预定义基线；虹膜点不等于瞳孔测量。'),
 'FE18': ('conditional_descriptor', '有声机会内的F0、强度、词时长和速率', '无声窗口F0缺失合理；RMS为dBFS而非校准响度；个体归一化和缺失填补须在训练折内完成。'),
}
statuses=[]
for family in framework:
    identifier=family['feature_id']
    status, available, limitation=STATUS[identifier]
    fields=[r for r in coverage if r['family']==identifier]
    statuses.append({'family_id':identifier,'family_name':family['feature_family'],'current_status':status,
      'implemented_current_measurement':available,'limitation_or_blocker':limitation,
      'schema_fields':len(fields),'fields_observed_in_interview':sum(int(x['observed_windows'])>0 for x in fields),
      'nonconstant_fields_in_ml_all_measured':sum(name in json.loads((OUT/'ml/conditional_feature_sets.json').read_text())['all_measured'] for name in [x['feature'] for x in fields]),
      'high_coverage_core_fields':sum(x['feature'] in core_names for x in fields),
      'window_coverage_file':'coverage_interview.csv','paper_ids':family['supporting_paper_ids']})
write_csv(OUT/'FEATURE-STATUS.csv',statuses)
write_json(OUT/'FEATURE-STATUS.json',statuses)
source_qa=ROOT/'.local-data/extraction-audit/literature-features-2026-12-07/source-verification/source_verification.json'
verification=json.loads(source_qa.read_text())
assert verification['recording_count']==run['counts']['clips']
assert all(x['source_hash_match'] for x in verification['recordings'])
decoded=sum(sum(x['status']=='decoded' for x in r['fresh_source_frame_qa']['frames']) for r in verification['recordings'])
audit={'status':'passed','scope':'Actual-recording source binding, time joins, prerequisites, numeric export integrity and arithmetic replay; not independent event-accuracy or ML-generalization validation.',
 'code_fingerprint':run['code_fingerprint'],'source_recording_hashes_verified':verification['recording_count'],
 'fresh_source_representative_frames_decoded':decoded,'fresh_source_frame_requests':45,
 'frame_seek_limit':'Six near-container-end requests miss the last video PTS; start/midpoint frames decode. Original full-decode receipts remain retained. This is not a missing recording.',
 'source_verification_receipt':str(source_qa),'source_verification_sha256':sha(source_qa),
 'pause_count_windows_independently_replayed':pause_checks,'duplicate_source_windows':0,
 'all_selected_windows_preserved':True,'qualified_numeric_invariants_pass':True,
 'core_features':len(core_names),'interview_windows':len(core),'joint_complete_windows':len(complete),
 'joint_complete_fraction':len(complete)/len(core),'all_window_coverage_threshold':.9,
 'nonempty_qualifying_fields_all_computations_complete':all(not x['qualifying_completion_fraction'] or float(x['qualifying_completion_fraction'])==1 for x in coverage),
 'empty_qualifying_denominator_policy':'NA; never counted as a successful feature',
 'family_status_counts':dict(__import__('collections').Counter(x['current_status'] for x in statuses))}
write_json(OUT/'VALIDATION.json',audit)

lines=[
 '# 真实录像特征提取结果 — 2026年12月7日',
 '',
 f"已完成本地{run['counts']['clips']}段录像的文献框架特征提取。182个完整源时间五秒窗口；原162个分析窗口全部保留，其中正式访谈144个窗口，参与者1人。",
 '',
 '## 立即用于ML',
 '',
 '- `ml/X_core_complete.csv`：133行 × 18列，全部有实际数值；占144个正式访谈窗口的92.36%。',
 '- `ml/rows_core_complete.csv`：与上述矩阵逐行对应的原row_id、参与者、题目、录像哈希和时间；这些均不在X内。',
 '- `ml/X_core.csv`：144行 × 18列，保留全部正式访谈窗口和原始缺失；不提前填补或归一化。',
 '- `ml/X_all_measured.csv`：144行 × 51列，包含有实际变化的条件性测量；配套`qualification_all_measured.csv`区分未满足测量机会与实际观测。',
 '- `ml/X_speech_voiced.csv`：60个满足有声/F0机会的窗口 × 8个声学/时长字段；行对应见`rows_speech_voiced.csv`。',
 '- `ml/participant_reports_separate.jsonl.gz`：原参与者回溯报告，与X分开；不是独立公开行为标签。',
 '',
 '18个数值列不是18类全部实现。框架中12类有部分/条件性测量；FE11–15和FE17缺关键采集前提。79是输出schema字段数，包含缺失占位，不能宣传为79个可用特征。正式访谈中62列至少有一个观测值，51列为有变化的测量字段。',
 '',
 '## Gaze独立报告，跨模态协调另列',
 '',
 '报告按Head posture、Body posture、Gaze、Eye closure/blinking、Speech intermittency、Repetition/repair candidates、Lexical cues和Prosody组织；Gaze–speech coordination作为额外的跨模态特征组。身体/手部相关测量须同时报告其较低的可评估率。',
 '',
 '独立Gaze有7个已实现的测量：水平凝视角、垂直凝视角、角度变化速度、相对偏移次数、相对偏移时间占比、相对回返次数、完整偏移平均时长。前6个进入高覆盖核心矩阵；时长只在有完整偏移事件时计算。这些测量覆盖有效凝视轨迹，不以“正在说话/没有说话”作为定义。',
 '',
 '另有4个Gaze–speech coordination测量：语音期间的偏移占比、非语音期间的偏移占比、偏移起点至下次起声的时差、回返至下次起声的时差。核心矩阵保留其中的非语音偏移占比；其他指标按语音/事件机会条件提供。因此核心18列中有6个独立Gaze字段和1个Gaze–speech字段，而不是只有1个凝视指标。',
 '',
 '所有当前Gaze均为未校准、约5Hz的模型角度描述，不能改称词级fixation、saccade或已确认的屏幕/材料目标。',
 '',
 '## Future possible extension: pupil response',
 '',
 '瞳孔反应作为未来可行扩展报告，不列为本批已提取特征。未来采集可加入经验证的瞳孔测量或专用眼动仪，并记录/控制亮度、观看距离和凝视几何；采用预定义的事件前基线、眨眼/伪影剔除，计算基线校正的持续性（tonic）和事件相关（phasic）瞳孔指标，再检验其相对于姿态、凝视、语音和词汇特征的增量价值。瞳孔反应受光照、近反应和唤醒等多因素影响，不直接等于思考或规划。证据依据：Mathôt (2018), https://doi.org/10.5334/joc.18 。',
 '',
 'Suggested future-work wording: “Future recordings could incorporate validated pupillometry to examine whether baseline-corrected tonic and phasic pupil responses add predictive value beyond the current posture, gaze, speech and lexical measurements. This extension would require recorded or controlled luminance and viewing distance, validated gaze geometry, predefined baselines, and blink/artifact handling. Pupil responses would be treated as nonspecific physiological covariates rather than direct indicators of thinking or planning.”',
 '',
 '## 当前高覆盖的18个实际数值列',
 '',
]
for name in core_names:
    definition=dictionary['feature_definitions'][name]
    lines.append(f"- `{name}` ({dictionary['feature_families'][name]}): {definition['definition']}")
lines += [
 '', '## 可用性与验证边界', '',
 '逐类结论见`FEATURE-STATUS.csv`，逐字段的全窗口分母、qualifying分母、完成率、常数情况和缺失原因见`coverage_interview.csv`。非空qualifying分母下全部计算有数值；分母为0的项目是NA。90%门槛用于全部144个访谈窗口的列覆盖与共同完整行覆盖，不通过删掉失败窗口来提高比例。',
 '',
 '填充词/修复/重启的ASR候选计数本批为常数0，已实现的规则不代表实际没有这些行为，常数列未进入当前ML矩阵。长词/稳定发声只是延长候选；二维近脸只是投影候选；凝视为相对模型角度，均不能改称已确认的心理或交互状态。',
 '',
 '验证包括：全部15段原录像重新读取和SHA256核验、原始提取seal与元数据绑定、精确时间连接、数值/资格/缺失一致性、182个窗口停顿计数的独立算术重算。重新请求45张原视频代表帧，39张解码成功，6次末尾请求超出最后视频PTS；原录像完整解码记录保留。测试结果另见交付包内测试记录。提取完成率不是检测准确率。',
 '',
 '本数据仅1名参与者；未生成虚假的跨人ML成绩或内部思考标签。X中的列按当前开发数据缺失与常数情况筛选；正式评估须在训练折内重做列选择、填补和归一化，并按人/任务隔离。`labeled_rows_template.jsonl.gz`中未知目标保留null，现有固定学习器已支持显式选择新的研究特征。',
 '', '## 复现', '',
 '```sh',
 'bash scripts/extract-research-features.sh .local-data/results/397_MMLA .local-data/results/literature-features-new-run',
 '.local-data/ml-env/bin/python -m pytest analysis/tests -q',
 '```',
 '',
 '新录像仍可用`extract`/`run --profile full`；完整管线已默认调用新提取层并保留全源事件。旧录像升级命令复用验证过的模型轨迹，不重复神经推理，不改写原录像或旧结果。',
 '',
 '```sh',
 '# 仅在标签已实际提供后使用；未知标签模板不会被当作阴性训练。',
 '.local-data/ml-env/bin/python -m pilot_features train LABELED_ROWS.jsonl.gz --features-file .local-data/results/literature-features-2026-12-07/ml/feature_selection.json --out NEW_MODEL_FOLDER',
 '```',
 '',
 '交付ZIP包含本次特征结果、字典、状态、审计和可复现代码；不包含原录像、模型权重或原始人脸轨迹。所有推理/处理均在本地完成。',
]
(OUT/'README.md').write_text('\n'.join(lines)+'\n')

package=OUT/'ML-READY-RESULTS.zip'
selected=[p for p in OUT.iterdir() if p.is_file() and p.suffix in {'.csv','.json','.gz','.md'} and p.name!='progress.json']
selected += list((OUT/'ml').glob('*'))
selected += [source_qa]
code=list((ROOT/'analysis/pilot_features').glob('*.py')) + list((ROOT/'analysis/tests').glob('test_research*.py'))
code += [ROOT/'scripts/extract-research-features.sh', Path(__file__).resolve(), ROOT/'analysis/pyproject.toml', ROOT/'analysis/requirements-lock-macos-arm64.txt']
with zipfile.ZipFile(package,'w',zipfile.ZIP_DEFLATED) as archive:
    for path in sorted(selected):
        name=path.relative_to(OUT) if path.is_relative_to(OUT) else Path('validation/source_verification.json')
        archive.write(path,str(name))
    for path in code:
        archive.write(path,'implementation/'+str(path.relative_to(ROOT)))
    test_log=OUT/'tests.txt'
    if test_log.exists():archive.write(test_log,'tests.txt')
    archive.writestr('MANIFEST.json',json.dumps({'output_files':[{'path':str(p.relative_to(OUT)),'sha256':sha(p)} for p in selected if p.is_relative_to(OUT)],
                      'implementation_files':[{'path':str(p.relative_to(ROOT)),'sha256':sha(p)} for p in code]},indent=2))
with zipfile.ZipFile(package) as archive:assert archive.testzip() is None
print(json.dumps({'status':'passed','package':str(package),'bytes':package.stat().st_size,'sha256':sha(package),'validation':audit},ensure_ascii=False,indent=2))
