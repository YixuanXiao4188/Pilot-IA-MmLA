"""Package the actually fitted temporal baseline and its explicit support limits."""
from pathlib import Path
import csv
import json
import math
import sys
import zipfile

from pilot_features.common import code_fingerprint, read_jsonl, sha256

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT / '.local-data/models/two-stage-2026-12-07'
run = json.loads((OUT / 'run.json').read_text())
evaluation = json.loads((OUT / 'stage1/evaluation.json').read_text())
model = json.loads((OUT / 'stage1/model.json').read_text())
assert run['code_fingerprint'] == code_fingerprint(), 'Model code changed after fitting'
predictions = list(read_jsonl(OUT / 'stage1/oof_probabilities.jsonl.gz'))
sequences = list(read_jsonl(OUT / 'recording_probability_sequences.jsonl.gz'))
assert len(predictions) == run['counts']['interview_windows']
assert sum(len(recording['windows']) for recording in sequences) == len(predictions)
assert len({(p['source_sha256'],p['start'],p['end']) for p in predictions}) == len(predictions)
folds = {fold['fold']: fold for fold in evaluation['folds']}
for row in predictions:
    fold = folds[row['fold']]
    assert row['source_sha256'] not in fold['training_recordings']
    assert row['source_sha256'] in fold['held_out_recordings']
    assert set(row['probabilities']) == set(model['labels'])
    assert all(value is None or math.isfinite(value) and 0 <= value <= 1 for value in row['probabilities'].values())
    for label, entry in model['models'].items():
        if entry['status'] != 'supported':
            assert row['probabilities'][label] is None
stage2 = json.loads((OUT / 'stage2_result.json').read_text())
if not run['stage2']['trained']:
    assert stage2['model'] is None and not stage2['probabilities'] and not stage2['held_out_predictions']

metrics=[]
support=run['label_preparation']['support']
for label, report in evaluation['metrics'].items():
    fitted=report.get('model') or {}
    prior=report.get('training_prior_baseline') or {}
    secondary=fitted.get('secondary_threshold_0_5') or {}
    prior_secondary=prior.get('secondary_threshold_0_5') or {}
    metrics.append({'label_id':label,'label_text':support[label]['label_text'],
        'model_status':model['models'][label]['status'],'oof_status':report['status'],
        'reason':report['reason'],'report_events':support[label]['report_events'],
        'positive_recordings':model['models'][label]['support']['positive_recording_count'],
        'eligible_windows':report['eligible_rows'],'predicted_eligible_windows':report['predicted_rows'],
        'model_expected_brier':fitted.get('expected_brier'),'prior_expected_brier':prior.get('expected_brier'),
        'model_soft_cross_entropy':fitted.get('soft_cross_entropy'),'prior_soft_cross_entropy':prior.get('soft_cross_entropy'),
        'secondary_f1_at_half':secondary.get('f1'),'secondary_balanced_accuracy_at_half':secondary.get('balanced_accuracy'),
        'prior_f1_at_half':prior_secondary.get('f1'),'prior_balanced_accuracy_at_half':prior_secondary.get('balanced_accuracy'),
        'probability_calibrated':False,'scope':evaluation['evaluation_scope']})
with (OUT/'stage1/metrics.csv').open('w',newline='',encoding='utf-8') as stream:
    writer=csv.DictWriter(stream,fieldnames=list(metrics[0]));writer.writeheader();writer.writerows(metrics)

tail_seconds=sum(b-a for recording in sequences for a,b in recording['unmodeled_source_intervals'])
lines=[
 '# 两阶段机器学习基线 — 2026年12月7日', '',
 '已实际完成第一阶段训练、整段录像留出预测和概率序列导出。第二阶段的序列统计、分类、嵌套交叉验证和泄漏检查已实现；当前仅一名unassisted参与者，因此未拟合assistance模型，也没有生成assistance概率或性能成绩。', '',
 '## 模型与目标', '',
 '视频 → 五秒窗口测量 → 各mode的独立sigmoid概率 → 整段录像概率序列 → 视频/参与者级assistance-condition分类。', '',
 '第一阶段使用18个先前开发数据审计所选的数值测量，固定C=1的L2软标签logistic回归。每个标签分别拟合，每段录像的有效训练权重总和为1；缺失填补、缩放和常数列禁用均只根据训练折。未作超参数搜索。实现使用NumPy/SciPy，不依赖scikit-learn。', '',
 '标签为参与者的回溯报告。每个窗口内，标签目标=该标签的非不确定报告覆盖秒数/所有实质报告覆盖秒数；多个标签可重叠，因此概率不强制相加为1。至少80%的窗口时间须有实质报告，否则不参与标签评分。未标注/仅不确定时间不作阴性。这里预测的是报告标签占比，不是内部思考真值。', '',
 f"当前数据：{run['counts']['interview_recordings']}段正式访谈、{run['counts']['interview_windows']}个完整五秒窗口，其中134个有足够标注用于评分；30个保留预测但不用于标签评分。全部182个源窗口另有最终模型描述性推断文件。六个固定标签中，三类有可拟合支持；wording仅一个阳性录像，following和mixed没有阳性报告，故概率保留null。", '',
 '## 第一阶段实际留出结果', '',
 '以下均为同一参与者的leave-recording-out探索性结果，不能称为跨人泛化。134个有足够标注的窗口均有三个支持标签的留出预测。Expected Brier与cross-entropy越低越好；baseline为每折训练录像的报告先验。', '',
 '| Label | Model Brier | Prior Brier | Model cross-entropy | Prior cross-entropy | Model F1@0.5 | Prior F1@0.5 |',
 '|---|---:|---:|---:|---:|---:|---:|',
]
for row in metrics:
    if row['model_expected_brier'] is not None:
        lines.append(f"| {row['label_id']} | {row['model_expected_brier']:.4f} | {row['prior_expected_brier']:.4f} | {row['model_soft_cross_entropy']:.4f} | {row['prior_soft_cross_entropy']:.4f} | {row['secondary_f1_at_half']:.3f} | {row['prior_f1_at_half']:.3f} |")
lines += [
 '',
 'Working-out在两项概率误差上优于先验，但其F1为0.637，低于先验基线的0.700；taking-in的Brier较好但cross-entropy较差；remembering两项均未优于先验，且0.5阈值F1为0。当前结果支持继续迭代，不支持宣称第一阶段已可靠识别所有mode。F1的参考定义为报告占比>=0.5，不能与单独验证的行为检测准确率混用。', '',
 '## 输出文件', '',
 '- `stage1/model.json`：实际拟合的三类模型及另外三类的支持不足记录，可直接加载预测。',
 '- `stage1/oof_probabilities.csv` / `.jsonl.gz`：164个窗口的留出概率、标签状态、录像哈希及源时间。',
 '- `recording_probability_sequences.jsonl.gz`：12段访谈的完整五秒窗口序列，含每个生成模型的训练组和留出组证明。',
 '- `stage1/final_model_probabilities.jsonl.gz`：最终模型对全部182个源窗口的描述性推断，带role。它包含训练录像推断，不能当作留出成绩或第二阶段训练输入。',
 '- `stage1/metrics.csv` / `evaluation.json`：模型与先验比较、完整折信息和不支持标签；不会丢掉失败折来提高成绩。',
 '- `recording_sequence_features.csv`：156个候选概率序列描述符，涵盖均值、波动、相邻变化、阈值停留、共激活和有序滞后乘积；不是156个独立预测因子，也不是互斥状态的转移概率。',
 '- `stage2_result.json`：当前`insufficient_classes_and_people`，模型和概率为空。第二阶段初始固定输入为每个mode的概率均值、标准差和相邻绝对变化均值，共18个预声明字段。',
 '- `mode-sequence-example.png`：最长录像的真实留出概率与参与者报告对照，未按准确率挑选。', '',
 f'每段末尾不足五秒的片段显式标记为未建模；12段访谈合计{tail_seconds:.2f}秒，没有为这些尾段伪造概率。', '',
 '## 第二阶段与验证', '',
 '当前12段访谈来自同一名unassisted参与者，不等于12名独立阴性。第二阶段目标必须区分已记录的assistance分组与经过验证的实际使用：现有数据只有前者。不能从一个类别训练二分类器。', '',
 '新的两组参与者到位后，程序可按人进行嵌套验证：外层测试参与者从所有第一阶段模型中排除；外层训练录像的mode序列由内层按人留出生成；外层测试录像由只见过外层训练人的mode模型预测。第二阶段只使用这些概率序列，拒绝普通全数据拟合概率或仅按录像留出的同人概率作为跨人训练证明。', '',
 '后续比较应包括：原始窗口特征聚合基线、mode概率序列基线、两者融合。两阶段结构提供可解释的中间表示，但可能丢失assistance相关信息并传播第一阶段错误；不能预设它必然优于直接分类。当前没有数据条件完成这些第二阶段比较。', '',
 '概率尚未经独立校准，不能把0.8直接解释为80%实际正确。先前特征可用性筛选已使用此开发参与者；该数据不能被重新包装为从未见过的独立测试集。新增多参与者数据应冻结测量定义，并在训练折内完成任何数据驱动列选择和校准。', '',
 '## 复现与推断', '',
 '```sh',
 '.local-data/ml-env/bin/python -m pilot_features train-two-stage .local-data/results/literature-features-2026-12-07 --out NEW_MODEL_RUN',
 '.local-data/ml-env/bin/python -m pilot_features predict-modes MODEL.json EXTRACTED_RESEARCH_WINDOWS.jsonl.gz --out NEW_PROBABILITIES.jsonl.gz',
 '.local-data/ml-env/bin/python -m pytest analysis/tests -q',
 '```', '',
 '## Methods draft', '',
 'We fitted independent L2-regularized logistic models to participant-reported activity occupancy in nonoverlapping five-second windows. Targets retained concurrent labels and were masked when substantive annotation covered less than 80% of a window. Preprocessing was fitted within each training fold, and recordings received equal total weight. On the available single-participant development collection, evaluation held out complete recordings; it did not estimate generalization to new participants. Unsupported label models abstained. We retained marginal probability trajectories rather than converting them to mutually exclusive hard labels. Sequence-level assistance classification was implemented but not fitted because the available cohort contained only one unassisted participant.', '',
 '## Method references', '',
 '- Independent multilabel marginal probabilities: https://scikit-learn.org/stable/modules/generated/sklearn.multiclass.OneVsRestClassifier.html',
 '- Cross-fitted inputs for a second-stage estimator: https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.StackingClassifier.html',
 '- Calibration and the distinction between scores and validated probabilities: https://scikit-learn.org/stable/modules/calibration.html',
 '',
 'These references motivate the modeling conventions; this implementation is custom NumPy/SciPy fractional-target logistic regression, not a claim of using those scikit-learn estimators.',
]
(OUT/'README.md').write_text('\n'.join(lines)+'\n')
validation={'status':'passed','code_fingerprint':run['code_fingerprint'],'oof_rows':len(predictions),
 'all_recording_source_hashes_held_out':True,'probability_range_checked':True,'six_channel_schema_preserved':True,
 'unsupported_probability_is_null':True,'sequence_windows_match_oof_rows':True,
 'stage2_without_classes_has_no_model_or_probability':True,
 'scope':'Structural and provenance consistency, not independent psychological or population validation.'}
(OUT/'VALIDATION.json').write_text(json.dumps(validation,indent=2)+'\n')
package=OUT/'TWO-STAGE-ML-RESULTS.zip'
artifacts=[p for p in OUT.rglob('*') if p.is_file() and p != package and p.suffix.lower() in {'.json','.gz','.csv','.md','.png','.txt'}]
code=list((ROOT/'analysis/pilot_features').glob('*.py'))
tests=list((ROOT/'analysis/tests').glob('test_temporal*.py')) + [ROOT/'analysis/tests/test_assistance_sequence.py',ROOT/'analysis/tests/test_two_stage.py']
supplement=[Path(__file__).resolve(),ROOT/'analysis/pyproject.toml',ROOT/'analysis/requirements-lock-macos-arm64.txt']
with zipfile.ZipFile(package,'w',zipfile.ZIP_DEFLATED) as archive:
    for p in artifacts:archive.write(p,str(p.relative_to(OUT)))
    for p in code+tests+supplement:archive.write(p,'implementation/'+str(p.relative_to(ROOT)))
    archive.writestr('MANIFEST.json',json.dumps({'artifacts':[{'path':str(p.relative_to(OUT)),'sha256':sha256(p)} for p in artifacts],
                       'code':[{'path':str(p.relative_to(ROOT)),'sha256':sha256(p)} for p in code+tests+supplement]},indent=2))
with zipfile.ZipFile(package) as archive:assert archive.testzip() is None
print(json.dumps({'status':'passed','package':str(package),'bytes':package.stat().st_size,'sha256':sha256(package)},indent=2))
