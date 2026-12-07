"""Display-only unit conversions; original estimates and tests stay intact."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from .direct_feature_report import LABELS

MS_FIELDS = {"aligned_word_duration_median_s", "filled_pause_duration_median_s",
             "filled_pause_following_silence_median_s", "filled_pause_preceding_silence_median_s",
             "repair_resumption_gap_median_s", "prolongation_acoustic_candidate_duration_median_s",
             "blink_duration_mean_s"}
PRIORITIES = {
    "research_speech.conditional_phrase_candidate_count": "探索候选，未确认",
    "research_visual.model_gaze_pitch_mean_deg": "探索候选，未确认",
    "research_speech.immediate_repetition_count": "稀少事件线索，未确认",
}


def display_policy(feature, unit):
    suffix = feature.split(".")[-1]
    if unit in {"count", "events"}:
        return "折算次/10分钟", 120.
    if unit == "fraction":
        return "%可观察机会", 100.
    if unit in {"s", "seconds"}:
        return ("毫秒", 1000.) if suffix in MS_FIELDS else ("秒", 1.)
    if unit == "count/100 tokens":
        return "次/1000个ASR词", 10.
    if unit == "count/100 boundaries":
        return "次/100个ASR句界", 1.
    if unit == "count/min":
        return "次/有效分钟", 1.
    if unit == "events/valid minute":
        return "次/有效分钟", 1.
    if unit == "candidates/min":
        return "候选次/分钟", 1.
    if unit == "Hz":
        return "赫兹Hz", 1.
    if unit == "semitones":
        return "半音", 1.
    if unit == "semitones/s":
        return "半音/秒", 1.
    if unit == "dBFS":
        return ("分贝差dB", 1.) if suffix.endswith("range") else ("数字电平dBFS", 1.)
    if unit == "tokens/s":
        return "ASR词/语音秒", 1.
    if unit == "degrees":
        return "度°", 1.
    if unit == "degrees/second":
        return "度/秒", 1.
    if unit == "unavailable":
        return "无可用测量", 1.
    raise ValueError((feature, unit))


def fmt(value, *, signed=False):
    if value is None or value == "":
        return "—"
    x = float(value)
    if x == 0:
        return "0"
    if abs(x) < .1:
        return f"{x:+.3g}" if signed else f"{x:.3g}"
    if abs(x) >= 100:
        return f"{x:+.1f}" if signed else f"{x:.1f}"
    return f"{x:+.2f}" if signed else f"{x:.2f}"


def build(source, output):
    output.mkdir(parents=True, exist_ok=True)
    with (source/"feature_associations.csv").open(encoding="utf-8-sig") as f:
        original = list(csv.DictReader(f))
    reasons = json.loads((source/"unavailable_feature_reasons.json").read_text())
    rows = []
    for index, r in enumerate(original, 1):
        field = r["feature"]; suffix = field.split(".")[-1]
        assert suffix in LABELS, field
        unit, factor = display_policy(field, r["unit"])
        a = float(r["assisted_mean"])*factor if r.get("assisted_mean") else None
        u = float(r["unassisted_mean"])*factor if r.get("unassisted_mean") else None
        n = f"{r['n_assisted']}/{r['n_unassisted']}"
        if r["status"] == "unavailable_no_qualified_measurements":
            evidence, support = "无测值，不能评价", "无合格测量"
        elif r["status"] == "quality_only_not_behavior":
            evidence, support = "质量项，不作行为判别", "7人有值"
        elif r["prediction_status"] != "complete_lopo":
            evidence, support = "人数不全，预测待评", f"仅A/U={n}人；{r['observed_windows']}窗"
        else:
            evidence, support = PRIORITIES.get(field, "当前未见预测证据"), "7人有值"
        exact = float(r["exact_p"]) if r.get("exact_p") else None
        name = {"filled_pause_per_100_tokens": "填充词候选频率",
                "epistemic_phrases_per_100_tokens": "四类词汇表达候选频率",
                "repetition_per_100_tokens": "单词与短语重复候选频率"}.get(suffix, LABELS[suffix])
        rows.append(dict(number=index, field=field, feature=name, readable_unit=unit,
                         scale_factor=factor, assisted_display=fmt(a), unassisted_display=fmt(u),
                         assisted_value=a, unassisted_value=u, difference_value=(a-u if a is not None and u is not None else None),
                         evidence=evidence, support=support, assisted_n=int(r["n_assisted"]), unassisted_n=int(r["n_unassisted"]),
                         qualified_windows=int(r["observed_windows"]), possible_windows=int(r["eligible_windows"]),
                         window_opportunity_coverage=float(r["window_coverage"]),
                         per_person_min_opportunity_coverage=float(r["participant_min_coverage"]),
                         original_unit=r["unit"], original_assisted_mean=r.get("assisted_mean"),
                         original_unassisted_mean=r.get("unassisted_mean"), exact_association_p=exact,
                         bh_q=r.get("bh_q"), by_q=r.get("by_q"),
                         correct_people=(f"{round(float(r['lopo_accuracy'])*7)}/7" if r.get("lopo_accuracy") else "—"),
                         lopo_auc=r.get("lopo_auc"), lopo_brier=r.get("lopo_brier"),
                         definition=r["definition"], qualifying_rule=r["qualifying_rule"],
                         unavailable_reasons=json.dumps(reasons.get(field, {}), ensure_ascii=False)))
    with (output/"all_features_readable.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    (output/"all_features_readable.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False, allow_nan=False))
    lines = ["# 全部特征：直观单位及assistance分组比较", "",
             "7名参与者（3名assisted、4名unassisted）的探索性结果。每段先汇总，再给每个人等录像权重，最后组内等参与者平均。差异是这批人的实测描述，尚不能确认可复现、泛化或由assistance引起。", "",
             "已确认具备assistance区分能力：0项；探索候选2项、稀少事件线索1项；其余47项完整单特征分析当前未见可靠预测证据；14项缺少完整7人支持；13项无合格测量；2项仅为质量指标。这是后续验证优先级，不是有效/无效的统计二分。所有63项原始组差检验经BH/BY校正均q=1。", "",
             "单位说明：", "",
             "- 折算次/10分钟：原来‘平均每5秒窗口的候选次数’乘120，仅是合格5秒窗口的等效计数，不是实际连续10分钟累计；没有将缺失补0。",
             "- %可观察机会：在该项能够观察/有机会测量的时段中所占百分比；不一定是整段视频的百分比。手势、姿态和条件事件尤其如此。",
             "- 秒/毫秒：1秒=1000毫秒；事件时长只在完整事件可见时统计。单词/填充词时间是ASR对齐时间。",
             "- 半音：12半音为1八度。负的半音/秒表示音高下降。音高Hz是每秒振动次数，不能排除个体/生理差异。",
             "- 数字电平dBFS：相对录音设备数字满刻度的电平，负数正常、越负越低；不是实际声压。‘分贝差dB’则是电平变化范围。",
             "- 角度正负：工具定义参考方向的两侧，不表示好坏或AI使用，也不能直接定位屏幕目标。视线速度为5Hz粗粒度模型角速度，不是眼跳指标。",
             "- —是缺测；0仅表示合格数据中未检出该候选，不证明真实行为不存在。A/U人数为实际有值的assisted/unassisted人数。所有自动事件与词汇均为候选测量。", "",
             "| # | 特征 | 直观单位 | Assisted | Unassisted | 当前证据 | 人员支持 |",
             "|---:|---|---|---:|---:|---|---|"]
    for r in rows:
        lines.append(f"| {r['number']} | {r['feature']} | {r['readable_unit']} | {r['assisted_display']} | {r['unassisted_display']} | {r['evidence']} | {r['support']} |")
    lines += ["", "未见预测证据不等于已证明无用。单项弱也不排除特征组合或时序信息有用。14项人员不全的测量只能描述有观测的人，其组均值不代表完整3人与4人比较。", "",
              "13项缺测的原因：材料活动4项缺独立活动参考；首次发声/首词/启发式内容词延迟3项没有完整边界机会；自我定向言语和实质回答起点缺独立功能/语义参考；实际触碰缺接触证据；眼相对头部角缺验证坐标变换；瞳孔缺校准直径/光照/基线；目标视线撤离缺目标映射。", "",
              "## 另做的说话量归一化检查（不替换原始79项）", "",
              "| 特征 | 直观单位 | Assisted | Unassisted | 解释 |",
              "|---|---|---:|---:|---|",
              "| 条件表达候选 | 次/1000个ASR词 | 9.09 | 6.14 | 包含if、unless、assuming that、provided that；事后归一化趋势 |",
              "| 紧邻词重复候选 | 次/10000个ASR词 | 1.60 | 5.70 | 候选总共只有7次；事后归一化趋势 |", "",
              "两个补充版本是看过原始结果后选择的。连同原63项一起作65项敏感性校正后仍无通过项目，不能用条件表达未校正p=.0286宣称已确认。", "",
              "## 小样本下如何判断", "",
              "1. 先看是否只是组均值不同，再看每个人是否重叠、是否由一两个人拉开、改变录像汇总和提示区处理后是否同向。当前均有逐人值及敏感性记录。",
              "2. 在参与者层面重新分配3个assisted和4个unassisted标签，完整7人只有35种分法。组差检验比较实际差异在这些分法中有多极端，之后还需考虑同时检查了许多特征。",
              "3. 用整个人留出，检查从未参与该折训练的人的预测。不能把同一个人的窗口随机分给训练与测试，也不能在全体人上选最好特征再把同批留人分数当独立确认。",
              "4. 即使差异可重复，也可能反映相机、麦克风、语言和个体差异。需要更多新参与者，最好有可验证的随机分组或同人不同条件的数据，才有机会区分这些解释。",
              "当前无法把‘真实信号被小样本掩盖’与‘小样本产生偶然大差异’逐项判清。最佳单项6/7在同时搜索50项之后并不罕见：35种标签分配中29种也能找到至少同样好的结果。", "",
              "## 是否应直接预测assistance", "",
              "直接路径有合理动机：避免当前较弱mode预测造成信息损失，并使原始测量与assistance分组的关联可解释。两阶段也可能通过有意义的压缩减少噪声；仅凭mode识别弱不能推导直接路径必胜。", "",
              "本轮另固定原18项、同样1487窗口和83段可成窗录像、相同7人及C=1，按人留出，比较直接特征汇总与原始person-level两阶段模型。selected1410窗口版本只作敏感性。直接模型未按本表组差选特征，实际结果见direct_vs_two_stage/；比较两套固定pipeline，不是对所有direct/两阶段设计的优劣证明。", "",
              "原始可审计结果、参与者值、逐折预测与检验来源：", "",
              f"- `{source.resolve()}`", "",
              "方法参考：[有限样本验证研究](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0224365)、[模型选择与验证偏差](https://www.jmlr.org/papers/v11/cawley10a.html)。", ""]
    (output/"README-ZH.md").write_text("\n".join(lines))
    metadata = dict(source=str(source.resolve()), source_csv_sha256=hashlib.sha256((source/"feature_associations.csv").read_bytes()).hexdigest(),
                    display_code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), rows=len(rows),
                    evidence_counts=dict(Counter(r["evidence"] for r in rows)), positive_linear_unit_conversion_only=True,
                    data_and_models_refit_for_unit_conversion=False)
    (output/"display_policy.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False))
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(build(args.source, args.output), ensure_ascii=False, indent=2))
