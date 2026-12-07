"""Local manuscript-support tables and participant-dot figures for direct analysis."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


LABELS = {
    "head_gaze_joint_valid_seconds": "头部与视线共同有效时长（质量指标）",
    "valid_bilateral_eye_seconds": "双眼状态有效时长（质量指标）",
    "target_gaze_withdrawal_fraction": "已知目标相对视线撤离占比",
    "eye_in_head_yaw_mean_deg": "眼球相对头部偏航角",
    "confirmed_self_touch_seconds": "确认身体接触时长",
    "pupil_baseline_corrected_change": "瞳孔基线校正变化",
    "first_vocalization_from_region_start_s": "区域起点到首次发声延迟",
    "first_recognized_token_from_region_start_s": "区域起点到首个ASR词延迟",
    "heuristic_content_token_from_region_start_s": "区域起点到启发式内容词延迟",
    "matched_prompt_to_vocalization_s": "自动匹配提示末尾到发声延迟",
    "matched_prompt_to_first_token_s": "自动匹配提示末尾到首词延迟",
    "substantive_answer_onset_s": "实质回答起点",
    "self_directed_talk_count": "确认自我定向言语次数",
    "material_activity_fraction": "直接材料活动占比",
    "material_speech_overlap_fraction": "直接材料活动与语音重叠占比",
    "material_speech_suspensions_per_minute": "材料活动间隙语音候选率",
    "material_resumption_after_speech_lag_median_s": "语音后材料活动恢复延迟",
    "conditional_phrase_candidate_count": "条件表达候选次数",
    "immediate_repetition_count": "紧邻词重复次数",
    "phrase_repetition_count": "紧邻短语重复次数",
    "model_gaze_pitch_mean_deg": "相机相对视线俯仰角",
    "model_gaze_yaw_mean_deg": "相机相对视线偏航角",
    "model_gaze_speed_mean_deg_s": "模型视线角度变化速度",
    "head_pitch_mean_deg": "头部俯仰角",
    "head_yaw_mean_deg": "头部偏航角",
    "head_speed_mean_deg_s": "头部角速度",
    "head_relative_hold_fraction": "头部相对低运动占比",
    "upperbody_relative_hold_fraction": "上身相对低运动占比",
    "posture_relative_hold_fraction": "头部及上身共同低运动占比",
    "posture_relative_hold_count": "共同低运动事件次数",
    "posture_relative_release_count": "共同低运动结束次数",
    "relative_gaze_excursion_occupancy": "相对视线偏离占比",
    "relative_gaze_excursion_count": "完整相对视线偏离次数",
    "relative_gaze_return_count": "视线返回初始角度基线次数",
    "relative_gaze_excursion_duration_mean_s": "完整视线偏离事件平均时长",
    "relative_gaze_excursion_during_nonvad_fraction": "非VAD语音时的视线偏离占比",
    "relative_gaze_excursion_during_vad_fraction": "VAD语音时的视线偏离占比",
    "relative_gaze_excursion_to_next_vad_onset_mean_s": "视线偏离到下次语音起点延迟",
    "relative_gaze_return_to_next_vad_onset_mean_s": "视线返回到下次语音起点延迟",
    "silent_pause_count": "内部静音停顿次数",
    "silent_pause_rate_per_valid_minute": "内部静音停顿率",
    "silent_pause_fraction": "内部静音停顿占比",
    "silent_pause_duration_median_s": "有完整停顿窗口的停顿时长中位数",
    "silent_pause_duration_p90_s": "有完整停顿窗口的停顿时长P90",
    "filled_pause_count": "ASR填充词次数",
    "filled_pause_per_100_tokens": "每百ASR词填充词数",
    "filled_pause_duration_median_s": "填充词对齐时长中位数",
    "filled_pause_preceding_silence_median_s": "填充词前静音中位数",
    "filled_pause_following_silence_median_s": "填充词后静音中位数",
    "repetition_per_100_tokens": "每百ASR词重复事件数",
    "restart_candidate_count": "重启表达候选次数",
    "repair_cue_candidate_count": "修正提示词候选次数",
    "repair_resumption_gap_median_s": "修正提示词后恢复间隔",
    "prolongation_acoustic_candidate_count": "声学延长候选次数",
    "prolongation_acoustic_candidate_duration_median_s": "声学延长候选时长",
    "tentative_phrase_candidate_count": "试探表达候选次数",
    "committed_phrase_candidate_count": "承诺表达候选次数",
    "metadiscursive_phrase_candidate_count": "元话语表达候选次数",
    "epistemic_phrases_per_100_tokens": "每百ASR词认知表达候选数",
    "pause_sentence_boundary_candidate_fraction": "ASR句界停顿候选占比",
    "pause_within_sentence_candidate_count": "ASR句内停顿候选次数",
    "pause_per_100_asr_sentence_boundaries": "每百ASR句界停顿数",
    "f0_speech_median_hz": "检测语音内基频中位数",
    "f0_speech_iqr_semitones": "检测语音内基频四分位距",
    "f0_speech_range_semitones": "检测语音内基频范围",
    "f0_contiguous_slope_median_st_per_s": "连续有声段基频斜率中位数",
    "speech_rms_dbfs_median": "检测语音内未校准音量中位数",
    "speech_rms_dbfs_range": "检测语音内未校准音量范围",
    "recognized_tokens_per_speech_second": "每检测语音秒ASR词数",
    "aligned_word_duration_median_s": "ASR单词对齐时长中位数",
    "blink_completed_count": "完整眨眼候选次数",
    "blink_rate_per_valid_minute": "完整眨眼候选率",
    "blink_duration_mean_s": "完整眨眼候选平均时长",
    "bilateral_closed_fraction": "双眼闭合占比",
    "sustained_closure_count": "持续闭眼候选次数",
    "projected_near_face_count": "二维手靠近脸候选次数",
    "projected_near_face_fraction": "二维手靠近脸候选占比",
    "projected_chin_support_count": "二维托腮候选次数",
    "projected_chin_support_fraction": "二维托腮候选占比",
}


def number(value, digits=4):
    return f"{float(value):.{digits}g}" if value not in (None, "") else "—"


def build(directory):
    with (directory/"feature_associations.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    with (directory/"participant_feature_values.csv").open(encoding="utf-8-sig") as f:
        participants = list(csv.DictReader(f))
    run = json.loads((directory/"run.json").read_text())
    tests = [r for r in rows if r["status"] == "tested"]
    names = {r["feature"]: LABELS.get(r["feature"].split(".")[-1], r["feature"].split(".")[-1]) for r in rows}
    statuses = {"tested": "可作探索性组间检验", "descriptive_only": "人数不足，仅描述",
                "unavailable_no_qualified_measurements": "无合格实测值", "quality_only_not_behavior": "质量指标，不作行为预测"}
    records = []
    for r in rows:
        records.append(dict(特征=names[r["feature"]], 字段=r["feature"], 状态=statuses[r["status"]],
                            单位=r["unit"], assisted人数=r["n_assisted"], unassisted人数=r["n_unassisted"],
                            assisted均值=r.get("assisted_mean"), unassisted均值=r.get("unassisted_mean"),
                            差值_assisted减unassisted=r.get("mean_difference"), 合格窗口覆盖=r["window_coverage"],
                            最低个人窗口覆盖=r["participant_min_coverage"], 精确p=r.get("exact_p"),
                            BH校正q=r.get("bh_q"), BY校正q=r.get("by_q"),
                            留人答对人数=(f"{round(float(r['lopo_accuracy'])*7)}/7" if r.get("lopo_accuracy") else "不支持完整7人预测"),
                            留人assisted找出比例=r.get("lopo_assisted_recall"),
                            留人unassisted找出比例=r.get("lopo_unassisted_recall"),
                            留人AUC=r.get("lopo_auc"), 留人Brier=r.get("lopo_brier"),
                            保留全访谈时的组差=r.get("full_interview_mean_difference"),
                            录像中位数汇总时的组差=r.get("recording_median_difference"),
                            共同题目数=r.get("common_observed_questions"),
                            共同题目组差=r.get("common_question_mean_difference")))
    with (directory/"逐项特征结果.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)
    lines = ["# 原始特征直接分析 assistance 分组", "",
             "实际完成：79项逐项清点；64项有实测行为数据，63项有足够组内人数进行探索性比较，50项支持完整7人的单特征留人预测。另13项没有合格实测值、2项仅为质量指标。未经过mode中间层。", "",
             "当前最靠前的组间差异是条件表达候选次数和相机相对模型视线俯仰角；两项原始精确p均为0.0571。63项比较经BH、BY校正后均q=1，没有可宣称已确立的组间差异。紧邻词重复单项模型答对6/7人，但它是50项比较中观察到的结果，且Brier=0.2411，仅略低于无信息p=0.5的0.25；不能将其称为已验证的强检测工具。", "",
             "另外已对全部50个单项模型、35种参与者组别分配重新运行留人训练，共12,250次拟合。35种分组中29种也能从50项里找到至少6/7答对的模型；考虑搜索50项之后，最佳平衡准确率的精确p=29/35=0.8286。单独紧邻词重复的预测平衡准确率p=4/35=0.1143；50项预测比较的BH/BY校正均为1。这个预测检验家庭与63项组均差检验分别报告，未混用p值。完整矩阵、预测和代码在`predictive_permutation/`。", "",
             "## 可用于论文的探索性表述", "",
             "> In this exploratory sample of seven participants, the assigned-assisted group showed more ASR-derived conditional-expression candidates (0.91 vs. 0.61 per 100 recognized tokens) and fewer immediate token-repetition candidates (0.016 vs. 0.057 per 100 tokens). These post hoc descriptive associations did not survive correction across the explored measurements and require replication in an independent sample.", "",
             "这里的assisted是研究者记录的分组，不是独立核实的实际使用行为。词汇指标为ASR候选，不等同于真实推理、流利度或认知状态。相机相对角度的差异也不能解释为看AI、阅读或看特定目标。", "",
             "## 说话量归一化的补充检查", "",
             "原始计数可能仅反映说话多少，因此在查看原始结果后，另外用原生语音机会字段recognized_tokens作分母：每段在同一批合格窗口内汇总候选数/词数×100，然后等录像、等参与者求均值。1316个合格窗口含13117个ASR词；条件表达候选共110次，紧邻词重复候选仅7次。", "",
             "| 每100个ASR词的候选数 | assisted | unassisted | 未校正精确p |",
             "|---|---:|---:|---:|",
             "| 条件表达 | 0.9092 | 0.6139 | 0.0286 |",
             "| 紧邻词重复 | 0.01596 | 0.05698 | 0.1714 |", "",
             "条件表达仅匹配if、unless、assuming that、provided that。这两个项目根据已看到的结果选择，属于事后解释性检查；条件表达的p<0.05不构成确认性证据。将原63项及新增两个计量版本一起进行65项敏感性校正时，没有任何结果通过BH/BY校正（均q=1）。原始63项主结果不被替换。原生分母、每人原值、源文件哈希及复算代码在`native_token_normalization/`，额外校正记录在`combined_65_measurement_sensitivity.json`。", "",
             "## 计算与验证口径", "",
             "- 独立样本是7名参与者：3名assisted、4名unassisted。84段访谈中83段有完整5秒窗口；1段不足5秒，没有伪造特征。",
             "- 主分析采用1410个被提取流程选中的访谈回答窗口，不要求有mode人工标签；全1487个访谈窗口作为敏感性分析。每项只用qualified且finite的值，缺失不当0。",
             "- 每段先计算合格5秒窗口测量的均值，再对每个人的可观测录像等权平均，最终每个人只有一个独立值。次数是平均每5秒的次数；标准化率是窗口率的平均，不是池化token率；事件时长/延迟是有完整机会时的条件性均值。",
             "- 组差为assisted均值减unassisted均值。精确置换检验枚举可观测参与者的所有固定组大小分配；完整7人为35种。双侧定义为绝对均差尾部，包含实际分组，p不加Monte Carlo的+1。缺参与者的特征按自己的实际支持人数检验；少于每组2人只描述。",
             "- 63项实际可检验行为特征构成同一个多重比较家庭，给出BH、BY和Holm校正。置换有效性依赖参与者分组交换性假设，不代表已确认随机分组。",
             "- 每项单独训练L2逻辑回归，C=1，截距不惩罚。每次留出整个人，在其余6人内标准化；无需插补，只有完整7人支持才给出预测指标。训练折特征恒定时明确退回训练先验。没有调阈值、调C或把挑出的特征拼成一个新模型。",
             "- 另记录录像中位数汇总、逐人删除组差范围、全访谈窗口、相同可观测题目集合的敏感性；这些结果不等于独立复现。所有模型分数未经校准。", "",
             "## 解释限制", "",
             "- 所有结果都是探索性的；对这批人看完全部特征后选出的最好结果，不是独立验证过的最佳特征。7人无法支持稳定的泛化或多混杂调整。",
             "- 绝对音高可能反映个体/生理差异；未校准音量可能反映麦克风/增益；相机相对角度可能反映设备位置；ASR词汇次数可能受说话量、语言和识别误差影响。",
             "- 回答区域由自动提示匹配划定，不是独立人工说话人标注。匹配剔除在assisted组36段中触发22段、unassisted组48段中触发12段；其余回退到全片。组间提示区处理不一致，必须结合全片敏感性解读，不能假设所有值都只来自参与者说话。",
             "- 低覆盖的手势/姿态或事件机会特征不适合作为可靠主结论；CSV给出每人及每段支持，不能把手未入镜解释为没有动作。", "",
             "## 逐项结果", "",
             "表中每个均值都是等参与者、等可观测录像的窗口测量汇总；答对人数是该项独立模型按参与者留出的结果。所有字段和覆盖见`逐项特征结果.csv`及原始英文结果表。", "",
             "| 特征 | 状态 | A/U人数 | assisted均值 | unassisted均值 | 原始p | 答对人数 |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        correct = f"{round(float(r['lopo_accuracy'])*7)}/7" if r.get("lopo_accuracy") else "—"
        lines.append(f"| {names[r['feature']]} | {statuses[r['status']]} | {r['n_assisted']}/{r['n_unassisted']} | {number(r.get('assisted_mean'))} | {number(r.get('unassisted_mean'))} | {number(r.get('exact_p'),3)} | {correct} |")
    lines += ["", "## 文件与复算", "",
              "- `逐项特征结果.csv`：中文逐项结果、覆盖、组差、校正p、单项预测、敏感性。",
              "- `participant_feature_values.csv`：79项×7人原值和个人覆盖；`recording_feature_values.csv`：录像汇总。",
              "- `single_feature_lopo_predictions.csv`、`details.json`：350个折的训练参数、留出人和分数。",
              "- `run.json`：数据及分析代码SHA-256、样本定义和完整限制；`independent_statistical_audit.json`：独立重算和独立软件重拟合的核查证据。",
              "- `participant_patterns.png`及PDF：七个人的点和组均值；每个点代表一个人，没有以窗口数虚增样本量。",
              "", "复算（项目根目录）：", "", "```sh",
              ".local-data/ml-env/bin/python -m analysis.pilot_features.direct_feature_assistance \\",
              "  --source .local-data/results/cohort-seven-person-features-2026-12-07/all_source_windows.jsonl.gz \\",
              "  --assignments .local-data/models/cohort-seven-person-2026-12-07/labels/sources_recordings.json \\",
              "  --dictionary .local-data/results/cohort-seven-person-features-2026-12-07/feature_dictionary.json \\",
              "  --output .local-data/analysis/direct-feature-assistance-2026-12-07", "```", "",
              "方法参考：[精确置换检验](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.permutation_test.html)、[BH原论文](https://rss.onlinelibrary.wiley.com/doi/10.1111/j.2517-6161.1995.tb02031.x)、[BY原论文](https://www.math.tau.ac.il/~ybenja/MyPapers/benjamini_yekutieli_ANNSTAT2001.pdf)。", ""]
    (directory/"README-ZH.md").write_text("\n".join(lines))
    figure(directory, participants, run, rows)


def figure(directory, participants, run, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    aliases = {p["participant_id"]: p["alias"] for p in run["participants"]}
    specs = [
        ("research_speech.conditional_phrase_candidate_count", "Conditional-expression candidates", "Mean count / 5-s window", 1.),
        ("research_speech.immediate_repetition_count", "Immediate token repetitions", "Mean count / 5-s window", 1.),
        ("research_visual.model_gaze_pitch_mean_deg", "Camera-relative model gaze pitch", "Degrees (uncalibrated)", 1.),
        ("research_speech.silent_pause_fraction", "Internal pause occupancy", "Mean window fraction (%)", 100.),
        ("research_visual.relative_gaze_excursion_during_nonvad_fraction", "Gaze excursion during non-VAD time", "Mean window fraction (%)", 100.),
        ("research_visual.head_speed_mean_deg_s", "Head angular speed", "Mean degrees / second", 1.),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 8.4), layout="constrained")
    for ax, (feature, title, unit, multiplier) in zip(axes.flat, specs):
        own = [p for p in participants if p["feature"] == feature and p["value"]]
        for group, color, marker in [(0, "#0072B2", "o"), (1, "#D55E00", "^")]:
            values = [p for p in own if int(p["target"]) == group]
            offsets = np.linspace(-.19, .19, len(values))
            yy = [float(p["value"])*multiplier for p in values]
            ax.scatter(group+offsets, yy, color=color, marker=marker, s=50, zorder=3)
            if yy:
                ax.hlines(np.mean(yy), group-.22, group+.22, colors="#222222", linewidth=2, zorder=2)
            for i, (offset, y, p) in enumerate(zip(offsets, yy, values)):
                displacement = (4, -10) if len(values) == 4 and i == 2 else (5, 4)
                ax.annotate(aliases[p["participant_id"]], (group+offset, y), xytext=displacement,
                            textcoords="offset points", fontsize=7, color="#333333")
        ax.set(title=title, ylabel=unit, xlim=(-.45, 1.45))
        ax.set_xticks([0, 1], ["Unassisted (n=4)", "Assigned-assisted (n=3)"])
        ax.tick_params(axis="x", labelsize=8)
        ax.grid(axis="y", color="#dddddd", linewidth=.7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.margins(y=.20)
    fig.suptitle("Raw features by assigned condition: seven independent participants", fontsize=14)
    fig.supxlabel("Each point is one participant; black bars are group means. Exploratory selected panels; no association survived multiplicity correction.", fontsize=9)
    for suffix in ("png", "pdf"):
        fig.savefig(directory/f"participant_patterns.{suffix}", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    build(parser.parse_args().directory)
