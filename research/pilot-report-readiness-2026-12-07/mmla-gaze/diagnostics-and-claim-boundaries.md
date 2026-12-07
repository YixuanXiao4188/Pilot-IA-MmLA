# 当前数据能区分哪些解释

以下是基于文献和当前采集结构提出的诊断逻辑，不是新增已验证心理结论。数值来自父报告的`../data-diagnostics/`；本目录仅对7人的pitch读数作独立算术复核，没有改源数据、提取器或模型。

## 角度本身

+1.96°与−1.65°是相机相对模型pitch的分组均值。零点是工具坐标的参考，不是心理中性状态；物理镜像与解剖正负方向尚未验证。一个均值还会把不同方向/时段相互抵消。这个指标与“离开已知目标多久”是不同测量，不能借用避视论文解释正负号。当前5Hz视线轨迹约每200ms取样，用于粗时间变化；不支持从中精确分割眼跳、逐词注视或阅读行回扫。

| 竞争解释 | 当前可做/已做的诊断 | 能缩小的解释范围 | 仍不能排除/建立什么 |
|---|---|---|---|
| 稳定设备/人/模型偏移 | 同人阅读、练习、访谈分开；检查构图、头部中心/大小、相机移动、亮度与跟踪质量；保留每人而非只组均值。 | 跨任务一致偏移会增加稳定基线解释的可信度；同人差值可消除严格恒定的加性偏移。 | 设备、外观、习惯视线无法在当前人与组完全绑定的设计中分离；非线性或随时间变化的偏差不被差值消除。 |
| 任务/文本布局不同 | 比较同人已知reading任务与访谈，并按题型/题号及提示区单列。 | 能证明模型输出对角色/任务有变化，防止将所有变化都称为assistance效应。 | 阅读不是已知注视点；文档布局、头位、疲劳、顺序都可能变。最终reading不是干预前基线。 |
| 发声/准备/听取阶段的不同混合 | 在相同源时钟上看视线偏离/返回与VAD边界、停顿、明确提示结束的时序；分说话/非说话机会。 | 可检验是否存在可复算的跨模态时间关系、是否只是组间说话比例不同。 | VAD不区分人/提示音，不发声也不等于计划；ASR词汇候选不验证内部搜索。需要独立阶段/说话人标注。 |
| 头部运动或跟踪伪差 | 分开报告头姿与模型视线；检查相同可观察区间、pose/遮挡分层及抽样视频复核。 | 可发现同时运动、丢失、边界或构图变化；质量分层可检验对坏轨迹的依赖。 | 头姿相关性低不证明视线测得准；相关性高不证明头部导致心理改变。MediaPipe/OpenFace Euler角不具现成可相减性。 |
| 真正目标阅读或外部材料使用 | 当前只能用已知任务上下文、可见材料/动作和源内注释作粗候选检查。 | 独立可见动作可支持“此时操作了材料”等有限观察。 | 无校准屏幕AOI/滚动布局/实际工具日志，不能区分AI、题目、笔记或其他屏幕区域；更不能验证阅读内容或实际assistance使用。 |
| 公开thinking显示 | 顺序编码语词、眼/头/姿态变化，检查可见行动的上下文。 | 可描述当前异步访谈中的行为配置。 | Heller/Nielsen的同伴响应与协商功能不能由单人预录任务重建；心理活动不能通过观察者想象补成标签。 |

## 已完成的描述性诊断及边界

- 访谈模型pitch组差为+3.6107°；最终reading仍有+1.6795°组差。配对的“访谈−reading”均值：A=3.9700°、U=2.0387°，差=1.9313°。这只是后验任务对照，不能把reading改称校准。
- 7人均为访谈pitch高于reading。A组P05的差为8.0393°，另两人为2.1948°/1.6760°；描述性移除P05后，配对组差变为−0.10336°。因此该配对组差不能描述为跨人稳定地排除了基线/设备解释。
- 访谈每人平均头pitch与模型gaze pitch的Pearson r=.0065、Spearman rho=.0357（n=7）；这不检验测量准确性，也不能排除相机几何。头/视线速度的r=.7227、rho=.75只说明这些人层面的粗运动汇总共变，不是眼在头中的相对运动。
- 练习gaze仅2名A和4名U有值，不应称为完整7人的对照。所有相关/任务差仍以人为单位；窗口数不能增加独立样本量。
- 本目录`diagnostic_spotcheck.json`核对配对CSV与角色CSV的7人读数，并记录P05敏感性。没有添加p值或挑选新模型。

## 下一轮最有区分力的采集

1. 记录固定机位、屏幕尺寸/分辨率、相机内参与相机–屏幕几何、观看距离、镜像及旋转约定；保存UI布局、滚动与目标坐标。每人做已知目标的多点校准，并用独立目标检验误差；在任务前、中、后检查漂移。最终reading不能替代这些步骤。
2. 将校准/验证误差按人、头位、眼镜、光照及缺测报告，并和AOI大小比较。若问题是细粒度阅读或快速眼动，使用相应精度的独立眼动记录，而不是对5Hz模型插值制造精度。
3. 对同一人随机/平衡安排assistance与无assistance、相同难度/布局和同类任务，记录可验证的实际使用时点，区分分配与使用。当前7人组间设计无法消除人的稳定特征和分组的混杂。
4. 使用独立观察准则标注物理事件、说话人及提示/应答边界，保留难判和未观察状态；若研究心理过程，另设任务操纵或合适经验/行为参照，不能用同一视线特征给自身贴标签。

## 可直接用于论文的英文表述

We treated the gaze outputs as uncalibrated, camera-relative model estimates rather than screen-registered eye tracking. The observed pitch difference between assigned conditions was therefore examined as an exploratory behavioral association. Prior work motivates studying gaze in relation to task demands and speech phases, but does not assign a unique psychological meaning to a signed camera angle. A within-participant comparison with the final reading task was used only as a descriptive sensitivity analysis; it did not constitute calibration or a pre-treatment control, and the resulting group contrast was sensitive to one participant.

Our multimodal rationale concerns synchronized, contextualized observations. It does not establish that accessible sensors or multiple feature streams validate a latent cognitive construct. Accordingly, we distinguish technical extraction integrity, physical measurement validity, contextual interpretation, and prediction of researcher-assigned condition. Claims about actual assistance use, text-specific reading, or private thinking would require additional independent references and a prospective design.
