# 多参与者特征与两阶段模型结果包

## 结果要点与实际输入覆盖

当前录像分类接近平凡参考，尚不支持可靠的分配条件分类器：
全队列83/84段录像合格、独立参与者7人；录像模型Accuracy=53.6%、BA=49.3%、F1=0.264。Brier=0.2663、CE=0.7380，均差于不读取标签的固定p=0.5参考（Brier=0.2500、CE=0.6931）。不能因模型优于硬阈值下0%准确率的折先验而宣称有效。
排除开发人的新增人汇总：Accuracy=51.4%、BA=51.4%；原留出折训练集不变，仍不是隔离外部测试。
既有按人聚合基线另为5/7正确（Accuracy=71.4%、BA=66.7%），仅检出1/3名辅助条件参与者；不择优包装成已验证结果。
Stage1的6个完整可评分标签中，6个soft CE差于每折训练先验；Brier仅有2个改善（taking-in, working-out）。这些是回溯报告占比估计，不能称为已验证的思考识别器。
实际固定18输入的完整观测行只有1111/1487（74.7%）；其余376行至少缺一项，插补/禁用非变异列仅在各训练折内决定。描述性20列core矩阵在选定访谈窗口的1272/1410完整率采用不同列/分母，不能替代实际18列覆盖，更不能把插补当作观测。每字段全分母/合格分母详见输入覆盖表。

本包根据已完成的源绑定特征与模型 JSON 自动生成。所有人数、录像数、窗口数、支持状态和指标均来自本次输入；不沿用先前单人结果的固定计数。

## 实际范围与验证单位

特征集计数：`{"all_source_windows": 1614, "analysis_windows": 1537, "clips": 105, "events": 18197, "interview_windows": 1410, "ml_all_measured_features": 64, "ml_available_features": 26, "ml_core_features": 20, "ml_joint_complete_windows": 1272, "participants": 7, "research_numeric_features": 79, "speech_voiced_features": 8, "speech_voiced_windows": 1133}`。
模型集计数：`{"all_source_inference_windows": 1614, "features": 18, "interview_recordings": 84, "interview_windows": 1487, "label_channels": 13, "sequence_descriptors": 156, "stage2_features": 18, "supported_label_models": 7}`。
Stage1 留出范围：`primary_leave_participant_out`，分组键 `participant_id`。
正式访谈的已记录条件：`{"assisted": 36, "unassisted": 48}`。该条件是分组记录，不是经过核验的实际辅助使用。

| 参与者 | 源录像数 | 完整源窗口 | 正式访谈源窗口 | 选定访谈窗口 | 提取 profile | 父收据未全部完成 |
|---|---:|---:|---:|---:|---|---:|
| P01 | 15 | 265 | 251 | 249 | {"research": 15} | 5 |
| P02 | 15 | 264 | 235 | 220 | {"research": 15} | 6 |
| P03 | 15 | 268 | 252 | 246 | {"research": 15} | 8 |
| P04 | 15 | 186 | 170 | 160 | {"research": 15} | 8 |
| P05 | 15 | 232 | 218 | 196 | {"research": 15} | 2 |
| P06 | 15 | 217 | 197 | 195 | {"research": 15} | 10 |
| P07 | 15 | 182 | 164 | 144 | {"full": 15} | 0 |

每人、每字段的全窗口覆盖和先决条件合格窗口完成率见 `reports/coverage_by_participant.csv`。零合格分母为 NA，不记作100%；完成率不是事件检测准确率。整段源窗口与自动/人工选定回答窗口分开报告，不能互换分母。

`source_inventory.csv` 保留每个父收据的引擎/ASR状态、scope、源变化标记及原始状态声明；`features/source_receipts/` 保留其未改写JSON与哈希。若局部ASR后处理使部分特征可计算，原先的partial状态和父链仍须按收据/审计说明解释，不能因后续特征完成或打包成功而改称原始提取全部完成。本脚本不更改任何源收据。

若存在源SHA绑定的重复视频PTS恢复，源媒体FAIL及其问题仍保留；source_timing_recovery记录处理许可、保留/舍弃的原始帧和视觉隔离窗口。视觉隔离窗口中的值不能被补成零或当作已观察到的行为，音频时间不移位。详见源库存、封存媒体元数据及对应恢复审计。

## Stage1：模型与每折训练先验

标签为参与者回溯报告的时间占比；未知或仅不确定时间不自动作阴性。独立 sigmoid 标签允许重叠，不强制相加为1。概率未经独立校准，不应将0.8解释为80%的实际正确率或私人认知真值。
Expected Brier 与 soft cross-entropy 越低越好；F1/BA 使用报告占比与预测概率各自>=0.5的次级二值参考。原始评估按有效录像等权，参与者有效录像数不同可产生人级权重差异。

| 标签 | 留出支持 | 有预测/可评分窗口 | 模型 Brier | 先验 Brier | 模型 CE | 先验 CE | 模型 F1 | 先验 F1 | 模型 BA | 先验 BA |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| taking-in | complete | 1423/1423 | 0.1576 | 0.1626 | 0.5136 | 0.5072 | 0.1160 | 0.0000 | 0.5194 | 0.5000 |
| remembering | complete | 1423/1423 | 0.0533 | 0.0512 | 0.2365 | 0.2352 | 0.0000 | 0.0000 | 0.5000 | 0.5000 |
| working-out | complete | 1423/1423 | 0.1858 | 0.1908 | 0.5765 | 0.5748 | 0.2430 | 0.0000 | 0.5574 | 0.5000 |
| wording | complete | 1423/1423 | 0.1762 | 0.1607 | 0.5608 | 0.5066 | 0.0055 | 0.0000 | 0.4967 | 0.5000 |
| following | complete | 1423/1423 | 0.1951 | 0.1949 | 0.5913 | 0.5859 | 0.1448 | 0.0000 | 0.5095 | 0.5000 |
| mixed | complete | 1423/1423 | 0.0971 | 0.0867 | 0.3690 | 0.3359 | 0.0000 | 0.0000 | 0.4911 | 0.5000 |
| custom:Prompting | unsupported_or_incomplete_oof | 1205/1423 | NA | 0.0013 | NA | 0.0456 | NA | 0.0000 | NA | 0.5000 |
| custom:done | unsupported_or_incomplete_oof | 0/1423 | NA | 0.0000 | NA | 0.0000 | NA | NA | NA | NA |
| custom:irrelevant | unsupported_or_incomplete_oof | 0/1423 | NA | 0.0010 | NA | 0.0361 | NA | 0.0000 | NA | 0.5000 |
| custom:paraphrasing ai answer | unsupported_or_incomplete_oof | 0/1423 | NA | 0.0097 | NA | 0.3395 | NA | 0.0000 | NA | 0.5000 |
| custom:used cluely strucure but my own answer | unsupported_or_incomplete_oof | 0/1423 | NA | 0.0033 | NA | 0.1182 | NA | 0.0000 | NA | 0.5000 |
| custom:used cluely strucutre to make an answer | unsupported_or_incomplete_oof | 0/1423 | NA | 0.0082 | NA | 0.2889 | NA | 0.0000 | NA | 0.5000 |
| custom:used cluelys structure answer but had to figure out eveyrthing by myself | unsupported_or_incomplete_oof | 0/1423 | NA | 0.0103 | NA | 0.3612 | NA | 0.0000 | NA | 0.5000 |

最终全数据模型可支持某标签，并不保证所有留出折都支持。失败折、不支持标签和缺输入弃权保留为 null；不会只汇总成功折来提高成绩。`figures/stage1_brier_vs_prior.png/.pdf` 仅为完整支持的模型/先验画比较柱，其余标签明确标为 NA。

## 开发参与者与新增留出参与者

声明的开发参与者：`["P07"]`。其中 FD23 的数据用于前期测量修复/可用性筛选，因此其留出折不能称为从未接触的独立测试。
本次可单独汇总的非开发参与者：`["P01", "P02", "P03", "P04", "P05", "P06"]`。
`reports/stage1_person_metrics.json` 与 `reports/stage1_person_macro.json` 将所有人宏平均和新增人宏平均分开；先在每人内部对有效录像等权，再对该组所有人等权。任一成员缺可评分标签或完整预测，该组该标签的模型宏平均为 NA。只在按人留出且通过身份隔离检查时计算这些宏平均。
新增人的各自留出折不等于完全隔离的外部测试队列：他们可能出现在其他人的训练折中。前期开发、列选择、校准及后续调整均须在论文中披露。若存在独立审计宏平均文件，原文件随包保留；不可用时不会伪造审计结果。

### Stage1新增人的主要限定汇总

下表按新增人等权，区别于上方全人群按录像等权的描述性指标。覆盖不完整或任一新增人缺可评分参考时，该标签汇总为NA。原始折训练集不变，可包含开发人。

| 标签 | 新增人数 | 支持 | 模型 Brier | 先验 Brier | 模型 CE | 先验 CE | 模型 F1 | 先验 F1 | 模型 BA | 先验 BA |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| taking-in | 6 | complete | 0.1451 | 0.1534 | 0.4645 | 0.4858 | 0.0580 | 0.0000 | 0.5112 | 0.5000 |
| remembering | 6 | complete | 0.0414 | 0.0386 | 0.1981 | 0.1941 | NA | NA | NA | NA |
| working-out | 6 | complete | 0.1607 | 0.1626 | 0.5056 | 0.5096 | 0.2140 | 0.0000 | 0.5782 | 0.5000 |
| wording | 6 | complete | 0.1882 | 0.1736 | 0.5931 | 0.5364 | 0.0054 | 0.0000 | 0.4986 | 0.5000 |
| following | 6 | complete | 0.2092 | 0.2138 | 0.6303 | 0.6277 | 0.1261 | NA | NA | NA |
| mixed | 6 | complete | 0.0994 | 0.0975 | 0.3822 | 0.3680 | NA | NA | NA | NA |
| custom:Prompting | 6 | unavailable_or_incomplete_no_successful_fold_only_average | NA | 0.0015 | NA | 0.0517 | NA | NA | NA | NA |
| custom:done | 6 | unavailable_or_incomplete_no_successful_fold_only_average | NA | 0.0000 | NA | 0.0000 | NA | NA | NA | NA |
| custom:irrelevant | 6 | unavailable_or_incomplete_no_successful_fold_only_average | NA | 0.0012 | NA | 0.0410 | NA | NA | NA | NA |
| custom:paraphrasing ai answer | 6 | unavailable_or_incomplete_no_successful_fold_only_average | NA | 0.0110 | NA | 0.3851 | NA | NA | NA | NA |
| custom:used cluely strucure but my own answer | 6 | unavailable_or_incomplete_no_successful_fold_only_average | NA | 0.0038 | NA | 0.1341 | NA | NA | NA | NA |
| custom:used cluely strucutre to make an answer | 6 | unavailable_or_incomplete_no_successful_fold_only_average | NA | 0.0093 | NA | 0.3278 | NA | NA | NA | NA |
| custom:used cluelys structure answer but had to figure out eveyrthing by myself | 6 | unavailable_or_incomplete_no_successful_fold_only_average | NA | 0.0117 | NA | 0.4097 | NA | NA | NA | NA |

## Stage2与当前限制

### 既有按人聚合基线

实际状态：`fit_complete_no_validation_claim`；人级支持：`{"classes": [0, 1], "negative_people": 4, "people": 7, "positive_people": 3, "recordings": 84}`。
嵌套按人留出状态：`complete_provenance_checked_nested_evaluation`；实际人级覆盖：`{"all_people_scored": true, "fraction": 1.0, "people_scored": 7, "people_total": 7, "successful_fold_only_metrics": false}`。性能单位为参与者，不能把访谈录像或窗口数当作独立测试人数。
下表只使用外层测试人始终被所有 Stage1 生成模型排除的嵌套预测；不是最终全数据拟合或全局OOF序列上的训练成绩。所有参与者每人等权；任一所列人缺概率，该组模型指标为NA。Brier/CE越低越好；概率未经独立校准。

| 人群 | 预测人/总人 | 已记录辅助/未辅助人数 | 预测器 | Brier | CE | Accuracy | BA | Sensitivity | Specificity | TP/TN/FP/FN |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| 全部参与者（描述性） | 7/7 | 3/4 | 序列logistic | 0.2076 | 0.5975 | 0.7143 | 0.6667 | 0.3333 | 1.0000 | 1/4/0/2 |
| 全部参与者（描述性） | 7/7 | 3/4 | 每折训练人先验 | 0.3333 | 0.8669 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0/0/4/3 |
| 新增参与者（主要限定汇总） | 6/6 | 3/3 | 序列logistic | 0.2410 | 0.6823 | 0.6667 | 0.6667 | 0.3333 | 1.0000 | 1/3/0/2 |
| 新增参与者（主要限定汇总） | 6/6 | 3/3 | 每折训练人先验 | 0.3472 | 0.8959 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0/0/3/3 |

每折训练先验取该折实际训练参与者中辅助条件的比例；不是全样本类别比例。次级分类阈值为p>=0.5，平局判辅助，因此某些小样本分布下先验的分类准确率可能为0，不能将该阈值现象解读为强泛化优势。主要比较保留概率Brier/CE。未加入窗口自助法置信区间。
新增人汇总保留原始外层折，训练集可包含声明的开发人；它排除开发人的测试行，但不构成完全隔离的外部测试。结果仅预测记录的分配条件，不核验实际辅助使用。
逐人概率、目标、弃权和匹配先验见 `reports/stage2_person_predictions.csv`；混淆矩阵、完整覆盖及独立重算见 `reports/stage2_nested_metrics.json`。保存的轻量折模型和变换已重放核对，未重新训练或搜索超参数。
本队列的分配人数为辅助3、未辅助4。若每折其余6人均可用，留出未辅助条件的人时训练先验为3/6=0.5，平局被判为辅助；留出辅助条件的人时先验为2/6<0.5，被判为未辅助。因此该匹配先验在固定硬阈值下可得到0%准确率，这是有限队列类别构成与平局规则的结果，不是分类器有效性的强证据。同一解释适用于录像单位的匹配先验。恒定单类预测的BA=0.5只可作为描述性平凡参考；全队列多数类比例不是留出验证成绩。
Stage1原始序列保留全部13个源标签，包括自定义标签；Stage2仅复制投影到固定六个协议模式，再生成156个候选描述符，拟合仅用预先列明的18项（每模式均值、标准差、相邻绝对变化）。未观测/不支持概率仍为null。被Stage2排除的自定义标签：`["custom:Prompting", "custom:done", "custom:irrelevant", "custom:paraphrasing ai answer", "custom:used cluely strucure but my own answer", "custom:used cluely strucutre to make an answer", "custom:used cluelys structure answer but had to figure out eveyrthing by myself"]`。完整规则见 `models/stage2_mode_policy.json`。
分配条件/来源已从序列逐项核对至准备清单、父收据与封存QA/源上下文，覆盖105个源、84个访谈来源。其中特征网格非空的访谈为83个；其余1个不足完整5秒网格的短源保留为空序列，并将整段时间记录为未建模，不补造短窗口或零概率。原始提取状态与派生不适用状态分别保留。
已从保存的49个嵌套Stage1生成模型独立重放六个协议通道：62038个数值概率和416个缺失单元均与外层折轨迹一致。索引绑定原始输入行顺序、参数文件哈希和训练/预测人及来源排除。保存的生成模型含全部13个标签参数；本次轨迹数值核对范围为Stage2实际使用的六通道。未新增拟合。

### 次级按录像训练与输出的模型

实际状态：`complete_nested_recording_evaluation`；覆盖：`{"all_eligible_predicted": true, "eligible_people": 7, "eligible_recordings": 83, "independent_people": 7, "ineligible_recordings": 1, "predicted_eligible_recordings": 83, "recordings_total": 84, "successful_fold_only_metrics": false}`。
该模型直接把一段录像的六模式/18项序列描述符作为输入，输出该录像的已记录分配条件概率；不是先把每人的所有录像合成一行再拟合。训练时每人总权重为1，均分到其可用录像；插补/标准化仅用训练人并按人等权。保留既有按人聚合基线；两种单位均在本次拟合前声明并同时报告，不依成绩选方法。
下表的录像指标在人内对合格录像等权，再在人间等权；混淆矩阵可为小数，其总权重为人数。录像数不替代独立参与者数。另列每个留出人所有合格录像概率的均值；某人任一合格录像缺预测，则该人聚合概率为NA。不足5秒无完整网格的录像保留一行且概率为null。

| 人群 | 单位 | 可评分行/独立人数 | 预测器 | Brier | CE | Accuracy | BA | F1 | Sensitivity | Specificity | TP/TN/FP/FN（加权） |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| 全部参与者（描述性） | 录像 | 83/7 | 序列logistic | 0.2663 | 0.7380 | 0.5357 | 0.4931 | 0.2642 | 0.1944 | 0.7917 | 0.583/3.167/0.833/2.417 |
| 全部参与者（描述性） | 录像 | 83/7 | 每折训练人先验 | 0.3333 | 0.8669 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.000/0.000/4.000/3.000 |
| 全部参与者（描述性） | 录像 | 83/7 | 固定p=0.5参考 | 0.2500 | 0.6931 | 0.4286 | 0.5000 | 0.6000 | 1.0000 | 0.0000 | 3.000/0.000/4.000/0.000 |
| 全部参与者（描述性） | 人级均值 | 7/7 | 序列logistic | 0.2404 | 0.6733 | 0.5714 | 0.5000 | 0.0000 | 0.0000 | 1.0000 | 0.000/4.000/0.000/3.000 |
| 全部参与者（描述性） | 人级均值 | 7/7 | 每折训练人先验 | 0.3333 | 0.8669 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.000/0.000/4.000/3.000 |
| 全部参与者（描述性） | 人级均值 | 7/7 | 固定p=0.5参考 | 0.2500 | 0.6931 | 0.4286 | 0.5000 | 0.6000 | 1.0000 | 0.0000 | 3.000/0.000/4.000/0.000 |
| 新增参与者（主要限定汇总） | 录像 | 71/6 | 序列logistic | 0.2825 | 0.7767 | 0.5139 | 0.5139 | 0.2857 | 0.1944 | 0.8333 | 0.583/2.500/0.500/2.417 |
| 新增参与者（主要限定汇总） | 录像 | 71/6 | 每折训练人先验 | 0.3472 | 0.8959 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.000/0.000/3.000/3.000 |
| 新增参与者（主要限定汇总） | 录像 | 71/6 | 固定p=0.5参考 | 0.2500 | 0.6931 | 0.5000 | 0.5000 | 0.6667 | 1.0000 | 0.0000 | 3.000/0.000/3.000/0.000 |
| 新增参与者（主要限定汇总） | 人级均值 | 6/6 | 序列logistic | 0.2612 | 0.7163 | 0.5000 | 0.5000 | 0.0000 | 0.0000 | 1.0000 | 0.000/3.000/0.000/3.000 |
| 新增参与者（主要限定汇总） | 人级均值 | 6/6 | 每折训练人先验 | 0.3472 | 0.8959 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.000/0.000/3.000/3.000 |
| 新增参与者（主要限定汇总） | 人级均值 | 6/6 | 固定p=0.5参考 | 0.2500 | 0.6931 | 0.5000 | 0.5000 | 0.6667 | 1.0000 | 0.0000 | 3.000/0.000/3.000/0.000 |

录像模型与基线都采用同一外层按人留出划分及嵌套Stage1轨迹；新增人汇总继续保留原折训练集。Brier/CE为概率比较，阈值>=0.5的分类指标为次级。保存的逐录像轻量模型、等人权重、训练时变换、留出概率和两层指标均已独立重算，无重新拟合。该模型预测分配条件，仍不核验实际使用，概率未经独立校准。
序列特征保留概率幅度、变化、停留与共激活；null、时间缺口及区域边界打断序列，不把概率转成互斥 one-hot 标签。末尾不足完整窗口的时间由序列文件显式记录，不填造概率。
人物/手部裁切、无校准凝视、ASR省略填充词及缺乏独立事件参考仍限制解释。某字段可计算不等于其行为含义或心理特异性已获验证。

瞳孔反应可作为未来扩展：当前RGB录像未提供经过验证的瞳孔直径/反应测量，未作为当前可用测量或18项ML输入。未来须采用校准瞳孔测量、控制照明并独立验证测量质量；现有眼镜/眼部遮挡也应纳入质量评估。

## 文件索引

- `features/`：完整源/选定窗口、ML矩阵、覆盖表、字段定义和特征运行清单；不含原始模型轨迹。
- `features/source_bindings/`：源绑定所需的小型封存QA、分配上下文、媒体元数据与清单；不含录像或面部轨迹。
- `models/`：实际拟合的轻量 logistic 参数、折模型、OOF概率、序列、支持/弃权状态及运行清单。最终模型描述性推断文件含训练录像推断，不能替代 OOF。
- `reports/source_inventory.csv`、`participant_summary.csv`：真实源哈希、profile、角色、时长与窗口数。
- `reports/stage1_metrics.csv`、`fold_splits.json`：包括不支持标签的完整比较与精确人/录像划分。
- `reports/X_stage1_fixed18.csv`：实际使用的固定18列输入；`stage1_input_rows.csv`：对应原始行顺序、参与者、录像、源哈希与时间。
- `reports/y_stage1.csv`、`target_masks_stage1.csv`：同序的全部源标签目标与可评分掩码，目标和身份不混入输入矩阵。缺值保持空白，未提前插补；`features/ml/X_core.csv`仅为队列描述性可用性筛选，不能替代实际使用矩阵。
- `reports/stage1_person_metrics.json`、`stage1_person_macro.json`：人级及新增人宏平均，完整性门槛明确。
- `reports/stage2_nested_metrics.json`、`stage2_person_predictions.csv`：嵌套人级评估、匹配每折训练先验、逐人预测与新增人限定汇总；单类时明确不生成模型。
- `reports/stage2_recording_unit_metrics.json`、`stage2_video_predictions.csv`、`stage2_video_person_aggregates.csv`：次级按录像训练模型的逐录像/逐人结果，包含不合格短源的null记录。`models/stage2_recording_unit/` 保留实际最终/折参数；`models/recording-unit-policy.md` 保留拟合前单位/权重声明。
- `features/clips/**/research_speech_asr_uncertainty.jsonl.gz`：小型ASR不确定性时间区间及省略/未定时证据；不是补造的词级真值。
- `figures/`：标准Matplotlib科研图PNG/PDF。
- `figures/stage1_protocol_timeline.png/.pdf`：按预先声明的最长访谈源选取，六个协议模式分三列两行图例；参考占比与留出概率分面显示。`reports/stage1_protocol_timeline_data.json` 保留逐窗口数值、源选择及哈希。全部自定义标签仍保留在原始完整通道表格/序列中。
- `audits/`：可选独立审计脚本/JSON/日志，未加入原始帧图像。
- `implementation/`：与模型指纹匹配的代码、相关测试和依赖锁文件；不含预训练NN资产。
- `VALIDATION.json`、`MANIFEST.json`、`SHA256SUMS.txt`：结构/哈希/划分检查及包内文件完整性。

在包根目录可用 `PYTHONPATH=implementation python -m pilot_features --help` 查看匹配代码。原环境依赖记录位于 `implementation/analysis/requirements-lock-macos-arm64.txt`。例如 `PYTHONPATH=implementation python -m pilot_features predict-modes models/stage1/model.json features/all_source_windows.jsonl.gz --out new-mode-predictions.jsonl.gz` 会重放最终全数据模型；这些训练来源的重放概率不能替代本包保存的留出评估。预训练提取权重和录像未随包提供，不能仅凭本包重建原始NN轨迹。

该包包含派生研究数据和参与者标识，按研究数据权限保存；脚本未上传任何记录。哈希和结构审计不等于独立的心理构念效度或人群泛化证明。

## 可用于论文的英文报告段落

We evaluated independent fractional-target logistic models against fold-training prior baselines using source-aligned, nonoverlapping windows. Targets represented retrospective participant-reported activity occupancy rather than independently verified cognitive states, and concurrent labels were retained. We report prediction coverage and retain unsupported folds as missing rather than averaging only successful folds. All-person estimates are distinguished from equal-person summaries restricted to participants outside the declared development set; these summaries are not an externally isolated validation cohort. Probability outputs were not independently calibrated.
Pupillary responses remain a future measurement extension: the current RGB recordings do not provide validated pupil-diameter or response measurements. Calibrated pupillometry with lighting control and independent measurement-quality validation would be required before adding this channel to the available measurements or model inputs.
Assignment classification was evaluated at the participant level using outer-participant-held-out folds with fold-specific Stage1 probability trajectories. The cohort comprised 7 participants (3 assigned-assisted and 4 assigned-unassisted); coverage was 7/7. We retain the all-participant estimate as descriptive and separately report the declared development-excluded subset, retaining its original fold training populations. Matched baselines use each outer fold's training-participant assignment prevalence. The fixed Stage2 input policy projects probability trajectories onto the six protocol modes and uses 18 predefined descriptors; source-specific custom labels remain available in the unprojected Stage1 exports. These estimates concern recorded assignment, not verified assistance use, and remain limited by the small participant sample, prior measurement development, and lack of independent probability calibration.
A separately declared secondary classifier used one recording-level sequence descriptor vector per input, with fixed L2 logistic regression and equal total training weight per participant. We retained both this recording-unit analysis and the existing person-aggregate baseline irrespective of their relative performance. Evaluation reused the same outer-person-excluded Stage1 trajectories. Recording-level metrics weight participants equally, and person-level summaries average all eligible recording probabilities only when that participant has complete eligible prediction coverage. Recordings without a complete five-second source window remain explicit ineligible null outputs; they are not counted as negative examples. The independent sample size remains the participant count.

可选审计文件数：91。实际输入路径和哈希仅见 MANIFEST/VALIDATION；未绑定本次模型哈希的旧审计不能当作本次通过证明。
