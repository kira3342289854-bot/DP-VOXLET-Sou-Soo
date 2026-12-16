# 实验日志专区（Experiment Logs）

本目录用于系统记录 DP-VOXLET 课程大作业推进过程中的**全部一手实测数据、异常现象、工程排坑、可视化素材线索及后续拓展灵感**，直接服务于：
1. **项目报告（30 分）**：方法理解、复现实验设计、结果分析、局限与思考；
2. **9 分钟验收 PPT**：关键对比表格、现象解读、问答预设；
3. **后续加分项拓展（最高 +15 分）**：从真实实验中自然观察到的问题与机理线索。

---

## 日志索引

| 编号 | 文件 | 对应阶段 | 核心内容摘要 |
| :---: | :--- | :--- | :--- |
| 01 | [01_phase1_inference_and_engineering.md](./01_phase1_inference_and_engineering.md) | 阶段 1：核心推理与封装 | OpenVoice v2 & NaturalSpeech 3 双底座实测性能表、两大官方 Bug 修复、理论敏感度 $U$ vs $2U$ 洞察、消融初测与拓展线索 |
| 02 | [02_phase2_quantitative_evaluation.md](./02_phase2_quantitative_evaluation.md) | 阶段 2：定量评测与消融 | Figure 1 理论下界复现、LibriSpeech 200 条语音 6 档 $\sigma$ 的 ECAPA-TDNN EER 与 Whisper WER、3 模式消融（WER 8% vs 42% vs 100%）、OpenVoice vs NS3 跨底座权衡发现 |
| 03 | [03_phase3_visualization_and_cases.md](./03_phase3_visualization_and_cases.md) | 阶段 3：案例可视化分析 | ECAPA t-SNE 打散与 256 维流形 PCA 图、19,900 对余弦分布与实证 ROC、Case 2 波形/频谱/F0 图、4 组男女声定量案例分析 |
| 04 | [04_extension1_elbo_and_shrinkage_fix.md](./04_extension1_elbo_and_shrinkage_fix.md) | 拓展实验 1（线 1） | 揭露 ELBO `.sum()/.mean()` 错配与 74.3% 拍外墙机理；重训标准 $\beta$-DP-VAE + 方差对齐后处理，NS3 WER 从 31.0% 降至 6.1% 且双维反超原论文 OpenVoice |
| 05 | [05_extension2_assumption1_and_dppitch.md](./05_extension2_assumption1_and_dppitch.md) | 拓展实验 2（线 2） | 揭露多句聚合攻击（$K=5$）将原论文 OpenVoice EER 击穿至 4.67%；提出严格 $2U$ 双重 DP-Pitch 组合机制，将 `NS3+Ext1` 推至 40.7% EER 且 $K=3$ 抗攻击提升 +6.8% |
| 06 | [06_phase4_5_frontend_and_deployment.md](./06_phase4_5_frontend_and_deployment.md) | 阶段 4~5：前端与华为云部署 | FastAPI + 零 CDN 中文 Web 交互界面全 4 模式实测延迟（热推理 0.43~0.80s）、647.37 MB 便携权重打包清单、华为云一键部署套件与上线前检查 |

---

## 单篇日志记录规范

每篇实验日志统一包含以下 5 个板块，方便后期直接摘录进报告与 PPT：
1. **实验背景与配置**（日期、硬件/环境、模型与参数）
2. **核心实测数据**（结构化表格，保留原始数值与单位）
3. **重要现象与机理观察**（实验里真正看到的反常点、规律与细节）
4. **可直接用于报告 / PPT 的素材点**（提炼好的结论句、图表建议、答辩 Q&A 备选）
5. **后续拓展 / 加分项灵感线索**（记录值得深挖的真实场景失效点与改进假设）
