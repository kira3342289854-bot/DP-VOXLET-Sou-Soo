# 语音识别与合成课程大作业 — DP-VOXLET 复现与探索

本项目为《语音识别与合成》课程大作业工作区，围绕论文 **DP-VOXLET: Provable Speaker Anonymization for Disentangled Speech Representations**（`arXiv:2608.30969`）开展核心方法复现、隐私/效用评测、可视化分析、前端接入、华为云部署及真实场景探索。

## 目录结构

```text
.
├── README.md                          # 项目总览与任务清单
├── .gitignore                         # Git 忽略规则（排除大模型权重与临时音频）
├── paper/                             # 原始论文资料
│   └── DP-VOXLET_2608.30969.pdf       # DP-VOXLET 原文 PDF
├── docs/                              # 作业要求与论文研读文档
│   ├── 语音识别与合成课程大作业.pptx    # 课程大作业说明原件
│   ├── assignment_requirements.md     # 作业评分细则、验收节点与提交规范整理
│   ├── paper_notes.md                 # DP-VOXLET 论文精读与加分项探索笔记
│   ├── environment.md                 # 本地硬件、Miniforge3 与 dp-voxlet 环境配置说明
│   └── work_plan.md                   # 100 分基础主线 6 阶段执行规划
├── experiment_logs/                   # 实验日志专区（沉淀数据、现象、报告/PPT素材与拓展线索）
│   ├── README.md                      # 日志索引与记录规范
│   └── 01_phase1_inference_and_engineering.md  # 阶段 1 推理基准、排坑与关键现象日志
├── code/                              # 模型复现与核心推理代码（官方参考：uvm-plaid/dpvc）
│   ├── dpvc/                          # 官方库源码（已修复权重拉取与短音频兜底）
│   └── run_anonymize.py               # 统一野生音频推理引擎与命令行入口
├── experiments/                       # 复现实验脚本、评测指标（EER/WER）及加分项实验
├── frontend/                          # Web 前端界面 / 系统前端接入代码
├── deploy/                            # 华为云平台部署配置与启动脚本
├── report/                            # 课程项目报告草稿与最终提交版本
└── slides/                            # 9 分钟线上验收汇报 PPT
```

## 任务进度清单（对照评分项）

- [x] **前期准备**：下载论文 PDF、解析课程 PPT 要求、整理工作区结构
- [x] **选题确认**：已确认本题在课程选题表中归为**非开源项目**（仅需专注完成 DP-VOXLET 一篇）
- [x] **核心复现（25 分 · 阶段 1）**：跑通 OpenVoice v2 与 NaturalSpeech 3 双底座推理，修复官方权重 404 与 `<5s` 短音频崩溃问题，完成统一野生音频 CLI 封装 `code/run_anonymize.py`
- [x] **实验验证（10 分 · 阶段 2）**：完成 Figure 1 理论下界、LibriSpeech 200 条语音 6 档 $\sigma$ 的 ECAPA-TDNN EER 与 Whisper WER 定量复现、3 模式消融及 OpenVoice vs NS3 跨底座对比
- [x] **案例可视化与分析（10 分 · 阶段 3）**：完成 ECAPA t-SNE + 256 维流形 PCA 图、余弦分布与实证 ROC 图、波形/频谱/F0 案例图、4 组精选男女声案例包及前端可复用绘图接口
- [ ] **前端接入（10 分）**：实现上传音频 → 设置隐私参数 $\sigma / \mu$ → 匿名化输出与可视化展示的前端接入
- [ ] **华为云部署（10 分）**：将服务部署至华为云并验证公网/平台可用性
- [x] **加分项探索（+15 分 · 拓展 1 + 拓展 2）**：
  - **拓展 1（线 1）**：发现官方 ELBO `.sum()/.mean()` 尺度错配与 74.3% 拍外墙机理 → 自训标准 $\beta$-DP-VAE + 保隐私方差对齐高斯缩放后处理 → NS3 WER 从 31.0% 降至 6.1%（撞墙率 0%），双维反超原论文 OpenVoice；
  - **拓展 2（线 2）**：实证多句聚合攻击（$K=5$）将原论文 OpenVoice EER 击穿至 4.67%，并量化 Assumption 1 连续特征泄漏 → 提出严格 $2U$ 敏感度 DP-Pitch 双重 $\mu$-GDP 组合机制，将 `NS3+Ext1` 推至 40.7% 单句 EER 且 $K=3$ 抗聚合攻击提升 +6.8%（领先 OpenVoice +11.5%）
- [ ] **文档与验收（30 + 5 分）**：完善 GitHub `README.md`（含云盘权重链接）、撰写项目报告、制作 9 分钟验收 PPT（截止 **12.22**）

## 模型权重说明

> 后续将整理好的 OpenVoice / DP-VAE 等模型权重上传至百度网盘，并在此补充下载链接与提取码。
