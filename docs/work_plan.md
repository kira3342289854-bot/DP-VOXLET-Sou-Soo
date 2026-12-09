# DP-VOXLET 课程大作业基础主线执行规划

> 目标日期：**2026-12-22 验收**（验收后 5 个工作日内提交项目报告）
> 策略：先稳扎稳打完成 **100 分基础必做主线**，待主线全部闭环后再视时间决定是否推进加分项拓展。

---

## 阶段 1：跑通核心匿名化推理与野生音频封装（核心复现 25 分）✅ 已完成

- **目标**：验证官方核心算法在本地 RTX 4060 上的端到端推理，并封装出对任意野生音频友好的统一接口。
- **具体任务**：
  - [x] 修复 `code/dpvc/dpvc/openvoice.py` 失效的 AWS S3 链接，改用 HuggingFace `myshell-ai/OpenVoiceV2` 自动拉取并校验权重（并修复 <5s 短音频 VAD 崩溃 Bug）
  - [x] 使用官方样例跑通 OpenVoice v2 的 $\sigma \in \{0, 0.5, 1, 2, 5, 10\}$ 匿名化推理（峰值显存 340 MB，单条 3.88s 音频预热后耗时 0.42~0.48s，声纹余弦相似度从 0.7566 降至 0.5248）
  - [x] 跑通 `NaturalSpeech3Wrapper`（FACodec v2）权重下载与 6 档 $\sigma$ 推理（峰值显存 665 MB，单条预热后耗时 0.19~0.25s）
  - [x] 编写并验证统一推理引擎与命令行入口 `code/run_anonymize.py`：支持 `.wav/.mp3/.m4a/.flac` 自动转码、双底座切换、$\sigma \leftrightarrow \mu \leftrightarrow$ 理论 EER 下界换算、随机种子控制及 3 种消融模式（`dp_voxlet` / `no_clamp` / `direct_noise`）
- **验收标准**：命令行输入任意野生音频与 $\sigma$，可稳定生成清晰可懂且音色发生明显变化的匿名化音频。（已通过 MP3 野生输入 + 双底座 + 消融模式全套自检）

---

## 阶段 2：理论下界复现与定量实验验证（实验结果验证 10 分）✅ 已完成

- **目标**：独立搭建官方仓库缺失的定量评测体系，复现论文 Figure 1、Figure 3 及核心消融结论。
- **具体任务**：
  - [x] 复现论文 **Figure 1**：编写 `experiments/plot_figure1_theory.py`，绘制 $\mu$-GDP 权衡曲线与精确理论 EER 下界 $\Phi(-\mu/2)$（[figure1_eer_lower_bound.png](../experiments/figures/figure1_eer_lower_bound.png)）
  - [x] 准备可控规模英文评测集：下载解压官方 LibriSpeech `test-clean` 并构建 20 人 × 10 条 = 200 条平衡子集（`experiments/results/librispeech_subset_manifest.json`）
  - [x] 编写并运行 `experiments/evaluate_eer_wer.py`：基于 VPC 2024 同款架构 `speechbrain/spkrec-ecapa-voxceleb`（ECAPA-TDNN）测 EER（A-A / O-A / 5-Fold 白化）+ `faster-whisper base.en` 测 WER，复现 Figure 3 趋势（EER 从 1.32% 升至 36.44%，WER 仅增 +1.24% 稳定在 ~7%）
  - [x] 完成核心模块 **消融实验**（100 条语音，$\sigma \in \{1,2,5\}$：完整 DP-VOXLET WER 8.0% vs 去 $L_\infty$ 截断 42.4% vs 无 VAE 直接加噪 100.2%）及 **OpenVoice vs NaturalSpeech 3 跨底座定量对比**（NS3 EER 高达 45.6% 但加噪后 WER 飙升至 18.6%–31.3%）
- **验收标准**：产出完整实验数据表（CSV/JSON）与 4 张复现图表，结果完整沉淀至 `experiment_logs/02_phase2_quantitative_evaluation.md`。（已全部通过验收）

---

## 阶段 3：案例可视化与结果分析（案例可视化与结果分析 10 分）✅ 已完成

- **目标**：构建直观、可用于报告/PPT/前端的高质量图表与案例分析素材。
- **具体任务**：
  - [x] 编写可复用可视化模块 `experiments/visualize_cases.py`（同步导出 `plot_pair_comparison` 与 `compute_prosody_metrics` 供阶段 4 前端复用），生成全部高清图保存至 `experiments/figures/`：
    1. 原声 vs $\sigma=1/5$ vs 直接加噪消融的 **波形 + 平滑 F0 韵律 + Log-Mel 频谱图**（`case_waveform_mel_f0.png` & 前端预览图 `frontend_pair_preview.png`）
    2. 双视角嵌入空间图（`tsne_embedding_manifold.png`：ECAPA-TDNN t-SNE 10 说话人团簇打散 + OpenVoice 256 维流形 PCA 包络对比）
    3. 19,900 验证对 **余弦相似度分布直方图 + 实证 Type I/II 权衡曲线**（`similarity_distribution_and_roc.png`）
    4. *(消融柱状图与双底座曲线已于阶段 2 生成)*
  - [x] 精选 4 组男女声案例并导出至 `outputs/phase3_cases/`，产出定量对比表 `experiments/results/phase3_case_studies.csv` 与实验日志 `experiment_logs/03_phase3_visualization_and_cases.md`
- **验收标准**：图表高清无遮挡、分析结论与实验数据一一对应。（已全部通过目检与验收）

---

## 阶段 4：系统前端开发与接入（接入系统前端 10 分）

- **目标**：提供完整、易用且直观的 Web 交互系统，并预留标准 API 接口以便对接外部前端。
- **具体任务**：
  - [ ] 在 `frontend/` 实现 Web 交互应用（Gradio 或 FastAPI + 轻量前端）
  - [ ] 核心交互功能：上传/录音野生音频 → 选择模型与隐私强度 $\sigma$（实时显示 $\mu$ 与理论 EER 下界）→ 一键匿名化 → 原声/匿名音频并排试听 → 实时展示频谱对比图、声纹余弦相似度变化与 ASR 转写对比
  - [ ] 提供标准化 REST API（如 `POST /api/anonymize`），便于如需接入课程统一前端时快速联调
- **验收标准**：本地浏览器全流程交互无报错，单次请求响应流畅。

---

## 阶段 5：华为云平台部署（华为云部署 10 分）

- **目标**：将整套模型与前端服务稳定部署到华为云并实现公网访问。
- **具体任务**：
  - [ ] 在 `deploy/` 编写部署依赖清单、模型权重自动拉取脚本、服务启动及后台保活脚本（systemd / Docker / 启动脚本）
  - [ ] 完成华为云实例环境配置、端口安全组开放与服务部署
  - [ ] 公网端到端测试（上传音频 → 匿名化 → 可视化结果返回）并录制演示备份视频
- **验收标准**：华为云公网链接可稳定访问并完成完整匿名化演示。

---

## 阶段 6：开源交付、验收 PPT 与项目报告（README 5 分 + 报告 30 分）

- **目标**：高质量完成验收答辩与全部材料提交。
- **具体任务**：
  - [ ] 将 OpenVoice / NaturalSpeech3 / 评测模型权重上传至百度网盘，完善根目录 `README.md`（安装步骤、云盘权重链接、一键运行指令）
  - [ ] 在干净环境中自测 `git clone` → 安装 → 运行，确保助教可直接复现，推送最终代码至 GitHub
  - [ ] 制作 **9 分钟验收汇报 PPT**（`slides/`），围绕 `问题 → 方法 → 复现与验证 → 可视化与云端演示` 演练计时与问答（**12.22 验收**）
  - [ ] 验收通过后 5 个工作日内完成 **项目报告**（`report/`）及组内互评、50 字个人贡献，按规定命名发送至 `2325557558@qq.com`
