# 实验日志 03：阶段 3 案例可视化、嵌入流形分析与精选多案例对比

- **记录日期**：2026-12-09
- **实验阶段**：阶段 3（案例可视化与结果分析）
- **关联脚本**：[experiments/visualize_cases.py](../experiments/visualize_cases.py)（同时封装了 `plot_pair_comparison` 与 `compute_prosody_metrics` 供阶段 4 Web 前端直接复用）
- **产出图集**：
  1. [tsne_embedding_manifold.png](../experiments/figures/tsne_embedding_manifold.png)：双视角嵌入空间分析（ECAPA-TDNN t-SNE 团簇打散 + OpenVoice 256 维流形 PCA 约束对比）
  2. [similarity_distribution_and_roc.png](../experiments/figures/similarity_distribution_and_roc.png)：19,900 验证对余弦相似度直方图重叠演化 + 实证 Type I / Type II 权衡曲线
  3. [case_waveform_mel_f0.png](../experiments/figures/case_waveform_mel_f0.png)：Case 2（`1188-133604-0017`）四条件波形 + 基频 F0 轮廓 + Log-Mel 频谱图对照
  4. [frontend_pair_preview.png](../experiments/figures/frontend_pair_preview.png)：阶段 4 前端实时可视化组件 2×2 预览图
- **结构化数据与可试听案例**：
  - 数据表：[phase3_case_studies.csv](../experiments/results/phase3_case_studies.csv) / [phase3_case_studies.json](../experiments/results/phase3_case_studies.json)
  - 4 组整理好的试听案例目录：`outputs/phase3_cases/case{1..4}_*/`（每组含原声、OpenVoice $\sigma=1/5$、去截断消融、无 VAE 消融、NS3 $\sigma=5$ 共 6 条音频）

---

## 1. 嵌入空间与声纹验证核心视觉证据

### 1.1 嵌入空间流形几何统计（200 条语音，[tsne_embedding_manifold.png](../experiments/figures/tsne_embedding_manifold.png)）
- **Panel A → Panel B（独立第三方 ECAPA-TDNN t-SNE）**：
  - 匿名化前，10 位说话人的 100 条语音在 t-SNE 空间中聚成 **10 个界限清晰、毫无交叠的独立团簇**（对应 EER = `1.32%`）；
  - 经 DP-VOXLET ($\sigma=5.0$) 后，同一说话人的 10 条语音被打散到整个平面并与其余说话人高度混匀（对应 EER = `34.48%`）。
- **Panel C（OpenVoice 256 维说话人嵌入流形 PCA）**：
  - 原始有效说话人嵌入的平均 $L_2$ 范数为 **`12.3`**；
  - 经过 **6 维 DP-VAE + $L_\infty$ 截断**（$\sigma=5.0$）解码后的嵌入平均范数为 **`8.0`**，**全部紧紧落在原始合法流形内部**（WER 仅 `7.2%`）；
  - 去掉 VAE 直接对 256 维嵌入施加高斯噪声（$\sigma=5.0$），平均范数暴涨 65 倍至 **`800`**，散点完全飞出解码器有效区域（WER 崩溃至 `100.2%`）。

### 1.2 相似度分布坍缩与实证权衡曲线（[similarity_distribution_and_roc.png](../experiments/figures/similarity_distribution_and_roc.png)）
- 在全部 **19,900 个验证对**（900 同人 + 19,000 异人）上：
  - **未匿名原声**：异说话人余弦均值 `0.09` vs 同说话人均值 `0.68`，两峰几乎完全分离（EER = `1.32%`）；
  - **DP-VOXLET $\sigma=1.0$**：异人 `0.21` vs 同人 `0.32`，两分布剧烈重叠（EER = `34.43%`）；
  - **DP-VOXLET $\sigma=5.0$**：异人 `0.23` vs 同人 `0.33`，实证 Type I / Type II 权衡曲线大幅向理想隐私线（EER=50%）靠拢。

---

## 2. 四组精选案例定量对照表（覆盖男/女声基频区间，PyWORLD DIO+StoneMask 基频追踪）

| 案例 | 说话人 / 音高区间 | 条件 | ECAPA 余弦 ↓ | 中位基频 F0 (Hz) | Log-F0 相关性 $r$ ↑ | 单句 WER ↓ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Case 1** | Spk `1089` (男声 ~98 Hz) | Original | 1.000 | 97.5 | 1.000 | 12.5% |
| | | OpenVoice $\sigma=1.0$ | 0.559 | 89.1 | **0.817** | 25.0% |
| | | OpenVoice $\sigma=5.0$ | 0.444 | 119.9 | 0.217 | **12.5%** |
| | | Ablation: Direct Noise $\sigma=5.0$ | 0.084 | 86.4 | -0.036 | **100.0%** *(空)* |
| **Case 2** *(主图)* | Spk `1188` (男声 ~112 Hz) | Original | 1.000 | 111.7 | 1.000 | **0.0%** |
| | | **OpenVoice $\sigma=1.0$** | **0.324** | **149.8 (+38 Hz)** | **0.962** | **0.0%** |
| | | **OpenVoice $\sigma=5.0$** | **0.408** | **207.9 (+96 Hz)** | **0.798** | **0.0%** |
| | | Ablation: w/o $L_\infty$ Clamp $\sigma=5.0$ | 0.076 | 97.4 | -0.317 | **80.0%** |
| | | Ablation: Direct Noise $\sigma=5.0$ | 0.047 | *(无有效基频)* | N/A | **100.0%** *(空)* |
| | | NaturalSpeech 3 $\sigma=5.0$ | 0.061 | 186.7 | -0.214 | **40.0%** |
| **Case 3** | Spk `1580` (女声 ~239 Hz) | Original | 1.000 | 239.1 | 1.000 | 4.3% |
| | | OpenVoice $\sigma=1.0$ | 0.459 | 312.2 | **0.920** | 8.7% |
| | | **OpenVoice $\sigma=5.0$** | **0.394** | **124.7 (-114 Hz, 跨性别变声)** | **0.960** | **4.3%** |
| | | Ablation: Direct Noise $\sigma=5.0$ | 0.008 | 143.8 | -0.316 | **100.0%** *(空)* |
| | | NaturalSpeech 3 $\sigma=5.0$ | 0.369 | 237.3 | 0.994 | 0.0% |
| **Case 4** | Spk `2094` (女声 ~260 Hz) | Original | 1.000 | 260.0 | 1.000 | 27.3% *(含方言拼写)* |
| | | **OpenVoice $\sigma=1.0$** | **0.259** | **123.7 (-136 Hz, 跨性别变声)** | **0.958** | 36.4% |
| | | OpenVoice $\sigma=5.0$ | 0.202 | 80.7 | 0.220 | 36.4% |
| | | Ablation: w/o $L_\infty$ Clamp $\sigma=5.0$ | 0.049 | 91.6 | 0.021 | **81.8%** |
| | | Ablation: Direct Noise $\sigma=5.0$ | 0.055 | 86.0 | -0.091 | **100.0%** *(空)* |
| | | NaturalSpeech 3 $\sigma=5.0$ | -0.008 | *(无有效基频)* | N/A | **100.0%** |

---

## 3. 重要现象与报告 / PPT 高光素材点

1. **【跨性别音高平移 + 语调轮廓保留的直观铁证】**
   - 在 **Case 2**（$\sigma=1.0$）中，中位基频从 `111.7 Hz` 上移到 `149.8 Hz`（音色明显改变，ECAPA 相似度跌至 `0.324`），但 **Log-F0 曲线相关性高达 `0.962` 且 WER 保持 `0.0%`**；$\sigma=5.0$ 下进一步上移至 `207.9 Hz`，相关性仍达 `0.798` 且 WER 为 `0.0%`；
   - 在 **Case 3**（$\sigma=5.0$）和 **Case 4**（$\sigma=1.0$）中，高音女声（`239~260 Hz`）甚至被差分隐私机制随机映射成了低音男声（`124~125 Hz`），而语调起伏相关性高达 **`0.958 ~ 0.960`**！这用定量数字直接证实了论文“**改变说话人身份，同时保留语义内容和韵律**”的核心宣称。
2. **【Log-Mel 频谱图上的“解耦”与“崩坏”视觉对照】**
   - 在 [case_waveform_mel_f0.png](../experiments/figures/case_waveform_mel_f0.png) 中，完整 DP-VOXLET 的语谱图与原声保持了精准的音节时间对齐与清晰共振峰结构；而无 VAE 直接加噪（第 4 行）则彻底退化为横向平直宽带噪声，音节边界全部消失。
3. **【PPT 核心镇场图推荐】**
   - 讲“为什么必须设计 DP-VAE”：放 **[tsne_embedding_manifold.png](../experiments/figures/tsne_embedding_manifold.png) Panel C**（范数 `12.3 / 8.0` vs `800` 的流形包络图，2 秒看懂）；
   - 讲“什么叫 EER 与匿名化有效”：放 **[similarity_distribution_and_roc.png](../experiments/figures/similarity_distribution_and_roc.png)**（双峰分离 → 高度重叠）；
   - 讲“语义与韵律保真”：放 **[case_waveform_mel_f0.png](../experiments/figures/case_waveform_mel_f0.png)** + 现场播放 `outputs/phase3_cases/case2_1188-133604-0017/` 原声与 $\sigma=5$ 匿名音频。
