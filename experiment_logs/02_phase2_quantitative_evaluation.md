# 实验日志 02：阶段 2 理论下界复现、LibriSpeech 定量评测（EER/WER）与消融实验

- **记录日期**：2026-12-09
- **实验阶段**：阶段 2（理论下界复现与定量实验验证）
- **运行环境**：Windows x86_64 | RTX 4060 Laptop 8 GB | `dp-voxlet`（Python 3.10.22 + PyTorch 2.5.1+cu124）
- **评测数据**：官方 **LibriSpeech `test-clean`** 平衡子集
  - 主实验：20 位说话人 × 10 条 = **200 条语音**（19,900 个验证对：900 同说话人对 + 19,000 异说话人对），清单见 [librispeech_subset_manifest.json](../experiments/results/librispeech_subset_manifest.json)
  - 消融与跨底座实验：10 位说话人 × 10 条 = **100 条语音**（4,950 个验证对）
- **评测模型**：
  - **独立第三方声纹验证（ASV）**：VPC 2024 同款架构 `speechbrain/spkrec-ecapa-voxceleb`（192 维 ECAPA-TDNN，CUDA）
  - **自动语音识别（ASR）**：`faster-whisper base.en`（CUDA FP16）+ `jiwer 4.0.0` 标准英文规范化 WER
- **关联脚本与原始数据**：
  - [experiments/plot_figure1_theory.py](../experiments/plot_figure1_theory.py) → [figure1_theory_bounds.csv](../experiments/results/figure1_theory_bounds.csv)
  - [experiments/evaluate_eer_wer.py](../experiments/evaluate_eer_wer.py) → [phase2_main_openvoice.csv](../experiments/results/phase2_main_openvoice.csv)、[phase2_ablation.csv](../experiments/results/phase2_ablation.csv)、[phase2_ns3_comparison.csv](../experiments/results/phase2_ns3_comparison.csv)
  - 预存嵌入（供阶段 3 t-SNE 可视化）：[phase2_embeddings_for_tsne.npz](../experiments/results/phase2_embeddings_for_tsne.npz)

---

## 1. 核心实测数据

### 1.1 理论下界复现（对应论文 Figure 1）

按 $\mu$-GDP 定义 $G_\mu(\alpha) = \Phi(\Phi^{-1}(1-\alpha) - \mu)$，解析求得精确 EER 理论下界 $\text{EER}_{\min}(\mu) = \Phi(-\mu/2)$（图像见 [figure1_eer_lower_bound.png](../experiments/figures/figure1_eer_lower_bound.png)）：

| 噪声档位 $\sigma$ | 论文约定 $\mu=1/\sigma$ | 理论下界（论文口径） | 严格 $2U$ 敏感度 $\mu=2/\sigma$ | 理论下界（严格 $2U$ 口径） |
| :---: | :---: | :---: | :---: | :---: |
| `0.0` | $\infty$ | 0.00% | $\infty$ | 0.00% |
| `0.2` | 5.0 | 0.62% | 10.0 | 0.00% |
| `0.5` | 2.0 | 15.87% | 4.0 | 2.28% |
| `1.0` | 1.0 | 30.85% | 2.0 | 15.87% |
| `2.0` | 0.5 | 40.13% | 1.0 | 30.85% |
| `5.0` | 0.2 | 46.02% | 0.4 | 42.07% |
| `10.0` | 0.1 | 48.01% | 0.2 | 46.02% |

---

### 1.2 主实验复现：OpenVoice v2 在 LibriSpeech 200 条语音上的隐私与效用（对应论文 Figure 3）

图像见 [figure3_eer_wer_reproduction.png](../experiments/figures/figure3_eer_wer_reproduction.png)：

| 实验设定 | $\mu$（论文口径） | 理论 EER 下界 | 复现 EER (A-A) ↑ | 复现 EER (O-A) ↑ | 复现 EER (5-Fold 白化) ↑ | 论文 Fig.3 EER | 复现 WER ↓ | 论文 Fig.3 WER | 空转写率 | 同人/异人余弦 (A-A) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Original (未匿名)** | — | 0.00% | **1.32%** | 1.32% | 0.89% | — | **5.83%** | — | 0.0% | 0.6789 / 0.0943 |
| **$\sigma=0.0$** | $\infty$ | 0.00% | **10.78%** | 7.61% | 8.11% | 4.6% | **5.62%** | 3.0% | 0.0% | 0.6254 / 0.2970 |
| **$\sigma=0.5$** | 2.0 | 15.87% | **30.34%** | 16.28% | 26.20% | 34.0% | **6.59%** | 2.8% | 0.0% | 0.3699 / 0.2282 |
| **$\sigma=1.0$** | 1.0 | 30.85% | **34.43%** | 21.00% | 31.67% | 37.3% | **6.56%** | 3.1% | 0.0% | 0.3216 / 0.2130 |
| **$\sigma=2.0$** | 0.5 | 40.13% | **35.99%** | 22.28% | 32.89% | 36.8% | **6.80%** | 3.3% | 0.0% | 0.3161 / 0.2094 |
| **$\sigma=5.0$** | 0.2 | 46.02% | **34.48%** | 20.05% | 30.13% | 39.2% | **7.16%** | 3.5% | 0.0% | 0.3345 / 0.2255 |
| **$\sigma=10.0$** | 0.1 | 48.01% | **36.44%** | 20.94% | 31.57% | 41.2% | **7.07%** | 3.4% | 0.0% | 0.3369 / 0.2289 |

- **推理速度**：预提取原嵌入后，200 条语音每档平均单条仅 **0.22 ~ 0.28 秒**。
- **WER 基准说明**：`faster-whisper base.en` 在未匿名原声上的基准 WER 为 `5.83%`（VPC 2024 使用更重的专用 LibriSpeech ASR 模型基准为 `3.0%`）；关键在于 **相对增量（$\Delta\text{WER}$）**：从原声到 $\sigma=10$，WER 仅微增 **+1.24 个百分点**（`5.83% → 7.07%`），全程 **0% 崩溃/空转写**，与论文“WER 几乎不随大噪声恶化”的结论高度吻合。

---

### 1.3 核心消融实验：DP-VAE 与 $L_\infty$ 截断的作用（OpenVoice v2, 100 条语音）

图像见 [ablation_comparison.png](../experiments/figures/ablation_comparison.png)：

| 模式 | $\sigma$ | EER (A-A) ↑ | EER (O-A) ↑ | WER ↓ | 空转写率 | 核心表现 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Full DP-VOXLET**（6 维 VAE + $L_\infty$ 截断） | `1.0` | 35.33% | 21.86% | **7.16%** | 0.0% | 隐私与清晰度兼得 |
| **Full DP-VOXLET** | `2.0` | 34.44% | 22.00% | **6.80%** | 0.0% | 隐私与清晰度兼得 |
| **Full DP-VOXLET** | `5.0` | 34.24% | 20.68% | **8.00%** | 0.0% | 大噪声下依然稳定清晰 |
| **w/o $L_\infty$ Clamping**（有 VAE，去后处理截断） | `1.0` | 38.00% | 21.33% | 12.77% | 0.0% | 效用开始明显退化 |
| **w/o $L_\infty$ Clamping** | `2.0` | 43.33% | 33.56% | 15.63% | 0.0% | WER 翻倍 |
| **w/o $L_\infty$ Clamping** | `5.0` | 47.40% | 38.88% | **42.42%** | 2.0% | **大噪声下严重失真（WER 暴涨 5 倍）** |
| **w/o VAE (`direct_noise`)**（直接对 256 维嵌入加噪） | `1.0` | 47.11% | 42.29% | **68.20%** | 6.0% | 几乎不可懂 |
| **w/o VAE (`direct_noise`)** | `2.0` | 47.80% | 43.33% | **93.91%** | 23.0% | 彻底乱码 |
| **w/o VAE (`direct_noise`)** | `5.0` | 51.18% | 45.78% | **100.24%** | **57.0%** | **57% 音频完全静默/乱码** |

---

### 1.4 跨底座横向定量对比：OpenVoice v2 vs NaturalSpeech 3 (FACodec v2)（100 条语音）

图像见 [backbone_openvoice_vs_ns3.png](../experiments/figures/backbone_openvoice_vs_ns3.png)：

| $\sigma$ | OpenVoice EER (A-A) | NS3 EER (A-A) | OpenVoice EER (O-A) | NS3 EER (O-A) | OpenVoice WER ↓ | NS3 WER ↓ | NS3 空转写率 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.0` | 10.78% | 13.78% | 7.61% | 16.60% | 5.62% | **6.09%** | 0.0% |
| `0.5` | 30.34% | **44.82%** | 16.28% | **34.83%** | **6.59%** | 24.88% | 0.0% |
| `1.0` | 34.43% | **45.33%** | 21.00% | **34.78%** | **6.56%** | 18.56% | 1.0% |
| `2.0` | 35.99% | **45.56%** | 22.28% | **38.00%** | **6.80%** | 30.37% | 0.0% |
| `5.0` | 34.48% | **44.02%** | 20.05% | **37.22%** | **7.16%** | 28.40% | 1.0% |
| `10.0` | 36.44% | **44.53%** | 20.94% | **38.74%** | **7.07%** | **31.26%** | 2.0% |

---

## 2. 重要现象与深度机理分析

1. **【核心现象 1】大噪声区间（$\sigma \ge 2.0$）实测 EER 出现平台期且低于理论下界——直接暴露了论文 Assumption 1（不完美解耦）的现实天花板！**
   - 在 $\sigma = 0.5, 1.0$ 时，复现 EER (A-A)（30.34%、34.43%）与论文 Figure 3（34.0%、37.3%）均**高于**理论下界（15.87%、30.85%）；
   - 但当 $\sigma \ge 2.0$ 时，理论下界继续攀升至 `40.1% → 46.0% → 48.0%`，而**无论是我们的复现（平台在 ~36%）还是原论文自身（36.8% ~ 41.2%）都出现了明显饱和、低于理论下界**；同时 `EER (O-A)` 停留在 **20%–22%**，5 折白化适应后 `EER (A-A)` 进一步被压回 **30%–33%**。
   - **机理原因**：OpenVoice 的语义内容通道 $C$ 并非 100% 说话人无关（不满足论文 Assumption 1），原始语音的**基频轮廓（F0/音高）、语速节奏、发音习惯**仍通过 $C$ 泄漏给了合成语音；当说话人嵌入 $S$ 的随机化达到饱和后，攻击者依然能借由残余韵律特征实现高于随机猜测的识别。
2. **【核心现象 2】消融实验以压倒性数字验证了论文 Section 3 两个工程设计的必要性**
   - 直接对 256 维声纹向量加噪（`direct_noise`）在 $\sigma=1$ 时 WER 就暴涨至 **68.2%**，$\sigma=5$ 时达 **100.2%**（57% 音频完全听不出人声），所谓“51% EER”只是因为输出变成了纯噪音；
   - 加入 6 维 DP-VAE 但去掉 $L_\infty$ 截断（`no_clamp`），$\sigma=5$ 时 WER 仍高达 **42.4%**；
   - 只有 **DP-VAE + $L_\infty$ 截断** 联合使用，才能在 $\sigma=5$ 时把 WER 牢牢压在 **8.0%**，真正做到“高隐私 + 高可用”。
3. **【核心现象 3】OpenVoice v2 vs NaturalSpeech 3 揭示了“解耦彻底度 vs 隐空间解码稳定性”的本质权衡**
   - 阶段 1 人工试听发现 NS3 听不清，本阶段 100 条语音定量数据彻底证实了该现象：**NS3 在 $\sigma=0$ 时极清晰（WER 6.09%），但一旦加噪（$\sigma \ge 0.5$）WER 立刻跳升 4~5 倍至 18.6%–31.3%**；
   - 惊人的是，在独立第三方 ECAPA-TDNN 下，**NS3 的真实隐私 EER（44.0%–45.6%）反而比 OpenVoice（30.3%–36.4%）高出近 10 个百分点**！（这也印证了阶段 1 的判断：不能仅看 FACodec 内部余弦 0.89 就误以为它没变声！）
   - **深层机理**：FACodec 显式把内容与韵律做了离散 VQ 量化，信息瓶颈更强、残余声纹泄漏更少（所以 EER 高达 45%）；但官方配置的 NS3 DP-VAE + `post_clip_threshold=1.0` 在加噪后容易落入解码器分布外角落，导致波形失真、WER 恶化。
4. **【核心现象 4】6 维 VAE 瓶颈本身的隐式匿名化贡献**
   - $\sigma=0.0$（零隐私噪声）时，OpenVoice 仅过一次 6 维 VAE 重建就使 EER 从 `1.32%` 升至 `10.78%`（NS3 从 `1.32%` 升至 `13.78%`），说明低维自编码瓶颈天然平滑了一部分细粒度声纹特征，且不损伤 WER（OpenVoice $\sigma=0$ WER 甚至为 `5.62%`）。

---

## 3. 可直接用于报告 / PPT 的素材点

- **PPT“核心复现结果”页**：直接放 [figure1_eer_lower_bound.png](../experiments/figures/figure1_eer_lower_bound.png) + [figure3_eer_wer_reproduction.png](../experiments/figures/figure3_eer_wer_reproduction.png)，突出“实测曲线与论文 Figure 3 趋势一致，EER 从 1.32% 跃升至 36.44%，WER 增幅仅 ~1.2%”。
- **PPT“消融验证”页**：直接放 [ablation_comparison.png](../experiments/figures/ablation_comparison.png)（`7.2%` vs `42.4%` vs `100.2%` 的 WER 柱状对比极其震撼，10 秒讲清 DP-VAE 和 $L_\infty$ 截断的价值）。
- **报告“结果分析、局限与思考”高分段落**：
  1. 结合图 [figure3_eer_wer_reproduction.png](../experiments/figures/figure3_eer_wer_reproduction.png) 指出高 $\sigma$ 下实测 EER 低于理论下界的原因（Assumption 1 不完美解耦导致韵律/F0 残余泄漏）；
  2. 结合图 [backbone_openvoice_vs_ns3.png](../experiments/figures/backbone_openvoice_vs_ns3.png) 对比 OpenVoice（稳效用、略多泄漏）与 NaturalSpeech 3（高隐私、大噪声下 WER 崩坏），指出“通用框架迁移到不同 VC 底座时必须重新校准 VAE 隐空间与截断边界”。

---

## 4. 后续拓展 / 加分项储备线索（待基础主线完成后可随时启动）

1. **拓展候选 A（修复 NaturalSpeech 3 的高隐私-低效用失衡）**：已知 NS3 隐私 EER 高达 **45%**（远超 OpenVoice 的 36%），只要通过分布感知球面截断/重训 NS3 DP-VAE 把它的 WER 从 ~30% 压回 ~8%，就能同时超越原论文 OpenVoice 的 EER（41.2%）且保持高可懂度！
2. **拓展候选 B（缓解 OpenVoice 的高 $\sigma$ 韵律/内容泄漏）**：针对 OpenVoice 在 $\sigma \ge 2$ 时 EER 停滞在 ~36%（O-A 仅 ~21%）的瓶颈，结合轻量差分隐私基频（F0）偏移扰动，突破内容通道的韵律泄漏天花板。
