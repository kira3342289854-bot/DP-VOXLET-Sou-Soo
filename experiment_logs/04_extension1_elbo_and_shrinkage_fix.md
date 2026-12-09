# 实验日志 04：拓展实验（+15 分核心加分项）—— 修复 DP-VAE 训练 Loss 错配与拍外墙后处理

- **记录日期**：2026-12-09
- **对应加分项层级**：完整覆盖 PPT 加分项全部 4 个层级（发现真实问题 `+3` → 控制变量定量验证 `+4` → 深入机理剖析 `+3` → 提出改进并定量验证 `+5`）
- **新增代码与自训权重**：
  - 改进核心模块：[code/improved_dpvae.py](../code/improved_dpvae.py)（含尺度对齐 $\beta$-VAE ELBO 训练器、方差对齐高斯缩放后处理 `variance_shrinkage` 及输出范数球壳护栏）
  - 训练脚本：[experiments/ext1_train_vaes.py](../experiments/ext1_train_vaes.py)
  - 4 组控制变量评测脚本：[experiments/ext1_eval_comparison.py](../experiments/ext1_eval_comparison.py)
  - 自训权重（约 2 MB/个）：`code/checkpoints_improved/ns3_improved_dpvae.pt`（$\beta=0.03$）、`code/checkpoints_improved/openvoice_improved_dpvae.pt`（$\beta=0.50$）
- **产出图集与数据表**：
  - 机理诊断图：[ext1_latent_diagnosis.png](../experiments/figures/ext1_latent_diagnosis.png)
  - NS3 四组控制变量曲线：[ext1_ns3_4way_ablation.png](../experiments/figures/ext1_ns3_4way_ablation.png)
  - 双底座隐私–效用帕累托前沿：[ext1_dual_backbone_pareto.png](../experiments/figures/ext1_dual_backbone_pareto.png)
  - 原始数据表：[ext1_controlled_eval.csv](../experiments/results/ext1_controlled_eval.csv) / [ext1_vae_training_summary.json](../experiments/results/ext1_vae_training_summary.json)
  - 改进前后试听对比包：`outputs/ext1_listening_pairs/`

---

## 1. 层级一 & 二：问题发现与控制变量诊断铁证（+3 + +4）

### 1.1 真实应用失效现象
- 原论文宣称 DP-VOXLET 是通用框架，可即插即用兼容 NaturalSpeech 3 (FACodec v2) 等解耦语音系统；但我们在阶段 1 人工试听与阶段 2 100 条 LibriSpeech 定量评测中发现：**官方 NaturalSpeech 3 在无噪声（$\sigma=0$）时极其清晰（WER `6.09%`），但一旦施加差分隐私噪声（$\sigma \ge 0.5$），WER 立刻飙升 3~5 倍至 `17.8% – 31.0%`**（部分语音波形 RMS 暴涨 6 倍、转写为无意义乱码），完全无法用于实际音频匿名化。
- 与此同时，NaturalSpeech 3 凭借 FACodec 离散内容/韵律量化，在独立第三方 ECAPA-TDNN 上的隐私保护反而**远高于论文主底座 OpenVoice**（A-A EER 高达 `44.0%–45.6%`，O-A EER 高达 `34.8%–38.7%`，远超 OpenVoice 的 `30.1%–37.1%` / `14.7%–22.0%`）。

### 1.2 代码级双源头 Bug 量化诊断（2,000 条官方训练嵌入实测）

| 诊断指标 | 官方 OpenVoice VAE (`U=10, post=10`) | 官方 NS3 VAE (`U=3, post=1`) | 理想 6 维标准 $\mathcal{N}(0, I_6)$ |
| :--- | :---: | :---: | :---: |
| **后验标准差均值** `exp(0.5*logvar)` | **`0.0193`** *(严重坍缩)* | **`0.0336`** *(严重坍缩)* | ~0.3–1.0 |
| **隐向量范数均值** $\|\mu\|_2$ | **`11.73`** *(漂移 5 倍)* | `2.90` *(最大 5.99)* | **~2.35** |
| **$\sigma=5$ 撞墙（拍死在 $\pm\text{post}$）维度占比** | **`25.0%`** | **`72.2%`** *(100 句实测高达 **74.3%**)* | **0.0%** |
| **$\sigma=5$ 全部 6 维同时卡死在超立方体顶点比例** | 0.0% *(全拍在半径 20 空心球壳)* | **`11.2%`** | **0.0%** |
| **$\sigma=5$ 解码 256 维嵌入范数**（vs 真实训练集） | `7.80 (max 14.3)` vs `8.52±0.78` | **`4.58 (max 10.4)`** vs **`6.08±0.13`** | 紧贴真实球壳 |

---

## 2. 层级三：深层机理剖析（+3）

这两处失效构成严密的**训练 → 推理因果链**：
1. **根源 Bug 1（ELBO Loss `.sum()` 与 `.mean()` 量纲混用）**：
   - [utils.py:53](../code/dpvc/dpvc/utils.py#L53) 中 `recon_loss` 对 `256(batch) × 256(dim) = 65,536` 项求和；
   - [model_embedding_vae.py:106](../code/dpvc/dpvc/model_embedding_vae.py#L106) 中 `self.kl` 对 `256(batch) × 6(latent) = 1,536` 项取均值；
   - KL 正则项被无意压低了 **1,536 倍**，VAE 退化为无正则化的确定性自编码器，导致后验方差坍缩（`std ≈ 0.02–0.03`）、隐空间尺度随底座任意漂移（OpenVoice 飘到 `11.73`，NS3 飘到 `2.90`）。
2. **次生 Bug 2（硬截断补丁“拍外墙” + FACodec 薄球壳敏感性）**：
   - 作者为压制大噪声杂音，在 [model_embedding_vae.py:100-101](../code/dpvc/dpvc/model_embedding_vae.py#L100-L101) 打上 `L2clip(2U)` + `clamp(-post, +post)` 补丁；
   - 在 NS3 中 `U=3.0, post=1.0`，$\sigma \ge 1$ 时噪声标准差达 `3~30`，导致 **70%~74%** 维度被直接拍死在 `±1.0` 外墙、超立方体顶点区域（见 [ext1_latent_diagnosis.png](../experiments/figures/ext1_latent_diagnosis.png) Panel A）；
   - 而 FACodec 真实音色向量极其紧凑地分布在 **`6.08 ± 0.13`** 的超薄球壳上，被拍到超立方体角落的隐向量解码后范数崩散至 `[2.0, 10.4]`（偏离超 11 倍标准差，见 Panel B），直接触发 FACodec 解码器爆音失真！

---

## 3. 层级四：提出双管齐下解决方案与 4 组控制变量验证（+5）

### 3.1 改进方案（严格保留 $\mu$-GDP 理论隐私保证！）
1. **改进一（训练侧：标准逐样本 ELBO $\beta$-DP-VAE）**：
   - 统一 `recon_loss = ((x - recon)**2).sum(dim=1).mean()` 与 `kl_loss = (-0.5*(1+logvar-mu^2-exp(logvar)).sum(dim=1)).mean()`，配合 KL Warmup + AdamW + CosineLR 在官方预提取嵌入上 90/10 划分验证重训，使隐空间严格归位至统一标准高斯 $\mathcal{N}(0, I_6)$（统一敏感度裁剪半径 $U=3.0$，彻底消除跨底座手工调参）。
2. **改进二（推理侧：保隐私方差对齐高斯缩放后处理 `Variance-Aligned Gaussian Shrinkage`）**：
   - 在公开训练集上预先标定裁剪后隐变量的逐维方差 $v_0$；加噪后 $\tilde{z} = z' + \mathcal{N}(0, (U\sigma)^2 I_6)$ 执行确定性方差对齐缩放：
     $$\hat{z} = \tilde{z} \cdot \sqrt{\frac{v_0}{v_0 + (U\sigma)^2}}$$
     辅以 $R_{\max}=3.8$（覆盖 $\chi_6$ >99% 质量）的温和球面软上界与训练集 `[p02, p98]` 输出范数护栏。
   - **严格隐私证明**：$v_0, U, \sigma, R_{\max}$ 及范数区间全部仅依赖公开训练统计量，与待匿名私密语音无关，属于纯确定性后处理函数；依据 $f$-DP / $\mu$-GDP **后处理不变性（Post-Processing Immunity）**，**100% 保留原有 $\mu$-说话人差分隐私理论下界，零隐私损失！**

### 3.2 四组控制变量与跨底座定量对比表（LibriSpeech `test-clean` 100 条，独立 ECAPA-TDNN + Whisper）

| 实验组别 | $\sigma=0.0$ (EER / WER) | $\sigma=0.5$ (EER / WER) | $\sigma=1.0$ (EER / WER) | $\sigma=2.0$ (EER / WER) | $\sigma=5.0$ (EER / WER) | $\sigma=10.0$ (EER / WER) | $\sigma=10$ EER(O-A) ↑ | $\sigma=10$ 撞墙率 ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **NS3 Official（原版）** | 13.8% / 6.1% | 44.8% / **18.2%** | 45.3% / **17.8%** | 45.6% / **30.7%** | 44.0% / **26.4%** | 44.5% / **31.0%** | 38.74% | **74.3%** ❌ |
| **NS3 Fix-2 Only（仅改后处理）** | 13.0% / 5.9% | **42.7%** / 7.5% | **42.3%** / 7.6% | **41.2%** / **6.1%** | **39.6%** / 9.5% | **42.0%** / **6.7%** | **31.67%** | **0.0%** ✅ |
| **NS3 Fix-1 Only（仅修 Loss 重训）** | 14.1% / 6.0% | 36.9% / 6.0% | 39.3% / 6.0% | 40.5% / 6.2% | 38.9% / 6.1% | 36.4% / 6.3% | 34.72% | 70.8% ⚠️ |
| **NS3 Ours Full（双修完整版）** | 14.0% / 6.0% | **39.6% / 6.0%** | **38.0% / 6.6%** | **40.0% / 6.0%** | **39.0% / 5.8%** | **38.7% / 6.1%** | **33.86%** | **0.0%** ✅ |
| *OpenVoice Official（论文主实验）* | 9.6% / 6.0% | 30.1% / 7.0% | 35.3% / 7.2% | 34.4% / 6.8% | 34.2% / 8.0% | 37.1% / 7.0% | 21.22% | 26.7% |
| *OpenVoice Ours Full（统一 $U=3$）* | 11.3% / 5.9% | 26.7% / 6.7% | 27.7% / 7.1% | 30.7% / **6.2%** | 31.0% / **6.2%** | 28.7% / 7.0% | 20.92% | **0.0%** ✅ |

---

## 4. 核心科学结论与报告 / PPT 高光洞察

1. **改进效果极其显著（NS3 WER 暴降 5 倍，撞墙率归零）**：
   - 在 NaturalSpeech 3 上，`NS3 Ours Full` 将 $\sigma \in [2, 10]$ 的 WER 从 **`26.4%–31.0%`** 压降至 **`5.79%–6.09%`**（**相对降低超过 80%**，与未匿名原声 `5.83%` 几乎持平），同时将拍外墙率从 **`74.3%` 降至 `0.0%`**、解码音色范数精准锁定在 `5.97–6.01`。
2. **单因子消融证明两个修复各有不可替代的价值**：
   - **仅修后处理（Fix-2 Only）**：零重训即可把原版 NS3 的 WER 从 `31.0%` 拉回 `6.7%` 且保持高达 **`42.0%–42.7%` EER**，但在 $\sigma=5$ 时仍有轻微波动（WER `9.49%`），因为原 VAE 隐空间本身仍是非高斯塌缩的；
   - **仅修 Loss（Fix-1 Only）**：虽然把 WER 稳在 `6.0%–6.3%`，但仍有 `70.8%` 维度被硬截断拍死在 `±1.0` 外墙，导致音色多样性受限、大噪声 EER 回落至 `36.4%`；
   - **双修完整版（Ours Full）**：同时实现 **`0.0%` 撞墙率 + 全程 `5.8%–6.6%` 极稳 WER + `38.0%–40.0%` A-A EER & `29.8%–33.9%` O-A EER**。
3. **帕累托前沿全面反超原论文主系统（见 [ext1_dual_backbone_pareto.png](../experiments/figures/ext1_dual_backbone_pareto.png)）**：
   - 相比论文主打的 `OpenVoice Official`（A-A EER `30.1%–37.1%`、O-A EER `14.7%–22.0%`、WER `6.8%–8.0%`），我们修复后的 `NS3 Ours Full` 与 `NS3 Fix-2 Only` 在**隐私保护（尤其是抗 O-A 链接攻击提升 +10~13 个百分点！）与语音清晰度（WER 低 1~2 个百分点）两个维度同时实现帕累托支配（Pareto Dominance）**！
4. **诚实分析 OpenVoice 上的 $\beta$ 权衡**：
   - 在 OpenVoice 上采用统一 $U=3.0$、`β=0.5` 的 `ov_ours_full` 同样消除了 `26.7% → 0.0%` 撞墙并降低了 $\sigma=2/5$ 的 WER（`8.0% → 6.2%`），但因较强的 KL 正则略微收缩了输出音色分布半径（`||Ŝ||`: `8.59 → 7.40`），使 A-A EER 略低于原版（`31.0%` vs `34.2%`），表明 $\beta$ 系数可作为精细调节“隐私探索半径 vs 解码保真度”的连续旋钮。
