# DP-VOXLET: Provable Speaker Anonymization — 课程复现、深度改进与全栈系统

> **《语音识别与合成》课程大作业**（**开源论文路线**；经助教确认合讲的姐妹**真非开源从零复现项目**见 👉 **[VSMask-v2-Sou-Soo](https://github.com/kira3342289854-bot/VSMask-v2-Sou-Soo)**）  
> **原论文**：*DP-VOXLET: Provable Speaker Anonymization for Disentangled Speech Representations*（`arXiv:2608.30969`）  
> **华为云 HTTPS 在线系统（24h 常驻，支持浏览器现场录音与野生音频上传）**：  
> - **DP-VOXLET 独立站**：https://119.3.239.200/dp-voxlet/ （Swagger API：https://119.3.239.200/dp/docs ）  
> - **双论文统一导航门户**：https://119.3.239.200/  
> **模型权重云端发布页（GitHub Releases `v1.0-weights`）**：https://github.com/kira3342289854-bot/DP-VOXLET-Sou-Soo/releases/tag/v1.0-weights

本项目完整复现了 DP-VOXLET 在两种语音转换模型上的推理与理论/定量验证体系，修复了官方仓库阻塞运行的工程缺陷，针对迁移至离散编解码模型时的合成失真、全局敏感度核算偏差与多句嵌入平均验证问题提出了 **两项深度拓展改进**，并构建了零外部 CDN 依赖的 **Web 交互前端 + 标准 REST API + 华为云 HTTPS 常驻部署系统**。

---

## 一、模型权重上传与云端下载声明（助教运行必读）

严格遵循课程大作业 PPT（Slide 4）*“提交至 GitHub 并确保可以运行，对应权重上传至云盘并在 README 里面声明链接”* 的要求，本项目全部模型权重采取 **「轻量自研权重随 Git 直接内置 + 大体积骨干权重托管于 GitHub Releases 云端存储与 HF 国内镜像一键拉取」** 双重保障：

1. **已直接内置于 GitHub 仓库的权重（克隆即有，共 8.62 MB）**：
   - `code/checkpoints_improved/ns3_improved_dpvae.pt`（2.16 MB，本文拓展一重训标准 $\beta$-DP-VAE · NS3 底座）
   - `code/checkpoints_improved/openvoice_improved_dpvae.pt`（2.16 MB，本文拓展一重训标准 $\beta$-DP-VAE · OpenVoice 底座）
   - `code/dpvc/dpvc/naturalspeech3_embedding_vae.pt` & `openvoice_embedding_vae.pt`（各 2.15 MB，原论文官方预训练 VAE）
2. **大体积预训练骨干与评测模型权重（共 638.8 MB，已打包上传至 GitHub Releases `v1.0-weights` 云端存储）**：
   - **一键自动下载与校验命令（推荐，内置国内 `hf-mirror.com` 与 GitHub Release 国内代理自动回退）**：
     ```bash
     python deploy/download_weights.py --china-mirror
     # 或直接指定从本仓库 GitHub Releases 云端归档包拉取：
     python deploy/download_weights.py --from-release --china-mirror
     ```
   - **云端权重包直链清单**（发布页：https://github.com/kira3342289854-bot/DP-VOXLET-Sou-Soo/releases/tag/v1.0-weights ）：

| 云端归档包 / 权重模块 | 体积 | 包含模型与放置说明 | 云端直接下载链接 |
| :--- | :---: | :--- | :--- |
| `dp_voxlet_openvoice_ecapa_vae.tar.gz` | ~195 MB | `OpenVoice v2` 音色转换器（125.2 MB）+ `SpeechBrain ECAPA-TDNN` 声纹验证器（84.9 MB）+ 4 个 `DP-VAE` 权重 | [点击下载 (GitHub Release)](https://github.com/kira3342289854-bot/DP-VOXLET-Sou-Soo/releases/download/v1.0-weights/dp_voxlet_openvoice_ecapa_vae.tar.gz) |
| `dp_voxlet_ns3_facodec_v2.tar.gz` | ~395 MB | `NaturalSpeech 3 FACodec v2` 离散解耦编解码器（`encoder` 16.3 MB + `decoder` 412.4 MB） | [点击下载 (GitHub Release)](https://github.com/kira3342289854-bot/DP-VOXLET-Sou-Soo/releases/download/v1.0-weights/dp_voxlet_ns3_facodec_v2.tar.gz) |
| `faster-whisper (base.en)` | ~145 MB | 词错率（WER）评测与前端实时转写模型（运行 `download_weights.py` 时经 `hf-mirror.com` 自动缓存） | 自动拉取 |

---

## 二、对照课程大作业 PPT 评分细则完成度矩阵（100 分 + 15 分加分项）

| 课程评分模块（源自官方 PPT Slide 2–5） | 分值 | 本项目对应实现与交付物定位 |
| :--- | :---: | :--- |
| **1. 论文核心方法正确复现 + 野生音频输入输出** | **25 分** | 修复上游 AWS S3 404 死链与 `<5s` 短语音 VAD 崩溃；实现任意野生音频统一推理 CLI [`code/run_anonymize.py`](code/run_anonymize.py)（支持两种语音转换模型、$\sigma \leftrightarrow \mu$ 换算与 3 种消融模式） |
| **2. 实验结果验证** | **10 分** | 完整复现理论 EER 下界（Figure 1）、LibriSpeech 200 句 6 档噪声主实验（19,900 验证对）及 100 句三模式核心模块消融（[`experiments/evaluate_eer_wer.py`](experiments/evaluate_eer_wer.py)、[`experiments/results/`](experiments/results/)） |
| **3. 案例可视化与结果分析** | **10 分** | 产出 13 幅 300-DPI 诊断与对比图（t-SNE 流形、余弦双峰与 ROC、PyWORLD 波形/基频/梅尔语谱四联图等，见 [`experiments/figures/`](experiments/figures/)）及男女声多模式对比试听样例 |
| **4. 接入系统前端** | **10 分** | 零外部 CDN 依赖的 FastAPI + 原生模块化前端（[`frontend/`](frontend/)），支持任意音频上传、浏览器麦克风 PCM 录音、4 模式切换、实时隐私下界解算、ECAPA 声纹打分与语谱可视化 |
| **5. 整套模型部署至华为云平台** | **10 分** | 已常驻部署于华为云 ECS（https://119.3.239.200/dp-voxlet/ ），配置 Nginx SSL/TLS HTTPS 反向代理与 `systemd` 开机自启守护，附一键云部署脚本 [`deploy/`](deploy/) |
| **6. 撰写规范 README 文档** | **5 分** | 本文档 + 6 篇完整实验日志 [`experiment_logs/`](experiment_logs/) + 云部署手册 [`deploy/README_HUAWEICLOUD.md`](deploy/README_HUAWEICLOUD.md) |
| **7. 项目报告与 9 分钟汇报 PPT** | **30 分** | **26 页图文并茂项目研究报告** [`report/语音识别与合成大作业项目报告_双论文复现与深度拓展.pdf`](report/语音识别与合成大作业项目报告_双论文复现与深度拓展.pdf) + **27 页答辩 PPT 与 9 分钟讲稿** [`slides/`](slides/) |
| **加分项层级 1：发现真实场景下问题** | **+3 分** | ① 迁移至离散语音编解码模型 NaturalSpeech 3 后语音出现明显失真（WER 上升至 `26.43%–30.97%`）；② 同一说话人发布多句匿名语音（$K=5$）时经说话人嵌入均值聚合后等错误率明显下降（OpenVoice EER 降至 `4.67%`） |
| **加分项层级 2：控制变量定量实验证明** | **+4 分** | ① 2,000 条真实嵌入潜空间分布统计证实 NS3 发生 `73.3%–74.3%` 截断边界聚集；② 基于 6 个基频统计特征的说话人分类实验证实剥离音色后仍有 `18%–20%` 身份识别率（随机猜测 `10%`） |
| **加分项层级 3：挖掘失效背后的物理/数学机理** | **+3 分** | ① 源码审计定位 `dpvc/utils.py` 中 `.sum()/.mean()` 混用致 KL 正则隐式缩小 $1536\times$ 及区间硬截断引发的边界聚集；② 数学核查发现原文误以球半径 $U$ 代替直径 $2U$ 致全局敏感度低估两倍 |
| **加分项层级 4：提出并验证改进方案明显改善** | **+5 分** | ① **拓展一**：统一 $\beta$-ELBO 尺度重训 + 先验方差匹配线性缩放，边界截断比例归零、NS3 WER 降至 **`5.79%`**，可懂度与匿名性均优于原版 OpenVoice；② **拓展二**：严格 $2U$ 口径前置半音尺度 **DP-Pitch** 正交组合，将 $K=3/5$ 多语句平均验证 EER 提升至 **`26.67% / 13.67%`**（近 $3\times$） |

---

## 三、核心实验结果速览

### 1. 基础复现与两项拓展定量汇总（LibriSpeech `test-clean` · ECAPA-TDNN + Whisper `base.en`）

| 实验配置 | 评测规模 | 边界饱和率 ↓ | $\sigma=5$ A-A EER ↑ | $\sigma=5$ O-A EER ↑ | $\sigma=5$ WER ↓ | $K=5$ 多句聚合 EER ↑ | 核心结论 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 未匿名原始语音（Original） | 200 句 | — | 1.32% | 1.32% | 5.83% | — | 原始清晰度与声纹基线 |
| 原论文主系统：OpenVoice v2（官方） | 200 句 | 26.17% | 34.48% | 20.05% | 7.16% | **4.67%** | 单句有效，$K=5$ 多句嵌入平均后 EER 明显下降 |
| 消融一：去除 $\pm 1$ 区间截断（OpenVoice） | 100 句 | — | 47.40% | 38.88% | 42.42% | — | 离群噪声越界致音质恶化 |
| 消融二：去除 6 维 VAE 直接加噪 | 100 句 | — | 51.18% | 45.78% | 100.24% | — | 57% 空转写，退化为电子杂音 |
| NaturalSpeech 3（官方原版权重 + 硬截断） | 100 句 | **73.33%** | 44.02%* | 37.22%* | **26.43%** | — | KL 权重缩小 $1536\times$ 与区间硬截断致合成失真 |
| **拓展一：NS3 + ELBO 修复 + 方差匹配缩放** | 100 句 | **0.00%** | **39.00%** | **32.56%** | **5.79%** | 12.00% | **合成失真消除，清晰度与匿名性均优于 OpenVoice** |
| **拓展二：NS3 + 拓展一 + 严格 $2U$ DP-Pitch** | 100 句 | **0.00%** | **40.71%** | **34.78%** | **9.79%** | **13.67%** | **严格满足 $2U$ 组合理论下界，$K=5$ 抗聚合提升近 $3\times$** |

> 指标说明：**EER（等错误率）越高越安全**（理想上限 50%）；**WER（词错误率）越低越清晰**。

### 2. 代表性可视化图表

| 基础复现与三模式消融 | 拓展一：四组控制变量消融与隐私–可懂度权衡曲线 | 拓展二：基频特征识别率与多语句嵌入平均验证曲线 |
| :---: | :---: | :---: |
| ![复现与消融](report/figures/fig02_dpvox_repro.png) | ![拓展一结果](report/figures/fig04_dpvox_ext1_results.png) | ![拓展二结果](report/figures/fig05_dpvox_ext2_multiutt.png) |

---

## 四、快速开始（助教三步本地验收指南）

### 第一步：创建环境并安装依赖（Python 3.10 + Conda/Miniforge）

```bash
git clone https://github.com/kira3342289854-bot/DP-VOXLET-Sou-Soo.git
cd DP-VOXLET-Sou-Soo

conda create -n dp-voxlet python=3.10 ffmpeg pyworld einops -c conda-forge -y
conda activate dp-voxlet

# GPU 环境（CUDA 12.4，推荐）
pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu124
# 若为无显卡纯 CPU 环境，请改为：
# pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cpu

pip install -r deploy/requirements_cloud.txt
pip install --no-deps git+https://github.com/myshell-ai/OpenVoice.git
pip install --no-deps ns3_codec==0.2.2 speechbrain==1.1.2
pip install -e ./code/dpvc --no-deps
```

### 第二步：一键下载并校验全部模型权重

```bash
python deploy/download_weights.py --china-mirror
```

### 第三步：运行野生音频保护 CLI、Web 前端或自动化验收测试

#### 方式 A：对任意野生测试音频一键执行匿名化保护（输入 $\to$ 输出完整流程）
```bash
# 1. 推荐模式：使用修复后的 NaturalSpeech 3 + 拓展一（高清低词错率）
python code/run_anonymize.py \
  --input code/dpvc/examples/wavs/example1.wav \
  --output outputs/demo_ns3_improved.wav \
  --backend naturalspeech3 --sigma 5.0 --seed 42

# 2. 原论文基线：使用 OpenVoice v2 匿名化任意音频（支持 .wav/.mp3/.m4a/.flac）
python code/run_anonymize.py \
  --input code/dpvc/examples/wavs/example1.wav \
  --output outputs/demo_ov_sigma5.wav \
  --backend openvoice --sigma 5.0 --seed 42
```

#### 方式 B：启动交互式 Web 前端与标准 REST API
```bash
uvicorn server:app --app-dir frontend --host 0.0.0.0 --port 8000
```
浏览器访问 **`http://127.0.0.1:8000`**（Swagger 接口文档：`http://127.0.0.1:8000/docs`）。也可直接运行端到端自动化冒烟测试验证全部 4 种模式与接口：
```bash
python frontend/test_api.py
```

#### 方式 C：一键复现论文与拓展实验脚本
```bash
python experiments/plot_figure1_theory.py               # Figure 1 μ-GDP 理论下界曲线
python experiments/evaluate_eer_wer.py                  # LibriSpeech 200 句主实验与消融评测
python experiments/visualize_cases.py                   # t-SNE / ROC / PyWORLD F0 波形语谱可视化
python experiments/ext1_train_vaes.py                   # 拓展一：标准 β-ELBO DP-VAE 重新训练
python experiments/ext1_eval_comparison.py              # 拓展一：2×2 控制变量消融与两种转换模型对比
python experiments/ext2_prosody_leakage_and_dppitch.py  # 拓展二：基频特征分类、多语句嵌入平均验证与 DP-Pitch
```

---

## 五、项目目录结构

```text
01_DP-VOXLET/
├── README.md                          # 项目总览、云端权重声明、评分细则映射与快速运行指南
├── paper/DP-VOXLET_2608.30969.pdf     # DP-VOXLET 原论文 PDF
├── code/
│   ├── dpvc/                          # 官方推理核心（已修复 HF 镜像拉取与 <5s 短音频 VAD 崩溃）
│   ├── checkpoints_improved/          # 拓展一自训标准 β-DP-VAE 权重（仓库直接内置，共 4.32 MB）
│   ├── improved_dpvae.py              # 拓展一：标准 ELBO β-DP-VAE 与零隐私损耗方差对齐缩放
│   ├── dp_pitch.py                    # 拓展二：严格 2U 敏感度半音域 DP-Pitch 与高斯正交组合
│   └── run_anonymize.py               # 任意野生音频统一命令行推理引擎
├── experiments/                       # 定量复现、拓展诊断/消融脚本、13 幅高清图与 CSV/JSON 结果
├── frontend/                          # 零外部 CDN 的 FastAPI 后端、冷瓷极简交互前端与 test_api.py
├── deploy/                            # 一键权重拉取 download_weights.py 与华为云 HTTPS/systemd 套件
├── experiment_logs/                   # 01~06 全阶段一手实验与工程排坑记录
├── report/                            # 正式定稿 26 页图文并茂项目研究报告（PDF + LaTeX + Markdown + figures/）
└── slides/                            # 正式定稿 27 页验收答辩 PPT（PDF + PPTX + 9 分钟口播讲稿与问答库）
```
