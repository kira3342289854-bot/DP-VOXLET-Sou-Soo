# DP-VOXLET: Provable Speaker Anonymization — 课程复现、深度改进与全栈系统

> 《语音识别与合成》课程大作业（**开源重点选题**；姐妹无源码项目见 [VSMask-v2-Sou-Soo](https://github.com/kira3342289854-bot/VSMask-v2-Sou-Soo)）  
> 论文：**DP-VOXLET: Provable Speaker Anonymization for Disentangled Speech Representations**（`arXiv:2608.30969v1`）  
> 官方参考仓库：`uvm-plaid/dpvc`（仅提供核心推理代码与两个预训练 VAE 权重，不含评测、可视化、前端与云部署）  
> **华为云在线演示**：https://119.3.239.200/dp-voxlet/ （支持 HTTPS 浏览器录音与在线上传处理；Swagger 文档：https://119.3.239.200/dp/docs ；双项目入口：https://119.3.239.200/ ）

本项目不仅完整复现了 DP-VOXLET 的双底座推理与理论/定量验证体系，还针对官方代码与论文理论假设中的深层缺陷，提出了 **两项系统级拓展改进（拓展 1 + 拓展 2）**，并构建了开箱即用的 **Web 交互前端 + 标准 REST API + 华为云一键部署套件**。

---

## 核心成果速览

### 1. 基础复现 + 双线深度拓展定量总表（LibriSpeech `test-clean` · ECAPA-TDNN + Whisper `base.en`）

| 实验阶段 / 系统配置 | 评测规模 | $\sigma=1$ EER (A-A) ↑ | $\sigma=5$ EER (A-A) ↑ | $\sigma=5$ EER (O-A) ↑ | $\sigma=5$ WER ↓ | $K=5$ 聚合攻击 EER ↑ | 核心结论 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **原始音频（无保护）** | 200 条 | 1.32% | 1.32% | 1.32% | 5.83% | 0.00% | 基线清晰度与极易识别声纹 |
| **原论文主系统：OpenVoice v2（官方）** | 200 条 | 33.42% | 36.44% | 22.28% | 7.16% | **4.67%** ⚠️ | 单句有效，但 $K=5$ 多句聚合直接击穿 |
| **消融：去 $L_\infty$ 截断（OpenVoice）** | 100 条 | 36.68% | 35.12% | 23.09% | 42.44% | — | 验证截断对维持音质的关键作用 |
| **消融：无 VAE 直接加噪（OpenVoice）** | 100 条 | 38.07% | 38.07% | 43.24% | 100.21% | — | 57% 空转写，退化为宽带噪音 |
| **官方第二底座：NS3 FACodec（官方）** | 100 条 | 44.36% | 45.64% | 41.32% | **31.02%** ⚠️ | — | 74.3% 维度拍死外墙，音质崩坏不可用 |
| **🚀 拓展 1：NS3 + 重训 $\beta$-DP-VAE + 方差缩放** | 100 条 | 38.01% | **39.56%** | **33.89%** | **6.10%** ✅ | 11.33% | 撞墙率 **0.0%**，WER 暴降 5 倍，双维反超原论文 OpenVoice |
| **🛡️ 拓展 2：NS3 + 拓展 1 + 严格 $2U$ DP-Pitch** | 100 条 | **40.71%** | **40.71%** | **34.78%** | **9.5%~10.9%** | **13.67%** ✅ | 覆盖 $\sigma=1,2,5$ 严格 $2U$ 组合下界；$K=5$ 抗聚合近 **3×** 于原论文 |

> 指标说明：**EER（等错误率）越高越安全**（理想上限 50%，代表声纹攻击者只能瞎猜）；**WER（词错误率）越低越清晰**（接近原始音频 5.83%）。

### 2. 核心可视化结果

| Figure 3 复现：隐私-效用权衡曲线 | 拓展 1：NS3 双维反超原论文 OpenVoice | 拓展 2：终极双视角帕累托前沿 |
| :---: | :---: | :---: |
| ![Figure 3 复现](experiments/figures/figure3_eer_wer_reproduction.png) | ![拓展 1 帕累托前沿](experiments/figures/ext1_dual_backbone_pareto.png) | ![拓展 2 终极帕累托](experiments/figures/ext2_pareto_final.png) |

更多高清图表（共 13 张，含 Figure 1 理论下界、t-SNE 流形、19,900 对相似度直方图/ROC、PyWORLD 波形/F0/频谱图、72.2% 撞墙诊断图、多句聚合攻击曲线等）见 [`experiments/figures/`](experiments/figures/)，并可直接通过 Web 端“实验图库”标签页在线浏览。

---

## 开源复用 vs 自研工作清单

| 模块 | 来源说明 |
| :--- | :--- |
| **直接复用的开源基础** | `uvm-plaid/dpvc` 核心推理类与 2 个官方 `.pt` 权重；`OpenVoice v2`、`NaturalSpeech 3 FACodec v2`、`SpeechBrain ECAPA-TDNN`、`faster-whisper` 预训练模型；LibriSpeech `test-clean` 数据集 |
| **自主工程修复与核心封装** | 修复官方 AWS S3 死链（改走 HF 镜像）、修复 `<5s` 短音频 VAD 崩溃 Bug；构建野生音频统一 CLI 引擎 [`code/run_anonymize.py`](code/run_anonymize.py)（任意格式自动转码 + 3 消融模式 + $\sigma \leftrightarrow \mu \leftrightarrow \text{EER}$ 下界换算） |
| **独立搭建的评测与可视化体系** | 独立编写 Figure 1 理论脚本、200 条 LibriSpeech 平衡子集构建与 ECAPA-TDNN / Whisper 全自动评测脚本（累计评测 2,400+ 条音频）、PyWORLD F0/频谱/t-SNE/ROC 全套可视化模块（[`experiments/`](experiments/)） |
| **原创学术拓展 1（线 1）** | 定位官方 ELBO `.sum()/.mean()` 约 1,536× 尺度错配与 74.3% 拍外墙根因 → 编写 [`code/improved_dpvae.py`](code/improved_dpvae.py)，重训标准 $\beta$-DP-VAE 并提出保隐私方差对齐高斯缩放后处理（含 4 组控制变量消融） |
| **原创学术拓展 2（线 2）** | 设计纯韵律 6 维探针与多句聚合攻击（$K=1,3,5$），验证 Assumption 1 失效与 OpenVoice 非 F0 信道泄漏 → 实现严格 $2U$ 敏感度 PyWORLD DP-Pitch（[`code/dp_pitch.py`](code/dp_pitch.py)）与 $\mu_{\text{total}}=\sqrt{\mu_S^2+\mu_{F0}^2}$ 精确组合隐私预算 |
| **全栈 Web 前端与华为云部署** | 零外部 CDN 的 FastAPI + 交互式前端（[`frontend/`](frontend/)，支持上传/录音/4 模式切换/实时 ECAPA+F0+Whisper 分析/标准 REST API）与华为云一键部署套件（[`deploy/`](deploy/)） |

---

## 项目目录结构

```text
01_DP-VOXLET/
├── README.md                          # 本文件（项目总览、运行指南、权重清单与进度）
├── .gitignore                         # 排除 data/、outputs/ 与大体积缓存，仅保留轻量化 .pt 权重
├── paper/
│   └── DP-VOXLET_2608.30969.pdf       # DP-VOXLET 原论文 PDF
├── docs/
│   ├── 语音识别与合成课程大作业.pptx    # 课程大作业要求原件
│   ├── assignment_requirements.md     # 评分细则、答辩与提交规范整理
│   ├── paper_notes.md                 # 论文精读与理论公式推导笔记
│   ├── environment.md                 # 本地 RTX 4060 + Miniforge3 环境配置记录
│   └── work_plan.md                   # 6 阶段执行规划与验收状态
├── experiment_logs/                   # 完整一手实验日志（01~06，直接服务于报告与 PPT）
│   ├── README.md
│   ├── 01_phase1_inference_and_engineering.md
│   ├── 02_phase2_quantitative_evaluation.md
│   ├── 03_phase3_visualization_and_cases.md
│   ├── 04_extension1_elbo_and_shrinkage_fix.md
│   ├── 05_extension2_assumption1_and_dppitch.md
│   └── 06_phase4_5_frontend_and_deployment.md
├── code/
│   ├── dpvc/                          # 官方核心库（已修复 HF 权重拉取与 <5s 短音频崩溃）
│   ├── checkpoints_improved/          # 拓展 1 自训标准 β-DP-VAE 权重（ns3 & openvoice，各 2.16 MB）
│   ├── improved_dpvae.py              # 拓展 1：标准 ELBO β-DP-VAE + 方差对齐缩放后处理
│   ├── dp_pitch.py                    # 拓展 2：严格 2U 敏感度 PyWORLD DP-Pitch + μ-GDP 组合
│   └── run_anonymize.py               # 统一野生音频推理 CLI（支持双底座与 3 消融模式）
├── experiments/
│   ├── plot_figure1_theory.py         # Figure 1 理论 EER 下界复现
│   ├── evaluate_eer_wer.py            # Phase 2 定量评测（ECAPA-TDNN + Whisper）
│   ├── visualize_cases.py             # Phase 3 案例可视化（亦供前端实时绘图复用）
│   ├── ext1_train_vaes.py             # 拓展 1 β-DP-VAE 训练脚本
│   ├── ext1_eval_comparison.py        # 拓展 1 四组控制变量与双底座帕累托评测
│   ├── ext2_prosody_leakage_and_dppitch.py  # 拓展 2 韵律探针、聚合攻击与 DP-Pitch 评测
│   ├── figures/                       # 全部 13 张高清实验与诊断图（PNG）
│   └── results/                       # 结构化实验结果（CSV / JSON / 200 条子集清单）
├── frontend/
│   ├── server.py                      # FastAPI 后端与标准 REST API（含线程安全模型懒加载）
│   ├── static/                        # 零外部 CDN 冷瓷极简前端（上传/原生PCM录音/6阶段案例试听/13图浏览/独立README）
│   └── test_api.py                    # 前端与全 4 模式 REST API 自动化冒烟测试
├── deploy/
│   ├── README_HUAWEICLOUD.md          # 华为云 ECS / GPU 实例部署与安全组配置手册
│   ├── nginx_speech_portal.conf       # Nginx 80/443 HTTPS 双论文独立前端与 API 反向代理配置
│   ├── setup_huaweicloud.sh           # 一键安装环境、依赖与模型权重脚本（Linux LF）
│   ├── start_server.sh                # 后台保活启动脚本（自动适配 CPU 轻量 / GPU 完整模式）
│   ├── download_weights.py            # 全量模型权重自动拉取、校验与百度网盘便携打包工具
│   ├── dp-voxlet.service              # systemd 守护进程配置模板
│   ├── Dockerfile                     # 容器化部署镜像文件
│   └── requirements_cloud.txt         # 云端锁定依赖清单
├── report/                            # 课程大作业完整项目报告（PDF + Markdown）
└── slides/                            # 最终 18 页验收 PPT（PDF + 逐页演讲稿）
```

---

## 快速开始（本地复现与一键启动）

### 1. 环境安装（推荐 Miniforge3 / Conda，Python 3.10）

```bash
git clone https://github.com/kira3342289854-bot/DP-VOXLET-Sou-Soo.git
cd DP-VOXLET-Sou-Soo

conda create -n dp-voxlet python=3.10 ffmpeg pyworld einops -c conda-forge -y
conda activate dp-voxlet

# GPU 环境（CUDA 12.4，推荐）
pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu124
# 若为纯 CPU 环境，请改为：
# pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cpu

# 锁定关键依赖（防止 numpy 2.x 与 setuptools 84+ 冲突）
pip install -r deploy/requirements_cloud.txt
pip install --no-deps git+https://github.com/myshell-ai/OpenVoice.git
pip install --no-deps ns3_codec==0.2.2 speechbrain==1.1.2
pip install -e ./code/dpvc --no-deps
```

> 详细本机配置与排坑见 [`docs/environment.md`](docs/environment.md)。

### 2. 下载或校验预训练权重

```bash
# 国内网络建议开启 HF 镜像（已默认内置于脚本中）
export HF_ENDPOINT=https://hf-mirror.com
python deploy/download_weights.py
```

### 3. 启动 Web 交互前端与标准 REST API（推荐演示方式）

```bash
uvicorn server:app --app-dir frontend --host 0.0.0.0 --port 8000
```

启动后浏览器访问：**`http://127.0.0.1:8000`**（Swagger API 文档：`http://127.0.0.1:8000/docs`）。

运行端到端自动化验收测试（验证 HTML、全部接口与 4 套匿名化模式）：
```bash
python frontend/test_api.py
```

### 4. 命令行推理（野生音频 CLI）

```bash
# 使用 OpenVoice v2 匿名化任意音频（支持 .wav / .mp3 / .m4a / .flac）
python code/run_anonymize.py \
  --input code/dpvc/examples/wavs/example1.wav \
  --output outputs/demo_ov_sigma5.wav \
  --backend openvoice --sigma 5.0 --seed 42

# 按隐私预算 μ=0.5 自动反推 σ，使用 NaturalSpeech 3 底座
python code/run_anonymize.py \
  --input code/dpvc/examples/wavs/example1.wav \
  --output outputs/demo_ns3_mu05.wav \
  --backend naturalspeech3 --mu 0.5 --seed 42
```

### 5. 复现实验与图表脚本

```bash
python experiments/plot_figure1_theory.py               # Figure 1 理论下界
python experiments/evaluate_eer_wer.py                  # Phase 2 定量评测（200 条 LibriSpeech）
python experiments/visualize_cases.py                   # Phase 3 t-SNE / ROC / F0 波形频谱可视化
python experiments/ext1_eval_comparison.py              # 拓展 1 四组消融与双底座帕累托图
python experiments/ext2_prosody_leakage_and_dppitch.py  # 拓展 2 韵律探针、聚合攻击与 DP-Pitch
```

---

## 华为云在线部署与访问

本项目已部署上线至华为云 ECS（Ubuntu 22.04，已配置 `systemd` 开机自启与 Nginx HTTP 80 / HTTPS 443 反向代理）：

- **DP-VOXLET 独立前端（HTTPS，支持浏览器录音）**：https://119.3.239.200/dp-voxlet/
- **HTTP 兼容入口**：http://119.3.239.200/dp-voxlet/
- **OpenAPI Swagger 交互文档**：https://119.3.239.200/dp/docs
- **双论文总入口**：https://119.3.239.200/

完整自部署步骤（含安全组放行 `80/443/8000` 端口、GPU/CPU 规格选型、Nginx 配置 [`deploy/nginx_speech_portal.conf`](deploy/nginx_speech_portal.conf)、`systemd` 后台保活与 Docker 方案）请查看 **[`deploy/README_HUAWEICLOUD.md`](deploy/README_HUAWEICLOUD.md)**。在华为云 Ubuntu ECS 上仅需三步：

```bash
git clone https://github.com/kira3342289854-bot/DP-VOXLET-Sou-Soo.git
cd DP-VOXLET-Sou-Soo
bash deploy/setup_huaweicloud.sh   # 自动装环境 + 拉取全部权重
bash deploy/start_server.sh        # 后台启动服务 → http://<弹性公网IP>:8000
```

> 低内存 CPU 实例（如 4vCPU 8GB）可通过 `DP_VOXLET_LIGHT_MODE=1 bash deploy/start_server.sh` 自动跳过实时 Whisper/ECAPA 评测模块，稳定支持核心语音匿名化。

---

## 模型权重与百度网盘说明

仓库内已随 Git 直接提供 4 个轻量化 DP-VAE 权重（`code/dpvc/dpvc/*.pt` 与 `code/checkpoints_improved/*.pt`，合计 8.6 MB）。其余大体积基础模型权重既可通过 `python deploy/download_weights.py` 从 HuggingFace（支持 `hf-mirror.com`）自动下载，也可从百度网盘一键获取完整打包版：

- **百度网盘链接**：`【待上传 outputs/weights_bundle/ 后填入网盘分享链接】`
- **提取码**：`【待填入】`
- **本地一键重新打包命令**：`python deploy/download_weights.py --bundle-dir outputs/weights_bundle`

| 权重文件 | 大小 | 所属模块 | 说明 |
| :--- | :---: | :--- | :--- |
| `dp_vae_checkpoints/ns3_improved_dpvae.pt` | 2.16 MB | 拓展 1（自研） | 重训标准 $\beta$-DP-VAE（NS3 底座，仓库自带） |
| `dp_vae_checkpoints/openvoice_improved_dpvae.pt` | 2.16 MB | 拓展 1（自研） | 重训标准 $\beta$-DP-VAE（OpenVoice 底座，仓库自带） |
| `dp_vae_checkpoints/naturalspeech3_embedding_vae.pt` | 2.15 MB | 官方 DP-VOXLET | 官方 NS3 预训练 VAE（仓库自带） |
| `dp_vae_checkpoints/openvoice_embedding_vae.pt` | 2.15 MB | 官方 DP-VOXLET | 官方 OpenVoice 预训练 VAE（仓库自带） |
| `ns3_facodec_v2/ns3_facodec_decoder_v2.bin` | 412.36 MB | NaturalSpeech 3 | FACodec v2 解码器（HF: `amphion/naturalspeech3_facodec`） |
| `ns3_facodec_v2/ns3_facodec_encoder_v2.bin` | 16.30 MB | NaturalSpeech 3 | FACodec v2 编码器（HF: `amphion/naturalspeech3_facodec`） |
| `openvoice_v2_converter/checkpoint.pth` + `config.json` | 125.24 MB | OpenVoice v2 | 音色转换器权重（HF: `myshell-ai/OpenVoiceV2`） |
| `ecapa_voxceleb/`（5 个文件） | 84.86 MB | SpeechBrain ASV | ECAPA-TDNN 声纹验证模型（HF: `speechbrain/spkrec-ecapa-voxceleb`） |
| **合计（便携权重包总大小）** | **647.37 MB** | — | 另 `faster-whisper base.en`（~145 MB）于首次转写时自动缓存 |

---

## 任务进度清单（对照课程评分细则）

- [x] **前期准备**：下载论文 PDF、解析课程评分标准、搭建工作区与 Miniforge 环境
- [x] **核心复现（25 分 · 阶段 1）**：双底座推理跑通、修复官方 2 大 Bug、完成统一野生音频 CLI `code/run_anonymize.py`
- [x] **实验验证（10 分 · 阶段 2）**：复现 Figure 1、LibriSpeech 200 条语音 6 档 $\sigma$ EER/WER、3 模式消融及跨底座对比
- [x] **案例可视化与分析（10 分 · 阶段 3）**：产出 13 张高清可视化图、4 组男女声案例包与前端可复用声学分析模块
- [x] **前端接入（10 分 · 阶段 4）**：完成 FastAPI 标准 REST API + 零 CDN 冷瓷极简独立前端（上传/原生 PCM 录音/4 模式/实时分析/6 阶段试听/13 图浏览/独立 README）
- [x] **华为云部署（10 分 · 阶段 5）**：已上线华为云 ECS（https://119.3.239.200/dp-voxlet/ ），配置 Nginx 80/443 HTTPS 与 `systemd` 开机自启
- [x] **加分项拓展（最高 +15 分 · 拓展 1 + 拓展 2）**：完成 ELBO 错配修复 + 方差对齐缩放（NS3 反超原论文），以及 Assumption 1 探针 + 多句聚合攻击 + 严格 $2U$ DP-Pitch 组合机制
- [x] **GitHub 开源文档（5 分）**：完善 `README.md`、6 篇完整一手实验日志与全量代码规范推送
- [x] **验收 PPT 与项目报告（30 分）**：完成 18 页验收 PPT（`slides/`）与最终项目报告（`report/`）
