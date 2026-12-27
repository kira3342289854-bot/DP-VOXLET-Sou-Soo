# DP-VOXLET 说话人匿名化复现与改进

本仓库为《语音识别与合成》课程项目代码仓库之一（作者：王宇豪，学号：1120241065）。本项目共完成两篇语音隐私保护论文的复现、分析与改进，并部署了在线交互系统：

- **论文一（本仓库，开源论文，选题编号 `N007`）**：*DP-VOXLET: Provable Speaker Anonymization for Disentangled Speech Representations*（Interspeech 2026 / `arXiv:2608.30969`）
- **论文二（配套仓库，未开源论文，选题编号 `A037`）**：*VSMask: Defending Against Voice Synthesis Attack via Real-Time Predictive Perturbation*（ACM WiSec 2023），仓库地址：https://github.com/kira3342289854-bot/VSMask-v2-Sou-Soo
- **华为云在线系统**：
  - 统一导航入口：https://119.3.239.200/
  - DP-VOXLET 子系统：https://119.3.239.200/dp-voxlet/ （接口文档：https://119.3.239.200/dp/docs ）

---

## 1. 主要工作内容

1. **原论文实验复现与代码修复**：修复官方仓库（`uvm-plaid/dpvc`）中预训练 VAE 权重 AWS S3 下载地址失效（HTTP 404）以及上游 `OpenVoice` 静音切分函数 `split_audio_vad` 在输入短于 5.0 s 时报错退出的问题。在 LibriSpeech `test-clean` 数据集（20 位说话人、200 条语句、19,900 组验证配对）上复现了 $\mu$-GDP 理论下界曲线、6 档噪声尺度主实验与模块消融实验。
2. **改进一（NaturalSpeech 3 潜空间分布校正与方差匹配缩放）**：针对官方代码迁移至离散语音编解码模型 NaturalSpeech 3（FACodec）时词错误率升至 26.43%–30.97% 的失真现象，定位出两处原因：一是 `dpvc/utils.py` 中重构损失调用 `.sum()` 而 KL 散度调用 `.mean()`，导致单样本 KL 正则权重被缩小 1536 倍。二是大噪声下直接执行 `[-1, 1]` 区间硬截断，使 73.3%–74.3% 的潜变量分量聚集在截断边界上，解码出的音色向量范数偏离声码器正常输入范围。通过统一按样本特征维求和、批次维求均值的标准 $\beta$-ELBO 损失重新训练 VAE，并将硬截断替换为满足差分隐私后处理不变性的先验方差匹配线性缩放，将边界截断比例降至 0.00%，$\sigma=5.0$ 下的词错误率降至 5.79%。
3. **改进二（全局敏感度修正与基频高斯差分隐私扰动）**：修正了原论文将半径为 $U$ 的欧氏球内最大距离按半径 $U$ 计算（实际全局 $L_2$ 敏感度应为直径 $2U$）的理论下界偏差。针对同一说话人发布多条匿名语音时验证端对多句嵌入取算术平均导致等错误率下降（OpenVoice v2 在 5 句平均下 EER 降至 4.67%）以及基频音高特征残留身份信息的问题，在编码前增加半音尺度的基频高斯差分隐私平移（DP-Pitch），按高斯差分隐私组合定理核算总预算 $\mu_{\mathrm{total}} = \sqrt{(2/\sigma)^2 + \mu_{F0}^2}$，使 3 句与 5 句平均验证 EER 分别提高至 26.67% 与 13.67%。
4. **Web 交互系统与华为云部署**：基于 FastAPI 与原生前端实现了音频上传、浏览器 HTTPS 麦克风录音、模型切换、声纹相似度与词错误率评测及波形/基频/梅尔频谱对比展示，并常驻部署于华为云弹性云服务器。

---

## 2. 仓库目录结构

```text
DP-VOXLET-Sou-Soo/
├── README.md
├── code/
│   ├── dpvc/                        # 原论文代码库（含权重加载与短语音切分修复）
│   ├── checkpoints_improved/        # 改进一重新训练的标准 β-DP-VAE 权重（已内置于仓库）
│   ├── improved_dpvae.py            # 标准 β-ELBO 训练目标与先验方差匹配线性缩放
│   ├── dp_pitch.py                  # 修正 2U 敏感度下的半音尺度基频差分隐私平移
│   └── run_anonymize.py             # 单条音频匿名化命令行工具
├── experiments/
│   ├── plot_figure1_theory.py       # 复现 Figure 1 μ-GDP 理论权衡曲线与 EER 下界
│   ├── evaluate_eer_wer.py          # LibriSpeech 200 句主实验与模块消融评测
│   ├── visualize_cases.py           # t-SNE 分布、相似度直方图与单句声学特征对比绘图
│   ├── ext1_train_vaes.py           # 改进一：重新训练标准 β-ELBO DP-VAE
│   ├── ext1_eval_comparison.py      # 改进一：四组控制变量消融与两种转换模型对比
│   ├── ext2_prosody_leakage_and_dppitch.py  # 改进二：基频特征分类与多句平均验证实验
│   ├── figures/                     # 实验生成的对比图表（13 幅 PNG）
│   └── results/                     # 实验输出的定量指标数据（CSV / JSON）
├── frontend/
│   ├── server.py                    # FastAPI 后端与 REST 接口
│   ├── test_api.py                  # 接口自动化测试脚本
│   └── static/                      # 前端页面与预置对比试听音频
└── deploy/
    ├── download_weights.py          # 预训练语音转换与评测模型权重下载校验脚本
    ├── requirements_cloud.txt       # Python 依赖清单
    ├── setup_huaweicloud.sh         # 云服务器环境初始化脚本
    ├── start_server.sh              # 服务启动脚本
    ├── dp-voxlet.service            # systemd 守护进程配置
    ├── nginx_speech_portal.conf     # Nginx HTTPS 反向代理配置
    └── Dockerfile                   # 容器镜像构建文件
```

---

## 3. 环境配置与模型权重说明

### 3.1 环境安装

建议使用 Python 3.10（Conda 或 Miniforge 环境）并安装系统级 `ffmpeg`：

```bash
git clone https://github.com/kira3342289854-bot/DP-VOXLET-Sou-Soo.git
cd DP-VOXLET-Sou-Soo

conda create -n dp-voxlet python=3.10 ffmpeg pyworld einops -c conda-forge -y
conda activate dp-voxlet

# GPU 环境（CUDA 12.4）
pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu124
# 无独立显卡的纯 CPU 环境请改用：
# pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cpu

pip install -r deploy/requirements_cloud.txt
pip install --no-deps git+https://github.com/myshell-ai/OpenVoice.git
pip install --no-deps ns3_codec==0.2.2 speechbrain==1.1.2
pip install -e ./code/dpvc --no-deps
```

### 3.2 模型权重声明与下载方式

本项目涉及的轻量级 DP-VAE 权重已直接包含在 Git 仓库内，大体积预训练语音转换模型与评测模型权重已打包上传至本仓库 GitHub Releases（标签：`v1.0-weights`，地址：https://github.com/kira3342289854-bot/DP-VOXLET-Sou-Soo/releases/tag/v1.0-weights ）。

1. **仓库已内置权重（无需额外下载）**：
   - `code/checkpoints_improved/ns3_improved_dpvae.pt`（2.16 MB，改进一重训 NS3 $\beta$-DP-VAE）
   - `code/checkpoints_improved/openvoice_improved_dpvae.pt`（2.16 MB，改进一重训 OpenVoice $\beta$-DP-VAE）
   - `code/dpvc/dpvc/naturalspeech3_embedding_vae.pt` 与 `openvoice_embedding_vae.pt`（各 2.15 MB，原论文官方预训练 VAE）

2. **云端预训练语音转换与评测权重（一键自动下载与校验）**：

```bash
python deploy/download_weights.py --china-mirror
# 若需强制从本仓库 GitHub Releases 归档包拉取：
python deploy/download_weights.py --from-release --china-mirror
```

手动下载链接与包含内容如下（下载后在仓库根目录解压即可）：

| 权重归档包 / 模块 | 大小 | 包含模型 | 下载地址 |
| :--- | :---: | :--- | :--- |
| `dp_voxlet_openvoice_ecapa_vae.tar.gz` | ~195 MB | `OpenVoice v2` 转换模型、`SpeechBrain ECAPA-TDNN` 说话人验证模型、4 个 `DP-VAE` 权重 | [GitHub Release 直链](https://github.com/kira3342289854-bot/DP-VOXLET-Sou-Soo/releases/download/v1.0-weights/dp_voxlet_openvoice_ecapa_vae.tar.gz) |
| `dp_voxlet_ns3_facodec_v2.tar.gz` | ~395 MB | `NaturalSpeech 3 FACodec v2` 离散解耦编解码器（`encoder` + `decoder`） | [GitHub Release 直链](https://github.com/kira3342289854-bot/DP-VOXLET-Sou-Soo/releases/download/v1.0-weights/dp_voxlet_ns3_facodec_v2.tar.gz) |
| `faster-whisper (base.en)` | ~145 MB | 词错误率（WER）评测与前端语音转写模型 | 运行 `download_weights.py` 自动下载缓存 |

---

## 4. 使用与实验复现指南

### 4.1 命令行处理单条音频

`code/run_anonymize.py` 支持对任意输入语音（`.wav` / `.mp3` / `.flac` / `.m4a` / `.ogg`）执行说话人匿名化并输出 WAV 文件：

```bash
# 使用改进后的 NaturalSpeech 3 模型进行匿名化（推荐）
python code/run_anonymize.py \
  --input code/dpvc/examples/wavs/example1.wav \
  --output outputs/demo_ns3_improved.wav \
  --backend naturalspeech3 --sigma 5.0 --seed 42

# 使用原论文 OpenVoice v2 基线模型进行匿名化
python code/run_anonymize.py \
  --input code/dpvc/examples/wavs/example1.wav \
  --output outputs/demo_ov_sigma5.wav \
  --backend openvoice --sigma 5.0 --seed 42
```

### 4.2 启动本地 Web 前端与 REST 接口测试

```bash
python frontend/server.py --host 0.0.0.0 --port 8000
# 若配合课程统一前端平台（algorithm_research_frontend）联调，请使用 8001 端口（已内置 POST /process 适配接口）：
# python frontend/server.py --host 127.0.0.1 --port 8001
```

启动后在浏览器访问 `http://127.0.0.1:8000`（Swagger 接口文档地址为 `http://127.0.0.1:8000/docs`）。运行以下脚本可自动测试全部接口与四种匿名化模式：

```bash
python frontend/test_api.py
```

### 4.3 复现论文与改进实验

批量评测脚本默认读取 `data/LibriSpeech/test-clean` 目录下的 LibriSpeech `test-clean` 数据集（若本地未放置，首次运行 `evaluate_eer_wer.py` 时会自动下载并按 `experiments/results/librispeech_subset_manifest.json` 固定抽样 20 位说话人共 200 条语音）：

```bash
# 1. 原论文理论曲线、200 句主实验与模块消融复现
python experiments/plot_figure1_theory.py
python experiments/evaluate_eer_wer.py
python experiments/visualize_cases.py

# 2. 改进一：标准 β-ELBO DP-VAE 重训与四组控制变量消融实验
python experiments/ext1_train_vaes.py
python experiments/ext1_eval_comparison.py

# 3. 改进二：基频统计特征十分类、多句嵌入平均验证与 DP-Pitch 实验
python experiments/ext2_prosody_leakage_and_dppitch.py
```

全部实验汇总表格与 JSON 记录保存在 `experiments/results/`，生成的图表保存在 `experiments/figures/`。

### 4.4 云服务器部署说明

在 Ubuntu 22.04 云服务器（支持纯 CPU 或 GPU 实例）上部署时，可执行：

```bash
bash deploy/setup_huaweicloud.sh
bash deploy/start_server.sh
```

如需注册为 `systemd` 开机自启服务并配合 Nginx 提供 HTTPS 访问（用于开启公网浏览器麦克风权限），可使用 `deploy/dp-voxlet.service` 与 `deploy/nginx_speech_portal.conf`。也可通过 `docker build -f deploy/Dockerfile -t dp-voxlet .` 构建容器运行。

---

## 5. 主要实验结果

在 LibriSpeech `test-clean` 上，使用独立的第三方说话人验证模型 `SpeechBrain ECAPA-TDNN` 评测同域等错误率（A-A EER）与跨域等错误率（O-A EER，越高表示越难识别原说话人），使用 `faster-whisper (base.en)` 评测词错误率（WER，越低表示语音越清晰）：

| 实验配置 | 测试集规模 | 潜变量边界比例 ↓ | $\sigma=5$ A-A EER ↑ | $\sigma=5$ O-A EER ↑ | $\sigma=5$ WER ↓ | $K=5$ 多句平均 EER ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 未匿名原始语音 | 200 句 | — | 1.32% | 1.32% | 5.83% | — |
| OpenVoice v2（原论文官方基线） | 200 句 | 26.17% | 34.48% | 20.05% | 7.16% | 4.67% |
| 消融一：去除 $\pm 1$ 区间截断（OpenVoice） | 100 句 | — | 47.40% | 38.88% | 42.42% | — |
| 消融二：去除 6 维 VAE 直接在 256 维加噪 | 100 句 | — | 51.18% | 45.78% | 100.24% | — |
| NaturalSpeech 3（官方原版权重 + 硬截断） | 100 句 | 73.33% | 44.02%* | 37.22%* | 26.43% | — |
| NaturalSpeech 3 + 改进一（ELBO 修正 + 线性缩放） | 100 句 | 0.00% | 39.00% | 32.56% | 5.79% | 12.00% |
| NaturalSpeech 3 + 改进一 + 改进二（DP-Pitch） | 100 句 | 0.00% | 40.71% | 34.78% | 9.79% | 13.67% |

> 注：带 `*` 号的官方 NS3 原版伴随 26.43%–30.97% 的高词错误率与明显爆音失真，其高 EER 受语音失真影响较大。

| OpenVoice v2 主实验复现曲线 | 改进一：NS3 四组控制变量消融 | 改进二：基频分类与多句平均验证 |
| :---: | :---: | :---: |
| ![主实验复现](experiments/figures/figure3_eer_wer_reproduction.png) | ![改进一消融](experiments/figures/ext1_ns3_4way_ablation.png) | ![改进二多句验证](experiments/figures/ext2_assumption1_leakage_probe.png) |
