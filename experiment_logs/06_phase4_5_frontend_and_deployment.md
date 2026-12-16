# 实验日志 06：阶段 4~5 全栈 Web 前端、标准 REST API 与华为云部署套件

> **记录日期**：2026-12-16  
> **对应评分项**：接入系统前端（10 分）+ 华为云平台部署（10 分）+ GitHub 开源交付（5 分）

---

## 1. 实验背景与配置

- **硬件与环境**：NVIDIA GeForce RTX 4060 Laptop GPU（8 GB VRAM），Miniforge3 `dp-voxlet`（Python `3.10.22`，`torch 2.5.1+cu124`，`fastapi 0.162.5`，`uvicorn 0.54.0`，`python-multipart`）。
- **系统架构设计**：
  - **后端服务**（`frontend/server.py`）：基于 FastAPI 构建，内置线程安全 `ModelRegistry` 单例懒加载机制（按需加载 OpenVoice v2 / NS3 FACodec / 拓展 1 自研 $\beta$-DP-VAE / SpeechBrain ECAPA-TDNN / `faster-whisper base.en`），自动检测 GPU/CPU 并支持 `DP_VOXLET_LIGHT_MODE=1` 轻量云端模式（低配 CPU 服务器跳过实时 ASV/ASR 评测，保障高稳定响应）。
  - **Web 交互前端**（`frontend/static/index.html`）：零外部 CDN 依赖（规避内网或海外 CDN 加载超时），纯 HTML/CSS/JS 单文件交付，集成 3 大功能标签页：
    1. **语音匿名化与实时分析**：本地上传（`.wav/.mp3/.m4a/.flac`）、浏览器麦克风录音（`MediaRecorder`）、5 条内置预置样例、4 套模型模式卡片（`ns3_ext1` / `ns3_ext1_dppitch` / `openvoice_official` / `ns3_official`）、$\sigma$ 与 $\mu_{F0}$ 滑块实时换算论文口径 $\mu$ 与严格 $2U$ 组合下界、原声/匿名音频并排试听与 WAV 下载、实时 ECAPA 余弦相似度 + PyWORLD F0 对比 + Whisper 转写 + 三联频谱图生成；
    2. **实验图库**：自动索引并高清展示项目全部 13 张定量/诊断/帕累托实验图；
    3. **REST API 文档**：直接给出 `curl` 调用示例、接口表与 `/docs` Swagger 跳转入口，便于接入课程统一前端。
  - **华为云部署与权重工具**（`deploy/`）：提供 `setup_huaweicloud.sh`（Linux LF）、`start_server.sh`（Linux LF）、`download_weights.py`、`dp-voxlet.service`（systemd）、`Dockerfile`、`requirements_cloud.txt` 与详尽操作手册 `README_HUAWEICLOUD.md`。

---

## 2. 核心实测数据

### 2.1 全接口与 4 套模式端到端自动化验证（`python frontend/test_api.py`，测试样例 `example1.wav` 3.88s，$\sigma=5.0$，seed=42）

| 测试项 / 匿名化模式 | HTTP 状态 | 推理耗时 | 撞墙率 | 实时 ECAPA 余弦 | 实时 PyWORLD F0 变化 | 实时 Whisper 匿名转写 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `GET /`（Web 主页） | 200 OK | — | — | — | — | 26,366 chars HTML 完整加载 |
| `GET /api/health` | 200 OK | — | — | — | — | `cuda:0` / RTX 4060 状态正常 |
| `GET /api/presets` | 200 OK | — | — | — | — | 发现 5 条内置测试音频 |
| `GET /api/gallery` + `/api/figures/*` | 200 OK | — | — | — | — | 全部 13 张 PNG 校验头有效 |
| `GET /api/privacy-info` | 200 OK | — | — | — | — | $\sigma=5,\mu_{F0}=0.4 \Rightarrow \mu_{\text{total},2U}=0.5657$ |
| `POST /api/anonymize` (`ns3_ext1`，冷启动含模型加载) | 200 OK | 38.075s（首次冷载） | **0.0%** | 0.617 | 138.4 → 137.6 Hz | `"Also, there was a stripling page who turned it to a maid."` |
| `POST /api/anonymize` (`ns3_ext1_dppitch`，热推理) | 200 OK | **0.799s** | **0.0%** | 0.585 | 138.4 → 139.1 Hz | `"Also, there was a stripling page that turned it to a maid."` |
| `POST /api/anonymize` (`openvoice_official`，冷载+推理) | 200 OK | 6.305s | 官方硬截断 | 0.467 | 138.4 → 197.0 Hz | `"Also, there was a stripling page who turned it to a maid."` |
| `POST /api/anonymize` (`ns3_official`，热推理快速模式) | 200 OK | **0.432s** | 官方硬截断 | —（已跳过） | —（已跳过） | 返回 121 KB 有效 WAV 文件 |

> 注：Live `uvicorn` 实网套接字绑定验证（`127.0.0.1` HTTP GET `/` 与 `/api/health`）同步通过。

### 2.2 便携模型权重校验与百度网盘打包清单（`python deploy/download_weights.py --bundle-dir outputs/weights_bundle`）

| 打包子目录 | 文件清单 | 体积 | 来源 |
| :--- | :--- | :---: | :--- |
| `dp_vae_checkpoints/` | `ns3_improved_dpvae.pt`, `openvoice_improved_dpvae.pt`, `naturalspeech3_embedding_vae.pt`, `openvoice_embedding_vae.pt` | 8.62 MB | 仓库内置（自研 + 官方） |
| `ns3_facodec_v2/` | `ns3_facodec_decoder_v2.bin` (412.36 MB), `ns3_facodec_encoder_v2.bin` (16.30 MB) | 428.66 MB | HF `amphion/naturalspeech3_facodec` |
| `openvoice_v2_converter/` | `checkpoint.pth` (125.24 MB), `config.json` | 125.24 MB | HF `myshell-ai/OpenVoiceV2` |
| `ecapa_voxceleb/` | `embedding_model.ckpt` (79.46 MB) 等 5 个文件 | 84.86 MB | HF `speechbrain/spkrec-ecapa-voxceleb` |
| **便携权重包总计** | **13 个文件 + `MANIFEST.txt`** | **647.37 MB** | 已导出至 `outputs/weights_bundle/`（已 gitignore） |

---

## 3. 重要现象与工程细节记录

1. **热推理极速响应**：NaturalSpeech 3 + 拓展 1 模型常驻显存后，完整匿名化 + PyWORLD DP-Pitch 仅需 **0.799 秒**（纯 NS3 仅 **0.432 秒**），完全满足线上实时交互演示要求；首次请求耗时较长（38s）属于 FACodec/ECAPA/Whisper 首次冷加载开销，正式云端演示前可通过发一次预热请求消除冷启动延迟。
2. **数据诚实性修正**：自动化测试中发现官方模式（`openvoice_official` / `ns3_official`）最初因未暴露潜空间中间张量而默认显示 `wall_hit_pct=0.0%`，易与拓展 1 的真实 `0.0%` 混淆；已修正为后端返回 `null`、前端明确标注 `"官方硬截断"`，确保演示界面指标完全严谨。
3. **跨平台云端兼容性排查**：
   - Windows 开发机编写的 Bash 脚本容易带入 CRLF 导致 Ubuntu 报 `$'\r': command not found`，已对 `deploy/` 下全部 5 个 Linux 脚本与配置文件完成 LF 换行校验；
   - 实时绘图模块强制使用无头后端 `matplotlib.use("Agg")`，并复用 Phase 3 封装的 `plot_pair_comparison` 与 `compute_prosody_metrics`，保证云端无显示器 Linux 服务器稳定出图。
4. **内存与磁盘防护**：后端采用 `OrderedDict` 维护最多保留最近 30 条临时推理任务（`MAX_KEEP_JOBS = 30`），自动清理旧任务音频与图片，防止云端服务长期运行撑爆磁盘。

---

## 4. 可直接用于报告 / PPT 的素材点

- **系统演示主线（答辩现场 / 录屏用）**：
  1. 选择同一条男声/女声样例，固定 `seed=42, σ=5.0`；
  2. 先演示 `NS3 官方原版` → 试听明显失真/模糊，Whisper 转写错词多；
  3. 再一键切换 `NS3 + 拓展 1（推荐）` → 0.8s 内出结果，撞墙率显示 `0.0%`，声音清晰自然且声纹特征发生显著偏移，Whisper 转写几乎全对；
  4. 最后勾选 `NS3 + 拓展 1 + DP-Pitch` → 展示页面实时显示的严格 $2U$ 组合预算 $\mu_{\text{total}} = \sqrt{\mu_S^2 + \mu_{F0}^2}$ 与音高扰动效果，并切换到“实验图库”与“REST API”展示全栈完整性。
- **工程亮点金句**：
  > “系统不仅复现了论文算法，更打通了‘底层模型修复 → 实时声学评估（ECAPA + PyWORLD F0 + Whisper）→ 零 CDN 交互前端 → 标准 REST API → 华为云一键部署’的完整工程闭环，GPU 热推理耗时 <0.8s，且针对低配 CPU 云主机内置 `DP_VOXLET_LIGHT_MODE=1` 降级保护。”

---

## 5. 华为云上线前剩余动作清单

1. 将本地已打包好的 `outputs/weights_bundle/`（647.37 MB）上传至百度网盘，把分享链接与提取码回填到根目录 `README.md`；
2. 购买/开机华为云 ECS（推荐带 GPU 的 G6v/P2s 或 4vCPU 8GB+ CPU 实例），安全组放行 TCP `8000` 端口；
3. 按 `deploy/README_HUAWEICLOUD.md` 执行 3 条命令上线，并在浏览器用 `http://<弹性公网IP>:8000` 实测并录制 1~2 分钟备份演示视频。
