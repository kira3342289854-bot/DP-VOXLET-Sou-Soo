# 本机开发与复现环境说明（DP-VOXLET）

本文档记录本项目的本地硬件配置、Miniforge3 / `dp-voxlet` 虚拟环境详情、关键依赖版本、完整复现安装命令及避坑说明，方便后续实验记录、团队协作及助教/华为云环境复现。

---

## 1. 本地硬件与系统配置

| 项目 | 配置详情 |
| :--- | :--- |
| **操作系统** | Windows（x86_64） |
| **CPU** | 13th Gen Intel(R) Core(TM) i9-13900H（14 核 20 线程） |
| **系统内存** | 31.7 GB |
| **GPU** | NVIDIA GeForce RTX 4060 Laptop GPU（8 GB 显存） |
| **NVIDIA 驱动** | 576.28（支持最高 CUDA 12.8） |
| **磁盘空间** | C 盘 951.6 GB（搭建前可用 ~210 GB） |

---

## 2. 环境管理工具与路径

- **环境管理器**：Miniforge3 `26.9.4-2`（`conda 26.9.4` + `mamba`，已关闭默认自动激活 `base`）
- **Miniforge3 安装路径**：`C:\Users\administer\miniforge3`
- **项目专用环境**：`dp-voxlet`
  - 环境路径：`C:\Users\administer\miniforge3\envs\dp-voxlet`
  - 解释器：`C:\Users\administer\miniforge3\envs\dp-voxlet\python.exe`
- **版本控制工具**：Git + GitHub CLI (`gh 2.106.0`)

> **Windows PowerShell 激活提示**：
> - 若系统 PowerShell 执行策略为 `AllSigned`，普通 PowerShell 启动时会阻止加载 `profile.ps1`。
> - 可在 PowerShell 中执行一次 `Set-ExecutionPolicy RemoteSigned -Scope CurrentUser`，重开终端后即可使用 `conda activate dp-voxlet` / `mamba activate dp-voxlet`；
> - 或直接通过开始菜单打开 **Miniforge Prompt**，执行 `conda activate dp-voxlet`。

---

## 3. `dp-voxlet` 核心软件与依赖版本（实测通过）

| 组件 / 包名 | 版本 | 说明 |
| :--- | :--- | :--- |
| **Python** | `3.10.22` | 匹配 `code/dpvc/.python-version`（`3.10.0`） |
| **FFmpeg** | `9.1.0` | 通过 `conda-forge` 安装于环境内，供 `pydub`/`librosa` 使用 |
| **torch** | `2.5.1+cu124` | CUDA 12.4 GPU 版本（RTX 4060 实测 `cuda.is_available() == True`） |
| **torchaudio** | `2.5.1+cu124` | 配套音频张量库 |
| **numpy** | `1.26.4` | 固定 `<2`，避免 NumPy 2.x 与旧音频库兼容冲突 |
| **scipy** | `1.15.3` | 科学计算与信号处理 |
| **librosa** | `0.11.0` | 音频读取与特征提取 |
| **soundfile** | `0.14.0` | WAV 读写 |
| **pydub** | `0.25.1` | 音频切片与格式转换（OpenVoice `se_extractor` 依赖） |
| **pyworld** | `0.3.5` | 通过 `conda-forge` 预编译包安装（NaturalSpeech 3 依赖） |
| **einops** | `0.8.2` | 张量重排（NaturalSpeech 3 依赖） |
| **faster-whisper** | `1.2.1` | OpenVoice 语音切分与 ASR |
| **whisper-timestamped** | `1.15.9` | OpenVoice VAD 切分依赖 |
| **wavmark** | `0.0.3` | OpenVoice 依赖 |
| **onnxruntime** | `1.23.2` | VAD / ONNX 推理后端 |
| **huggingface-hub** | `2.5.0` | NaturalSpeech 3 FACodec 权重自动下载 |
| **matplotlib** | `3.10.9` | 实验图表与案例可视化 |
| **setuptools** | `75.8.2` | 固定 `<81`，保留 `pyworld` 所需的 `pkg_resources` |
| **MyShell-OpenVoice** | `0.0.0` (git `74a1d14`) | 论文主实验底座 VC 模型（`--no-deps` 安装） |
| **ns3-codec** | `0.2.2` (git `aac16b7`) | NaturalSpeech 3 FACodec 底座（`dpvc/__init__.py` 默认导入） |
| **dpvc** | `0.2` (editable) | 本地 [code/dpvc](../code/dpvc) 以 `-e` 可编辑模式安装 |

---

## 4. 从零复现本环境的安装命令

```bash
# 1. 创建环境并安装 Python 3.10、FFmpeg 及需 C++ 编译的二进制依赖
mamba create -y -n dp-voxlet python=3.10 ffmpeg pip pyworld einops
conda activate dp-voxlet

# 2. 安装 CUDA 12.4 版 PyTorch 2.5.1（CPU 服务器可替换为官方 CPU 源）
pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu124

# 3. 安装语音与工具依赖（固定 numpy==1.26.4 与 setuptools==75.8.2）
pip install "numpy==1.26.4" "setuptools==75.8.2" scipy librosa soundfile pydub \
    faster-whisper whisper-timestamped wavmark eng_to_ipa inflect unidecode \
    pypinyin cn2an jieba langid tqdm requests matplotlib huggingface_hub onnxruntime

# 4. 以 --no-deps 安装 OpenVoice、NaturalSpeech3 FACodec 与本地 dpvc
pip install --no-deps "git+https://github.com/myshell-ai/OpenVoice.git"
pip install --no-deps "git+https://github.com/lifeiteng/naturalspeech3_facodec.git"
pip install --no-deps -e ./code/dpvc
```

---

## 5. 环境验证命令与预期输出

```bash
python -c "
import sys, torch, torchaudio, numpy, librosa, soundfile, pyworld, dpvc
from openvoice import se_extractor
from openvoice.api import ToneColorConverter
from ns3_codec import FACodecEncoderV2, FACodecDecoderV2
print('Python:', sys.version.split()[0])
print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')
print('NumPy:', numpy.__version__, '| librosa:', librosa.__version__, '| pyworld:', pyworld.__version__)
print('dpvc:', dpvc.__file__)
print('Wrappers:', dpvc.OpenVoiceWrapper.__name__, dpvc.NaturalSpeech3Wrapper.__name__)
print('ALL IMPORTS OK!')
"
```

本机实测验证结果：
```text
Python: 3.10.22
PyTorch: 2.5.1+cu124 | CUDA: True | Device: NVIDIA GeForce RTX 4060 Laptop GPU
NumPy: 1.26.4 | librosa: 0.11.0 | pyworld: 0.3.5
dpvc: C:\AAA_MyData\语言识别大作业\code\dpvc\dpvc\__init__.py
Wrappers: OpenVoiceWrapper NaturalSpeech3Wrapper
ALL IMPORTS OK!
```

---

## 6. 关键避坑记录

1. **避免直接 `pip install MyShell-OpenVoice`（带默认依赖）**：其 `setup.py` 硬锁了 `numpy==1.22.0` 与 `faster-whisper==0.9.0`（在 Windows 上极易触发 `av==10.*` 编译失败并与 `torch>=2.4` 冲突）；改用 `--no-deps` 并手动安装新版 wheel 可一次通过。
2. **选用 `PyTorch 2.5.1` 而非 `2.6+`**：PyTorch 2.6 起 `torch.load` 默认 `weights_only=True`，容易导致 OpenVoice / 旧 checkpoint 加载报反序列化错误；`2.5.1+cu124` 既满足 `dpvc` 的 `torch>=2.4.0` 要求，又兼容旧权重。
3. **`dpvc/__init__.py` 强依赖 `ns3_codec`**：导入 `dpvc` 时会立即加载 `NaturalSpeech3Wrapper`，需要同时安装 `ns3_codec` 及其依赖 `pyworld`、`einops`。
4. **`setuptools` 需 `<81`**：`setuptools 84` 移除了 `pkg_resources`，会导致 `import pyworld` 报错 `ModuleNotFoundError: No module named 'pkg_resources'`，固定 `setuptools==75.8.2` 即可解决。
5. **Windows 下用 `mamba` 安装 `pyworld`**：避免本地缺少 MSVC 编译器导致源码编译失败。
