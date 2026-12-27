"""
DP-VOXLET Interactive Web Application & Standard REST API (FastAPI).

Features:
- 4 selectable anonymization modes:
    1. ns3_ext1          : NaturalSpeech 3 + Improved beta-DP-VAE + Variance Shrinkage (Recommended)
    2. ns3_ext1_dppitch  : NS3 + Ext1 + PyWORLD DP-Pitch (High-security anti-multi-utterance mode)
    3. openvoice_official: Paper primary baseline (OpenVoice v2 + Official DP-VAE)
    4. ns3_official      : Control group (Official NS3 with hard-clamp bug for before/after demo)
- Arbitrary wild audio upload (.wav/.mp3/.m4a/.flac/.ogg/.webm) + browser mic recording + built-in presets
- Real-time privacy math: sigma <-> mu_paper <-> strict-2U mu_total <-> EER lower bound Phi(-mu/2)
- Optional real-time acoustic verification:
    * Independent SpeechBrain ECAPA-TDNN speaker cosine similarity (before vs after)
    * PyWORLD F0 pitch register shift & Log-F0 prosody contour correlation
    * faster-whisper ASR transcription comparison
    * 2x2 Waveform + F0 + Log-Mel Spectrogram comparison figure (reusing visualize_cases.py)
- Built-in Benchmark & Extension Figure Gallery serving all 14 project plots
- CPU/GPU adaptive lazy loading with thread lock (safe for both RTX 4060 & Huawei Cloud CPU ECS)

Run locally:
    uvicorn server:app --app-dir frontend --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import math
import os
import shutil
import sys
import threading
import time
import uuid
import warnings
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")  # Headless-safe backend for Windows & Huawei Cloud Linux servers
import matplotlib.pyplot as plt

import librosa
import numpy as np
import soundfile as sf
import torch
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

warnings.filterwarnings("ignore")

# Ensure Conda FFmpeg bin is automatically on PATH on Windows (works even without `conda activate`)
_CONDA_LIB_BIN = str(Path(sys.executable).resolve().parent / "Library" / "bin")
if os.path.isdir(_CONDA_LIB_BIN) and _CONDA_LIB_BIN not in os.environ.get("PATH", ""):
    os.environ["PATH"] = _CONDA_LIB_BIN + os.pathsep + os.environ.get("PATH", "")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CODE_DIR = PROJECT_ROOT / "code"
DPVC_ROOT = CODE_DIR / "dpvc"
EXP_DIR = PROJECT_ROOT / "experiments"
FIG_DIR = EXP_DIR / "figures"
STATIC_DIR = Path(__file__).resolve().parent / "static"
JOBS_DIR = PROJECT_ROOT / "outputs" / "web_jobs"
JOBS_DIR.mkdir(parents=True, exist_ok=True)

for p in [str(DPVC_ROOT), str(CODE_DIR), str(EXP_DIR)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from dp_pitch import apply_dp_pitch_shift, composed_gdp_mu, exact_eer_lower_bound
from improved_dpvae import ImprovedDPVAE
from run_anonymize import prepare_input_wav, sigma_to_mu, theoretical_eer_lower_bound
from visualize_cases import compute_prosody_metrics, plot_pair_comparison


# ---------------------------------------------------------------------------
# Mode & Gallery Metadata
# ---------------------------------------------------------------------------

MODE_CATALOG: Dict[str, Dict[str, Any]] = {
    "ns3_ext1": {
        "name": "NS3 + 拓展1 改进版（推荐·高清强隐私）",
        "short_name": "NS3 + Ext1 (Ours)",
        "backend": "naturalspeech3",
        "uses_dppitch": False,
        "badge": "推荐",
        "desc": "修复 ELBO 尺度错配重训 β-DP-VAE + 保隐私方差对齐后处理（撞墙率 0%，WER ~6%，O-A EER ~34%，速度最快）",
    },
    "ns3_ext1_dppitch": {
        "name": "NS3 + 拓展1 + DP-Pitch（高安全·防多句关联）",
        "short_name": "NS3 + Ext1 + DP-Pitch",
        "backend": "naturalspeech3",
        "uses_dppitch": True,
        "badge": "双重DP",
        "desc": "叠加 PyWORLD 严格 2U 敏感度基频扰动，满足 μ_total=√(μ_S²+μ_F0²) 组合证明，强抗多句聚合攻击",
    },
    "openvoice_official": {
        "name": "OpenVoice v2 官方基线（论文主实验）",
        "short_name": "OpenVoice Official",
        "backend": "openvoice",
        "uses_dppitch": False,
        "badge": "论文基线",
        "desc": "论文 Figure 3 主实验底座，输出 22.05 kHz 高清音频（已修复权重 404 与 <5s 短音频崩溃 Bug）",
    },
    "ns3_official": {
        "name": "NS3 官方原版（反面对照·演示74%拍外墙）",
        "short_name": "NS3 Official (Control)",
        "backend": "naturalspeech3",
        "uses_dppitch": False,
        "badge": "对照组",
        "desc": "保留官方原版 ELBO 错配权重与硬截断补丁，用于现场直观对比“加噪后听不清 vs 拓展1彻底修复”",
    },
}

GALLERY_ITEMS: List[Dict[str, str]] = [
    {
        "file": "figure1_eer_lower_bound.png",
        "category": "核心复现",
        "title": "Figure 1 复现：μ-GDP 理论权衡曲线与精确 EER 下界",
        "caption": "严格推导解析解 EER_min(μ) = Φ(-μ/2)，覆盖 μ ∈ {0, 0.5, 1, 2, 5}。",
    },
    {
        "file": "figure3_eer_wer_reproduction.png",
        "category": "核心复现",
        "title": "Figure 3 复现：OpenVoice v2 在 200 条 LibriSpeech 上的 EER 与 WER",
        "caption": "EER 从 1.32% 跃升至 36.44%，WER 仅微增 +1.24%；高 σ 区间低于理论下界暴露 Assumption 1 泄漏。",
    },
    {
        "file": "ablation_comparison.png",
        "category": "核心复现",
        "title": "三模式核心消融实验：DP-VAE 与 L∞ 截断不可或缺",
        "caption": "σ=5 时完整 DP-VOXLET WER 仅 8.0%，去截断暴涨至 42.4%，无 VAE 直接加噪崩溃至 100.2%（57% 静默）。",
    },
    {
        "file": "tsne_embedding_manifold.png",
        "category": "可视化分析",
        "title": "双视角嵌入流形图：ECAPA t-SNE 团簇打散 + 256 维 PCA 流形包络",
        "caption": "DP-VAE 输出（均值范数 8.0）紧贴合法流形（12.3），而无 VAE 直接加噪（范数 800）完全飞出有效区域。",
    },
    {
        "file": "similarity_distribution_and_roc.png",
        "category": "可视化分析",
        "title": "19,900 验证对余弦双峰坍缩与实证 Type I/II 权衡曲线",
        "caption": "同人/异人余弦双峰从完全分离（0.68 vs 0.09）坍缩为高度重叠（0.33 vs 0.23）。",
    },
    {
        "file": "case_waveform_mel_f0.png",
        "category": "可视化分析",
        "title": "Case 2 四条件波形 + PyWORLD 基频 F0 + Log-Mel 频谱图",
        "caption": "σ=1/5 下音高平移且语调相关性 r=0.80~0.96、WER=0%，而无 VAE 直接加噪彻底退化为宽带噪音。",
    },
    {
        "file": "backbone_openvoice_vs_ns3.png",
        "category": "拓展1 (线1)",
        "title": "跨底座问题发现：NS3 隐私高达 45.6% 但加噪后 WER 崩坏至 31%",
        "caption": "对比 OpenVoice 与官方 NS3，揭示离散解耦高隐私与隐空间失配崩坏之间的尖锐矛盾。",
    },
    {
        "file": "ext1_latent_diagnosis.png",
        "category": "拓展1 (线1)",
        "title": "拓展 1 机理铁证：72.2% 维度拍死在外墙 vs 0.0% 平滑标准正态",
        "caption": "修复 ELBO .sum()/.mean() 错配并引入方差对齐缩放后，撞墙率归零，解码范数精准贴回 6.08±0.13 球壳。",
    },
    {
        "file": "ext1_ns3_4way_ablation.png",
        "category": "拓展1 (线1)",
        "title": "拓展 1 四组控制变量验证：NS3 WER 暴降 5 倍（31.0% → 5.8~6.1%）",
        "caption": "单因子拆解 Fix-1 与 Fix-2 各自贡献，双修完整版兼得 0% 撞墙、极稳 WER 与高 EER。",
    },
    {
        "file": "ext1_dual_backbone_pareto.png",
        "category": "拓展1 (线1)",
        "title": "拓展 1 帕累托前沿：修复后的 NS3 双维反超原论文 OpenVoice",
        "caption": "绿色菱形在隐私（尤其 O-A EER +12.6%）与清晰度（WER 低 1~2%）上全面支配原论文主系统。",
    },
    {
        "file": "ext2_assumption1_leakage_probe.png",
        "category": "拓展2 (线2)",
        "title": "拓展 2 诊断：纯韵律探针与多句聚合攻击（K=5 击穿 OpenVoice 至 4.67%）",
        "caption": "5 句聚合攻击把原论文 OpenVoice EER 砸到 4.67%，而 NS3+Ext1+DP-Pitch 保持 13.67%（近 3× 抗攻击）。",
    },
    {
        "file": "ext2_progressive_evolution.png",
        "category": "拓展2 (线2)",
        "title": "拓展 2 递进演化：官方原版 → +拓展 1 → +拓展 2 (DP-Pitch)",
        "caption": "NS3+Ext1+DP-Pitch 单句 EER 站稳 40.7%，覆盖 σ=1,2,5 严格 2U 组合理论下界。",
    },
    {
        "file": "ext2_pareto_final.png",
        "category": "拓展2 (线2)",
        "title": "终极双视角帕累托前沿：A-A 与 O-A 隐私 vs WER 全景对比",
        "caption": "完整呈现 5 套系统在通用高清模式与高安全抗关联模式下的最优工作点。",
    },
]


# ---------------------------------------------------------------------------
# Lazy Thread-Safe Model Manager (GPU & Huawei Cloud CPU Friendly)
# ---------------------------------------------------------------------------

class ModelRegistry:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.device = os.getenv("DP_VOXLET_DEVICE") or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.light_mode = os.getenv("DP_VOXLET_LIGHT_MODE", "0") == "1"

        self._ov_vc = None
        self._ov_anon = None
        self._ns3_vc = None
        self._ns3_off_anon = None
        self._ns3_imp_vae: Optional[ImprovedDPVAE] = None
        self._asv = None
        self._asr = None

    def status(self) -> Dict[str, Any]:
        return {
            "device": self.device,
            "cuda_available": bool(torch.cuda.is_available()),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "light_mode": self.light_mode,
            "loaded": {
                "openvoice": self._ov_vc is not None,
                "naturalspeech3": self._ns3_vc is not None,
                "ns3_improved_vae": self._ns3_imp_vae is not None,
                "ecapa_asv": self._asv is not None,
                "whisper_asr": self._asr is not None,
            },
        }

    def get_openvoice(self):
        if self._ov_vc is None:
            import dpvc
            self._ov_vc = dpvc.OpenVoiceWrapper(device=self.device)
            self._ov_anon = dpvc.Anonymizer(self._ov_vc)
        return self._ov_vc, self._ov_anon

    def get_ns3(self):
        if self._ns3_vc is None:
            import dpvc
            self._ns3_vc = dpvc.NaturalSpeech3Wrapper()
            self._ns3_off_anon = dpvc.Anonymizer(self._ns3_vc)
        return self._ns3_vc, self._ns3_off_anon

    def get_ns3_improved_vae(self) -> ImprovedDPVAE:
        if self._ns3_imp_vae is None:
            ckpt_path = CODE_DIR / "checkpoints_improved" / "ns3_improved_dpvae.pt"
            ckpt = torch.load(ckpt_path, map_location=self.device)
            cfg = {k: v for k, v in ckpt["config"].items() if k != "beta"}
            model = ImprovedDPVAE(**cfg).to(self.device)
            model.load_state_dict(ckpt["state_dict"])
            model.eval()
            model.set_postproc_mode("variance_shrinkage")
            self._ns3_imp_vae = model
        return self._ns3_imp_vae

    def get_asv(self):
        if self._asv is None:
            from speechbrain.inference.speaker import EncoderClassifier
            from speechbrain.utils.fetching import LocalStrategy
            self._asv = EncoderClassifier.from_hparams(
                source="speechbrain/spkrec-ecapa-voxceleb",
                savedir=str(PROJECT_ROOT / "data" / "pretrained_asv" / "ecapa_voxceleb"),
                run_opts={"device": self.device},
                local_strategy=LocalStrategy.COPY,
            )
        return self._asv

    def get_asr(self):
        if self._asr is None:
            from faster_whisper import WhisperModel
            model_name = os.getenv("DP_VOXLET_WHISPER_MODEL", "base.en")
            is_cuda = "cuda" in self.device and torch.cuda.is_available()
            self._asr = WhisperModel(
                model_name,
                device="cuda" if is_cuda else "cpu",
                compute_type="float16" if is_cuda else "int8",
            )
        return self._asr

    @torch.inference_mode()
    def compute_ecapa_cosine(self, wav_a: str | Path, wav_b: str | Path) -> float:
        asv = self.get_asv()
        embs = []
        for p in (wav_a, wav_b):
            y, _ = librosa.load(str(p), sr=16000, mono=True)
            if y.size < 1600:
                y = np.pad(y, (0, 1600 - y.size))
            sig = torch.from_numpy(y).float().unsqueeze(0).to(self.device)
            e = asv.encode_batch(sig).squeeze()
            e = torch.nn.functional.normalize(e, dim=-1)
            embs.append(e.cpu().numpy())
        return round(float(np.dot(embs[0], embs[1])), 4)

    def transcribe(self, wav_path: str | Path, language: Optional[str] = None) -> str:
        asr = self.get_asr()
        kwargs: Dict[str, Any] = {"beam_size": 5}
        if language and language != "auto":
            kwargs["language"] = language
        segs, _ = asr.transcribe(str(wav_path), **kwargs)
        return " ".join(s.text.strip() for s in segs)


REGISTRY = ModelRegistry()
JOB_HISTORY: "OrderedDict[str, Path]" = OrderedDict()
MAX_KEEP_JOBS = 30


def _prune_old_jobs() -> None:
    while len(JOB_HISTORY) > MAX_KEEP_JOBS:
        _, old_dir = JOB_HISTORY.popitem(last=False)
        shutil.rmtree(old_dir, ignore_errors=True)


def _discover_presets() -> List[Dict[str, Any]]:
    candidates = [
        ("example1", "官方样例 1 (英文 · 3.9s)", DPVC_ROOT / "examples/wavs/example1.wav"),
        ("example2", "官方样例 2 (英文 · 8.5s)", DPVC_ROOT / "examples/wavs/example2.wav"),
        ("example3", "官方样例 3 (英文)", DPVC_ROOT / "examples/wavs/example3.wav"),
        ("case2_male", "LibriSpeech Case 2 男声 (112 Hz · 4.6s)", PROJECT_ROOT / "outputs/phase2_eval/original_wavs/1188-133604-0017.wav"),
        ("case3_female", "LibriSpeech Case 3 女声 (239 Hz · 5.3s)", PROJECT_ROOT / "outputs/phase2_eval/original_wavs/1580-141083-0010.wav"),
    ]
    out = []
    for pid, label, path in candidates:
        if path.exists():
            info = sf.info(str(path))
            out.append({
                "id": pid,
                "label": label,
                "duration_sec": round(float(info.duration), 2),
                "samplerate": int(info.samplerate),
                "path": str(path),
            })
    return out


def compute_privacy_report(sigma: float, uses_dppitch: bool, mu_pitch: float) -> Dict[str, Any]:
    mu_paper = sigma_to_mu(sigma)
    eer_paper = theoretical_eer_lower_bound(mu_paper)
    mu_strict_s = float("inf") if sigma == 0 else 2.0 / float(sigma)
    if uses_dppitch and sigma > 0:
        mu_total = composed_gdp_mu(mu_strict_s, mu_pitch)
    else:
        mu_total = mu_strict_s
    eer_strict = exact_eer_lower_bound(mu_total)

    def _fmt(v: float) -> Optional[float]:
        return None if math.isinf(v) else round(v, 4)

    return {
        "sigma": round(float(sigma), 3),
        "mu_paper": _fmt(mu_paper),
        "eer_lower_bound_paper_pct": round(eer_paper * 100.0, 2),
        "mu_timbre_strict2U": _fmt(mu_strict_s),
        "mu_pitch_strict2U": round(float(mu_pitch), 3) if uses_dppitch else None,
        "mu_total_strict2U": _fmt(mu_total),
        "eer_lower_bound_strict2U_pct": round(eer_strict * 100.0, 2),
    }


# ---------------------------------------------------------------------------
# FastAPI App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="DP-VOXLET Speaker Anonymization API",
    description="Provable Speaker Anonymization with Improved β-DP-VAE, Variance Shrinkage & DP-Pitch",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", response_class=HTMLResponse)
def index():
    html_path = STATIC_DIR / "index.html"
    if not html_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found")
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/api/health")
def api_health():
    return {
        "status": "ok",
        "service": "DP-VOXLET Web & REST API",
        "modes": list(MODE_CATALOG.keys()),
        **REGISTRY.status(),
    }


@app.get("/api/modes")
def api_modes():
    return {"modes": [{"id": k, **v} for k, v in MODE_CATALOG.items()]}


@app.get("/api/presets")
def api_presets():
    presets = _discover_presets()
    return {"presets": [{k: v for k, v in p.items() if k != "path"} for p in presets]}


@app.get("/api/privacy-info")
def api_privacy_info(
    sigma: float = Query(2.0, ge=0.0, le=20.0),
    mode: str = Query("ns3_ext1"),
    mu_pitch: float = Query(0.4, gt=0.05, le=5.0),
):
    if mode not in MODE_CATALOG:
        raise HTTPException(status_code=400, detail=f"Invalid mode: {mode}")
    return compute_privacy_report(sigma, MODE_CATALOG[mode]["uses_dppitch"], mu_pitch)


@app.get("/api/gallery")
def api_gallery():
    available = []
    for item in GALLERY_ITEMS:
        if (FIG_DIR / item["file"]).exists():
            available.append({**item, "url": f"/api/figures/{item['file']}"})
    return {"figures": available}


@app.get("/api/figures/{filename}")
def api_figure_file(filename: str):
    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Invalid filename")
    path = FIG_DIR / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail="Figure not found")
    return FileResponse(str(path), media_type="image/png")


@app.get("/api/jobs/{job_id}/{artifact}")
def api_job_artifact(job_id: str, artifact: str):
    if artifact not in ("original.wav", "anonymized.wav", "comparison.png"):
        raise HTTPException(status_code=400, detail="Invalid artifact")
    if not job_id.isalnum():
        raise HTTPException(status_code=400, detail="Invalid job_id")
    path = JOBS_DIR / job_id / artifact
    if not path.exists():
        raise HTTPException(status_code=404, detail="Artifact not found")
    media = "image/png" if artifact.endswith(".png") else "audio/wav"
    return FileResponse(str(path), media_type=media)


@app.post("/api/anonymize")
async def api_anonymize(
    audio: Optional[UploadFile] = File(default=None),
    preset_id: Optional[str] = Form(default=None),
    mode: str = Form(default="ns3_ext1"),
    sigma: float = Form(default=2.0),
    mu_pitch: float = Form(default=0.4),
    seed: Optional[str] = Form(default=None),
    run_analysis: bool = Form(default=True),
):
    if mode not in MODE_CATALOG:
        raise HTTPException(status_code=400, detail=f"Unsupported mode: {mode}")
    if sigma < 0 or sigma > 20:
        raise HTTPException(status_code=400, detail="sigma must be between 0 and 20")

    parsed_seed: Optional[int] = None
    if seed is not None and str(seed).strip() != "":
        try:
            parsed_seed = int(str(seed).strip())
        except ValueError:
            raise HTTPException(status_code=400, detail="seed must be an integer or empty")

    job_id = uuid.uuid4().hex[:12]
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    JOB_HISTORY[job_id] = job_dir
    _prune_old_jobs()

    # 1. Resolve input audio (uploaded file or preset)
    raw_input_path: Optional[Path] = None
    source_name = ""
    if audio is not None and audio.filename:
        ext = Path(audio.filename).suffix or ".wav"
        raw_input_path = job_dir / f"upload{ext}"
        content = await audio.read()
        if not content:
            raise HTTPException(status_code=400, detail="Uploaded audio file is empty")
        raw_input_path.write_bytes(content)
        source_name = audio.filename
    elif preset_id:
        presets = {p["id"]: p for p in _discover_presets()}
        if preset_id not in presets:
            raise HTTPException(status_code=404, detail=f"Preset not found: {preset_id}")
        raw_input_path = Path(presets[preset_id]["path"])
        source_name = presets[preset_id]["label"]
    else:
        raise HTTPException(status_code=400, detail="Please upload an audio file or select a preset_id")

    orig_wav = job_dir / "original.wav"
    anon_wav = job_dir / "anonymized.wav"
    comp_png = job_dir / "comparison.png"

    mode_info = MODE_CATALOG[mode]
    target_sr = 22050 if mode_info["backend"] == "openvoice" else 16000

    try:
        prepared_path, input_dur = prepare_input_wav(raw_input_path, str(job_dir), target_sr=target_sr)
        shutil.copy2(prepared_path, orig_wav)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Audio decoding failed: {exc}")

    # 2. Run thread-safe model inference
    with REGISTRY.lock:
        t0 = time.perf_counter()
        pitch_info: Optional[Dict[str, Any]] = None
        vc_input_wav = str(orig_wav)

        if mode_info["uses_dppitch"] and sigma > 0:
            pitch_wav = job_dir / "pitch_shifted.wav"
            pitch_seed = parsed_seed + 1009 if parsed_seed is not None else None
            pitch_info = apply_dp_pitch_shift(
                input_wav=orig_wav,
                output_wav=pitch_wav,
                mu_pitch=mu_pitch,
                seed=pitch_seed,
                formant_warp_strength=0.0,
            )
            vc_input_wav = str(pitch_wav)

        wall_hit_pct: Optional[float] = None
        if mode == "openvoice_official":
            ov_vc, ov_anon = REGISTRY.get_openvoice()
            ov_anon.anonymize(vc_input_wav, str(anon_wav), noise_level=sigma, seed=parsed_seed)
        elif mode == "ns3_official":
            ns3_vc, ns3_anon = REGISTRY.get_ns3()
            ns3_anon.anonymize(vc_input_wav, str(anon_wav), noise_level=sigma, seed=parsed_seed)
        elif mode in ("ns3_ext1", "ns3_ext1_dppitch"):
            ns3_vc, _ = REGISTRY.get_ns3()
            imp_vae = REGISTRY.get_ns3_improved_vae()
            imp_vae.set_noise_mult(sigma if sigma > 0 else None)
            imp_vae.set_postproc_mode("variance_shrinkage")
            src_emb = ns3_vc.extract_embedding(vc_input_wav)
            with torch.inference_mode():
                tgt_emb = imp_vae(src_emb.squeeze(-1), seed=parsed_seed)
            wall_hit_pct = round(imp_vae.last_dp_stats.get("wall_hit_rate", 0.0) * 100.0, 2)
            ns3_vc.inference(vc_input_wav, str(anon_wav), src_emb, tgt_emb)

        infer_sec = round(time.perf_counter() - t0, 3)

        # 3. Optional real-time acoustic & privacy-utility analysis
        analysis: Dict[str, Any] = {"enabled": False}
        if run_analysis and not REGISTRY.light_mode:
            t_ana = time.perf_counter()
            ecapa_cos = REGISTRY.compute_ecapa_cosine(orig_wav, anon_wav)
            prosody = compute_prosody_metrics(orig_wav, anon_wav)
            orig_asr = REGISTRY.transcribe(orig_wav)
            anon_asr = REGISTRY.transcribe(anon_wav)

            fig = plot_pair_comparison(
                orig_wav=orig_wav,
                anon_wav=anon_wav,
                out_png=comp_png,
                orig_label="Original Audio",
                anon_label=f"{mode_info['short_name']} (σ={sigma:g})",
                title=f"DP-VOXLET Real-Time Analysis ({mode_info['short_name']}, σ={sigma:g}, ECAPA Cos={ecapa_cos:.3f})",
            )
            plt.close(fig)

            analysis = {
                "enabled": True,
                "analysis_time_sec": round(time.perf_counter() - t_ana, 3),
                "ecapa_cosine_similarity": ecapa_cos,
                "privacy_drop_pct": round((1.0 - max(0.0, ecapa_cos)) * 100.0, 1),
                "orig_median_f0_hz": prosody["orig_median_f0_hz"],
                "anon_median_f0_hz": prosody["anon_median_f0_hz"],
                "f0_log_pearson_corr": prosody["f0_log_pearson_corr"],
                "orig_transcript": orig_asr,
                "anon_transcript": anon_asr,
                "comparison_plot_url": f"/api/jobs/{job_id}/comparison.png",
            }

    out_info = sf.info(str(anon_wav))
    privacy = compute_privacy_report(sigma, mode_info["uses_dppitch"], mu_pitch)

    return {
        "job_id": job_id,
        "source_name": source_name,
        "mode": mode,
        "mode_name": mode_info["name"],
        "device": REGISTRY.device,
        "seed": parsed_seed,
        "input_duration_sec": round(input_dur, 3),
        "output_duration_sec": round(float(out_info.duration), 3),
        "output_sample_rate": int(out_info.samplerate),
        "inference_time_sec": infer_sec,
        "wall_hit_pct": wall_hit_pct,
        "pitch_shift_info": pitch_info,
        "privacy": privacy,
        "original_audio_url": f"/api/jobs/{job_id}/original.wav",
        "anonymized_audio_url": f"/api/jobs/{job_id}/anonymized.wav",
        "analysis": analysis,
    }


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run(app, host="0.0.0.0", port=port)
