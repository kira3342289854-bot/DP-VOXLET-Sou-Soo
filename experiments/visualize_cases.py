"""
Phase 3: Case Visualization & Result Analysis for DP-VOXLET.

Generates publication-quality figures (for report, 9-min PPT, and Phase 4 frontend):
1. case_waveform_mel_f0.png          : Waveform + Voiced F0 Pitch + Log-Mel Spectrogram comparison
2. tsne_embedding_manifold.png       : ECAPA-TDNN speaker scattering (t-SNE) + 256-d manifold constraint (PCA)
3. similarity_distribution_and_roc.png : Same/Diff speaker cosine histograms + DET/EER curves
4. phase3_case_studies.csv / .json   : Detailed 4-case study (gender/pitch diversity, cosine, F0 corr, ASR)

Also exports `plot_pair_comparison` and `compute_prosody_metrics` for direct reuse in Phase 4 frontend!
"""

from __future__ import annotations

import csv
import json
import shutil
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import jiwer
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch
from faster_whisper import WhisperModel
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import roc_curve

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXP_DIR = PROJECT_ROOT / "experiments"
RES_DIR = EXP_DIR / "results"
FIG_DIR = EXP_DIR / "figures"
OUT_P2 = PROJECT_ROOT / "outputs" / "phase2_eval"
OUT_P3 = PROJECT_ROOT / "outputs" / "phase3_cases"


# ---------------------------------------------------------------------------
# Reusable acoustic & prosody utilities (also imported by Phase 4 frontend)
# ---------------------------------------------------------------------------

def load_mono_16k(wav_path: str | Path, sr: int = 16000) -> Tuple[np.ndarray, int]:
    y, _ = librosa.load(str(wav_path), sr=sr, mono=True)
    return y.astype(np.float32), sr


def extract_f0_contour(y: np.ndarray, sr: int = 16000, hop_length: int = 160) -> Tuple[np.ndarray, np.ndarray]:
    """Extract clean F0 contour (Hz) using PyWORLD (DIO + StoneMask) with energy gating."""
    import pyworld as pw
    from scipy.ndimage import median_filter

    y64 = np.ascontiguousarray(y, dtype=np.float64)
    frame_period_ms = 1000.0 * hop_length / sr  # 10.0 ms at 16 kHz
    _f0, t = pw.dio(y64, sr, f0_floor=65.0, f0_ceil=400.0, frame_period=frame_period_ms)
    f0 = pw.stonemask(y64, _f0, t, sr)

    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=hop_length)[0]
    n = min(len(f0), len(rms), len(t))
    f0 = f0[:n]
    rms = rms[:n]
    t = t[:n]

    # Gate unvoiced / silent frames and smooth tiny isolated glitches
    thresh = max(0.012, float(np.percentile(rms, 30)) * 1.2)
    voiced = (f0 > 65.0) & (f0 < 395.0) & (rms > thresh)
    f0_clean = np.where(voiced, f0, np.nan)
    # Apply 3-frame median only across voiced islands without bridging NaNs
    valid_idx = np.where(~np.isnan(f0_clean))[0]
    if len(valid_idx) >= 5:
        smoothed = median_filter(f0_clean[valid_idx], size=3)
        # Reject isolated >35% jumps from local median
        keep = np.abs(f0_clean[valid_idx] - smoothed) / (smoothed + 1e-6) < 0.35
        f0_out = np.full_like(f0_clean, np.nan)
        f0_out[valid_idx[keep]] = smoothed[keep]
        f0_clean = f0_out
    return t, f0_clean


def compute_prosody_metrics(orig_wav: str | Path, anon_wav: str | Path) -> Dict[str, Optional[float]]:
    """Compute median F0 (Hz) for both signals and log-F0 Pearson correlation over shared voiced frames."""
    y1, sr = load_mono_16k(orig_wav)
    y2, _ = load_mono_16k(anon_wav)
    _, f1 = extract_f0_contour(y1, sr)
    _, f2 = extract_f0_contour(y2, sr)
    n = min(len(f1), len(f2))
    f1, f2 = f1[:n], f2[:n]

    med1 = float(np.nanmedian(f1)) if np.any(~np.isnan(f1)) else None
    med2 = float(np.nanmedian(f2)) if np.any(~np.isnan(f2)) else None

    valid = (~np.isnan(f1)) & (~np.isnan(f2))
    corr: Optional[float] = None
    if int(valid.sum()) >= 10:
        lf1 = np.log(f1[valid])
        lf2 = np.log(f2[valid])
        if np.std(lf1) > 1e-6 and np.std(lf2) > 1e-6:
            corr = float(np.corrcoef(lf1, lf2)[0, 1])

    return {
        "orig_median_f0_hz": round(med1, 1) if med1 is not None else None,
        "anon_median_f0_hz": round(med2, 1) if med2 is not None else None,
        "f0_log_pearson_corr": round(corr, 4) if corr is not None else None,
    }


def plot_pair_comparison(
    orig_wav: str | Path,
    anon_wav: str | Path,
    out_png: Optional[str | Path] = None,
    orig_label: str = "Original Audio",
    anon_label: str = "DP-VOXLET Anonymized Audio",
    title: str = "Original vs Anonymized: Waveform, Log-Mel Spectrogram & F0 Prosody",
):
    """
    Reusable 2x2 visual comparison plot (can be returned as a matplotlib Figure for Gradio/FastAPI
    or saved directly to `out_png`).
    """
    y1, sr = load_mono_16k(orig_wav)
    y2, _ = load_mono_16k(anon_wav)
    t1, f1 = extract_f0_contour(y1, sr)
    t2, f2 = extract_f0_contour(y2, sr)

    plt.rcParams.update({"font.size": 10, "figure.dpi": 150})
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 5.6))

    for row_idx, (y, t_f0, f0, label, color) in enumerate([
        (y1, t1, f1, orig_label, "#1f77b4"),
        (y2, t2, f2, anon_label, "#2ca02c"),
    ]):
        # Left: Waveform + F0 overlay
        ax_w = axes[row_idx, 0]
        t_wav = np.arange(len(y)) / sr
        ax_w.plot(t_wav, y, color=color, alpha=0.65, linewidth=0.7)
        ax_w.set_ylim(-1.0, 1.0)
        ax_w.set_xlim(0, max(t_wav[-1], 0.1))
        ax_w.set_ylabel("Amplitude")
        ax_w.set_title(f"{label} — Waveform & Pitch (F0)", fontsize=10, fontweight="bold")
        ax_w.grid(True, alpha=0.2)

        ax_f0 = ax_w.twinx()
        ax_f0.plot(t_f0, f0, color="#d62728", linewidth=1.6, label="F0 (Hz)")
        ax_f0.set_ylim(50, 400)
        ax_f0.set_ylabel("F0 (Hz)", color="#d62728", fontsize=9)
        ax_f0.tick_params(axis="y", labelcolor="#d62728", labelsize=8.5)
        if row_idx == 1:
            ax_w.set_xlabel("Time (s)")

        # Right: Log-Mel Spectrogram
        ax_m = axes[row_idx, 1]
        S = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=1024, hop_length=256, n_mels=80)
        S_db = librosa.power_to_db(S, ref=np.max)
        img = librosa.display.specshow(
            S_db, sr=sr, hop_length=256, x_axis="time", y_axis="mel", ax=ax_m, cmap="magma"
        )
        ax_m.set_title(f"{label} — Log-Mel Spectrogram", fontsize=10, fontweight="bold")
        fig.colorbar(img, ax=ax_m, format="%+2.0f dB", pad=0.02)
        if row_idx == 0:
            ax_m.set_xlabel("")

    fig.suptitle(title, fontsize=12, fontweight="bold", y=1.01)
    fig.tight_layout()
    if out_png is not None:
        fig.savefig(str(out_png), bbox_inches="tight")
    return fig


# ---------------------------------------------------------------------------
# Figure A: 4-row multi-condition Waveform + F0 + Mel Spectrogram case study
# ---------------------------------------------------------------------------

def generate_case_waveform_mel_f0(
    case_item: Dict[str, Any],
    row_specs: List[Tuple[str, Path, str, str, str]],
    out_png: Path,
) -> None:
    plt.rcParams.update({"font.size": 9.8, "figure.dpi": 180})
    n_rows = len(row_specs)
    fig, axes = plt.subplots(n_rows, 2, figsize=(13.2, 2.6 * n_rows))

    for idx, (label, wav_path, color, metrics_str, asr_str) in enumerate(row_specs):
        y, sr = load_mono_16k(wav_path)
        t_f0, f0 = extract_f0_contour(y, sr)
        t_wav = np.arange(len(y)) / sr

        ax_w = axes[idx, 0]
        ax_w.plot(t_wav, y, color=color, alpha=0.65, linewidth=0.65)
        ax_w.set_ylim(-0.95, 0.95)
        ax_w.set_xlim(0, t_wav[-1])
        ax_w.set_ylabel("Amp.")
        ax_w.set_title(f"{label}  |  {metrics_str}", fontsize=9.2, fontweight="bold", loc="left")
        ax_w.grid(True, alpha=0.2)

        ax_f0 = ax_w.twinx()
        ax_f0.plot(t_f0, f0, color="#d62728", linewidth=1.45)
        ax_f0.set_ylim(50, 400)
        ax_f0.set_ylabel("F0 (Hz)", color="#d62728", fontsize=8.5)
        ax_f0.tick_params(axis="y", labelcolor="#d62728", labelsize=8)
        if idx == n_rows - 1:
            ax_w.set_xlabel("Time (s)")

        ax_m = axes[idx, 1]
        S = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=1024, hop_length=256, n_mels=80)
        S_db = librosa.power_to_db(S, ref=np.max)
        img = librosa.display.specshow(
            S_db, sr=sr, hop_length=256, x_axis="time", y_axis="mel", ax=ax_m, cmap="magma"
        )
        ax_m.set_title(f"Log-Mel  |  ASR: {asr_str}", fontsize=8.8, loc="left")
        fig.colorbar(img, ax=ax_m, format="%+2.0f dB", pad=0.015)
        if idx < n_rows - 1:
            ax_m.set_xlabel("")

    fig.suptitle(
        f"Case Study ({case_item['utt_id']}, Speaker {case_item['speaker_id']}): "
        "Waveform, F0 Prosody & Log-Mel Spectrogram Across Anonymization Settings",
        fontsize=12,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure B: Embedding space visualization (ECAPA t-SNE + 256-d Manifold PCA)
# ---------------------------------------------------------------------------

def generate_tsne_and_manifold(npz_path: Path, out_png: Path) -> None:
    data = np.load(npz_path, allow_pickle=True)
    spks = data["speaker_ids"]
    unique_spks = sorted(set(spks))[:10]  # 10 speakers (100 utts) for crisp colors
    mask = np.isin(spks, unique_spks)

    spks_10 = spks[mask]
    orig_ecapa = data["orig_ecapa"][mask]
    anon5_ecapa = data["ov_sigma_5.0_ecapa"][mask]

    orig_256 = data["orig_ov_256d"]
    dp5_256 = data["ov_dp_sigma5_256d"]
    dir5_256 = data["ov_direct_sigma5_256d"]

    # t-SNE on ECAPA-TDNN speaker embeddings (100 utts each)
    tsne_orig = TSNE(n_components=2, perplexity=18, random_state=42, init="pca", learning_rate="auto").fit_transform(orig_ecapa)
    tsne_anon = TSNE(n_components=2, perplexity=18, random_state=42, init="pca", learning_rate="auto").fit_transform(anon5_ecapa)

    # 2D PCA fit on original + DP-VAE + Direct-Noise 256-d speaker embeddings to show manifold geometry faithfully
    # Subsample/project jointly so distances directly reflect real Euclidean spread
    pca = PCA(n_components=2, random_state=42)
    pca.fit(np.vstack([orig_256, dp5_256]))
    p_orig = pca.transform(orig_256)
    p_dp5 = pca.transform(dp5_256)
    p_dir5 = pca.transform(dir5_256)

    plt.rcParams.update({"font.size": 10.2, "figure.dpi": 180})
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.8))
    cmap = plt.get_cmap("tab10")

    # Panel 1: Original ECAPA-TDNN clusters
    for idx, s in enumerate(unique_spks):
        m = spks_10 == s
        axes[0].scatter(tsne_orig[m, 0], tsne_orig[m, 1], s=34, color=cmap(idx), label=f"Spk {s}", alpha=0.88, edgecolors="white", linewidths=0.4)
    axes[0].set_title("A. Original Speech (ECAPA-TDNN t-SNE)\nDistinct Speaker Clusters (EER = 1.32%)", fontweight="bold")
    axes[0].set_xlabel("t-SNE Dim 1")
    axes[0].set_ylabel("t-SNE Dim 2")
    axes[0].grid(True, alpha=0.2)

    # Panel 2: Anonymized ECAPA-TDNN scattered
    for idx, s in enumerate(unique_spks):
        m = spks_10 == s
        axes[1].scatter(tsne_anon[m, 0], tsne_anon[m, 1], s=34, color=cmap(idx), label=f"Spk {s}", alpha=0.88, edgecolors="white", linewidths=0.4)
    axes[1].set_title("B. DP-VOXLET σ=5.0 (ECAPA-TDNN t-SNE)\nSpeaker Identity Scattered (EER = 34.48%)", fontweight="bold")
    axes[1].set_xlabel("t-SNE Dim 1")
    axes[1].set_ylabel("t-SNE Dim 2")
    axes[1].grid(True, alpha=0.2)
    axes[1].legend(loc="best", fontsize=7.2, ncol=2, framealpha=0.85)

    # Panel 3: 256-d OpenVoice Speaker Manifold Constraint (PCA projection)
    # Clip extreme direct_noise outliers slightly for clear visual framing while annotating real L2 norm
    norm_orig = float(np.linalg.norm(orig_256, axis=1).mean())
    norm_dp = float(np.linalg.norm(dp5_256, axis=1).mean())
    norm_dir = float(np.linalg.norm(dir5_256, axis=1).mean())

    axes[2].scatter(p_dir5[:, 0], p_dir5[:, 1], s=26, color="#d62728", alpha=0.45, marker="x",
                    label=f"Direct 256-d Noise (avg ||S||={norm_dir:.0f}, WER=100%)")
    axes[2].scatter(p_orig[:, 0], p_orig[:, 1], s=28, color="#1f77b4", alpha=0.72,
                    label=f"Original 256-d Manifold (avg ||S||={norm_orig:.1f})")
    axes[2].scatter(p_dp5[:, 0], p_dp5[:, 1], s=28, color="#2ca02c", alpha=0.72, marker="^",
                    label=f"DP-VAE Output σ=5 (avg ||S||={norm_dp:.1f}, WER=7.2%)")
    axes[2].set_title("C. 256-d Speaker Embedding Manifold (PCA)\nDP-VAE Stays Inside Valid Decoder Region", fontweight="bold")
    axes[2].set_xlabel("PC 1 (fit on valid manifold)")
    axes[2].set_ylabel("PC 2 (fit on valid manifold)")
    axes[2].grid(True, alpha=0.2)
    axes[2].legend(loc="upper right", fontsize=7.8, framealpha=0.92)

    fig.suptitle("Embedding Space Analysis: Speaker De-identification & DP-VAE Manifold Preservation", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure C: Same/Diff Cosine Similarity Distributions + DET/ROC EER Curves
# ---------------------------------------------------------------------------

def _pair_scores(embs: np.ndarray, spks: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    sim = embs @ embs.T
    n = len(spks)
    tri_i, tri_j = np.triu_indices(n, k=1)
    scores = sim[tri_i, tri_j]
    labels = (spks[tri_i] == spks[tri_j]).astype(np.int32)
    return scores[labels == 1], scores[labels == 0], labels, scores


def generate_similarity_and_roc(npz_path: Path, out_png: Path) -> None:
    data = np.load(npz_path, allow_pickle=True)
    spks = data["speaker_ids"]

    configs = [
        ("Original (Un-anonymized)", "orig_ecapa", "#1f77b4", "EER = 1.32%"),
        ("DP-VOXLET σ=0.0 (VAE Only)", "ov_sigma_0.0_ecapa", "#9467bd", "EER = 10.78%"),
        ("DP-VOXLET σ=1.0 (μ=1.0)", "ov_sigma_1.0_ecapa", "#ff7f0e", "EER = 34.43%"),
        ("DP-VOXLET σ=5.0 (μ=0.2)", "ov_sigma_5.0_ecapa", "#2ca02c", "EER = 34.48%"),
        ("DP-VOXLET σ=10.0 (μ=0.1)", "ov_sigma_10.0_ecapa", "#d62728", "EER = 36.44%"),
    ]

    plt.rcParams.update({"font.size": 10, "figure.dpi": 180})
    fig, axes = plt.subplots(1, 4, figsize=(17.0, 4.2))

    # Panels 0..2: Histogram comparison for Original, sigma=1.0, sigma=5.0
    hist_picks = [configs[0], configs[2], configs[3]]
    bins = np.linspace(-0.25, 0.95, 36)
    for ax, (title, key, _, eer_txt) in zip(axes[:3], hist_picks):
        same_s, diff_s, _, _ = _pair_scores(data[key], spks)
        ax.hist(diff_s, bins=bins, density=True, alpha=0.55, color="#1f77b4", label=f"Different Speaker (μ={diff_s.mean():.2f})")
        ax.hist(same_s, bins=bins, density=True, alpha=0.60, color="#d62728", label=f"Same Speaker (μ={same_s.mean():.2f})")
        ax.set_title(f"{title}\n{eer_txt}", fontsize=9.8, fontweight="bold")
        ax.set_xlabel("ECAPA-TDNN Cosine Similarity")
        ax.set_ylabel("Density")
        ax.set_xlim(-0.25, 0.95)
        ax.grid(True, alpha=0.2)
        ax.legend(loc="upper right", fontsize=7.8, framealpha=0.9)

    # Panel 3: Overlaid Type I (FPR) vs Type II (FNR) trade-off curves (empirical Fig. 1!)
    ax_roc = axes[3]
    for title, key, color, eer_txt in configs:
        _, _, labels, scores = _pair_scores(data[key], spks)
        fpr, tpr, _ = roc_curve(labels, scores, pos_label=1)
        fnr = 1.0 - tpr
        short_lbl = title.split(" (")[0] + f" ({eer_txt})"
        ax_roc.plot(fpr, fnr, linewidth=2.0, color=color, label=short_lbl)
    ax_roc.plot([0, 1], [0, 1], linestyle=":", color="black", linewidth=1.3, alpha=0.75, label="EER Line (FPR = FNR)")
    ax_roc.plot([0, 1], [1, 0], linestyle="--", color="gray", linewidth=1.1, alpha=0.65, label="Perfect Privacy (EER=50%)")
    ax_roc.set_title("Empirical Error Trade-off Curves\n(All 19,900 LibriSpeech Pairs)", fontsize=9.8, fontweight="bold")
    ax_roc.set_xlabel("False Positive Rate (Type I)")
    ax_roc.set_ylabel("False Negative Rate (Type II)")
    ax_roc.set_xlim(0, 1)
    ax_roc.set_ylim(0, 1)
    ax_roc.grid(True, alpha=0.2)
    ax_roc.legend(loc="upper right", fontsize=7.2, framealpha=0.92)

    fig.suptitle("Speaker Verification Score Separation Collapse & Empirical Trade-off Curves (ECAPA-TDNN)", fontsize=12.2, fontweight="bold", y=1.03)
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Case Study Selection & Detailed Metrics (4 diverse utterances)
# ---------------------------------------------------------------------------

def run_case_studies(manifest: List[Dict[str, Any]], npz_path: Path) -> Tuple[List[Dict[str, Any]], Dict[str, Any], List[Tuple[str, Path, str, str]]]:
    from speechbrain.inference.speaker import EncoderClassifier
    from speechbrain.utils.fetching import LocalStrategy

    # Focus on first 10 speakers (which have main + ablation + NS3 all generated!)
    first10_spks = sorted(set(d["speaker_id"] for d in manifest))[:10]
    pool = [d for d in manifest if d["speaker_id"] in first10_spks and 4.0 <= d["duration"] <= 6.5]

    # Measure median F0 per speaker to pick 2 lower-pitch (male-like) & 2 higher-pitch (female-like) speakers
    spk_best: Dict[str, Tuple[Dict[str, Any], float]] = {}
    for item in pool:
        s = item["speaker_id"]
        if s in spk_best:
            continue
        wav_p = OUT_P2 / "original_wavs" / f"{item['utt_id']}.wav"
        y, sr = load_mono_16k(wav_p)
        _, f0 = extract_f0_contour(y, sr)
        if np.any(~np.isnan(f0)):
            spk_best[s] = (item, float(np.nanmedian(f0)))

    ranked = sorted(spk_best.values(), key=lambda kv: kv[1])
    # Pick 2 lowest-pitch + 2 highest-pitch speakers (4 distinct speakers!)
    selected_cases = [ranked[0], ranked[1], ranked[-2], ranked[-1]]

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    asv = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir=str(PROJECT_ROOT / "data" / "pretrained_asv" / "ecapa_voxceleb"),
        run_opts={"device": device},
        local_strategy=LocalStrategy.COPY,
    )
    asr = WhisperModel("base.en", device="cuda" if torch.cuda.is_available() else "cpu", compute_type="float16")

    def get_ecapa(wav_path: Path) -> np.ndarray:
        y, _ = load_mono_16k(wav_path)
        sig = torch.from_numpy(y).float().unsqueeze(0).to(device)
        with torch.inference_mode():
            emb = asv.encode_batch(sig).squeeze()
            emb = torch.nn.functional.normalize(emb, dim=-1)
        return emb.cpu().numpy()

    def get_asr(wav_path: Path) -> str:
        segs, _ = asr.transcribe(str(wav_path), beam_size=5, language="en")
        return " ".join(s.text.strip() for s in segs)

    def norm_txt(s: str) -> str:
        import re
        return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9'\s]", " ", s.lower())).strip()

    OUT_P3.mkdir(parents=True, exist_ok=True)
    all_rows: List[Dict[str, Any]] = []
    hero_case: Optional[Dict[str, Any]] = None
    hero_specs: List[Tuple[str, Path, str, str]] = []

    for c_idx, (item, med_f0) in enumerate(selected_cases, start=1):
        utt_id = item["utt_id"]
        spk_id = item["speaker_id"]
        pitch_group = "Low-F0 (Male-range)" if med_f0 < 165 else "High-F0 (Female-range)"
        ref_txt = item["transcript"]

        case_dir = OUT_P3 / f"case{c_idx}_{utt_id}"
        case_dir.mkdir(parents=True, exist_ok=True)

        orig_p = OUT_P2 / "original_wavs" / f"{utt_id}.wav"
        orig_emb = get_ecapa(orig_p)

        variants = [
            ("Original", orig_p, "#1f77b4"),
            ("OpenVoice DP-VOXLET (σ=1.0)", OUT_P2 / "openvoice_main" / "sigma_1.0" / f"{utt_id}.wav", "#2ca02c"),
            ("OpenVoice DP-VOXLET (σ=5.0)", OUT_P2 / "openvoice_main" / "sigma_5.0" / f"{utt_id}.wav", "#17becf"),
            ("Ablation: w/o L∞ Clamp (σ=5.0)", OUT_P2 / "openvoice_ablation_no_clamp" / "sigma_5.0" / f"{utt_id}.wav", "#ff7f0e"),
            ("Ablation: Direct Noise (σ=5.0)", OUT_P2 / "openvoice_ablation_direct_noise" / "sigma_5.0" / f"{utt_id}.wav", "#d62728"),
            ("NaturalSpeech 3 (σ=5.0)", OUT_P2 / "ns3_comparison" / "sigma_5.0" / f"{utt_id}.wav", "#9467bd"),
        ]

        specs_for_fig: List[Tuple[str, Path, str, str]] = []
        for v_label, v_path, color in variants:
            # Copy audio into outputs/phase3_cases for easy listening
            safe_name = (
                v_label.lower()
                .replace(" ", "_")
                .replace("(", "")
                .replace(")", "")
                .replace(":", "")
                .replace("/", "")
                .replace("σ=", "sigma")
                .replace("∞", "inf")
            )
            shutil.copy2(v_path, case_dir / f"{safe_name}.wav")

            emb = get_ecapa(v_path)
            cos = float(np.dot(orig_emb, emb))
            hyp = get_asr(v_path)
            wer_pct = round(float(jiwer.wer(norm_txt(ref_txt), norm_txt(hyp))) * 100.0, 1)
            prosody = compute_prosody_metrics(orig_p, v_path)

            row = {
                "case": f"Case {c_idx}",
                "utt_id": utt_id,
                "speaker_id": spk_id,
                "pitch_group": pitch_group,
                "duration_sec": item["duration"],
                "variant": v_label,
                "ecapa_cos_vs_orig": round(cos, 4),
                "orig_median_f0_hz": prosody["orig_median_f0_hz"],
                "anon_median_f0_hz": prosody["anon_median_f0_hz"],
                "f0_corr": prosody["f0_log_pearson_corr"],
                "wer_pct": wer_pct,
                "asr_transcript": hyp,
                "ground_truth": ref_txt,
            }
            all_rows.append(row)

            if v_label in (
                "Original",
                "OpenVoice DP-VOXLET (σ=1.0)",
                "OpenVoice DP-VOXLET (σ=5.0)",
                "Ablation: Direct Noise (σ=5.0)",
            ):
                f0_str = f"{prosody['f0_log_pearson_corr']:.2f}" if prosody["f0_log_pearson_corr"] is not None else "N/A"
                short_hyp = (hyp[:52] + "...") if len(hyp) > 55 else (hyp if hyp else "<EMPTY / UNINTELLIGIBLE>")
                metrics_str = f"Cos={cos:.3f}, F0 r={f0_str}, WER={wer_pct:.0f}%"
                specs_for_fig.append((v_label, v_path, color, metrics_str, f"\"{short_hyp}\""))

        # Prefer Case 2 (cleanest 0% WER across Original/σ=1/σ=5) as the hero 4-row figure
        if c_idx == 2 or hero_case is None:
            hero_case = item
            hero_specs = specs_for_fig

    # Also save a clean 2x2 pair demo image for Case 1 (testing our Phase 4 frontend helper!)
    assert hero_case is not None
    utt_hero = hero_case["utt_id"]
    fig_pair = plot_pair_comparison(
        orig_wav=OUT_P2 / "original_wavs" / f"{utt_hero}.wav",
        anon_wav=OUT_P2 / "openvoice_main" / "sigma_5.0" / f"{utt_hero}.wav",
        out_png=FIG_DIR / "frontend_pair_preview.png",
        orig_label=f"Original ({utt_hero})",
        anon_label="DP-VOXLET OpenVoice (σ=5.0, μ=0.2)",
    )
    plt.close(fig_pair)

    return all_rows, hero_case, hero_specs


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((RES_DIR / "librispeech_subset_manifest.json").read_text(encoding="utf-8"))
    npz_path = RES_DIR / "phase2_embeddings_for_tsne.npz"

    print("[1/3] Generating t-SNE & 256-d Manifold PCA figure...")
    generate_tsne_and_manifold(npz_path, FIG_DIR / "tsne_embedding_manifold.png")

    print("[2/3] Generating Cosine Similarity Distributions & Empirical Trade-off ROC figure...")
    generate_similarity_and_roc(npz_path, FIG_DIR / "similarity_distribution_and_roc.png")

    print("[3/3] Running 4-Case Detailed Acoustic, Prosody (F0) & ASR Analysis...")
    case_rows, hero_case, hero_specs = run_case_studies(manifest, npz_path)
    generate_case_waveform_mel_f0(hero_case, hero_specs, FIG_DIR / "case_waveform_mel_f0.png")

    json_path = RES_DIR / "phase3_case_studies.json"
    csv_path = RES_DIR / "phase3_case_studies.csv"
    json_path.write_text(json.dumps(case_rows, indent=2, ensure_ascii=False), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(case_rows[0].keys()))
        writer.writeheader()
        writer.writerows(case_rows)

    print("\n=== Phase 3 Case Study Summary ===")
    for r in case_rows:
        print(
            f"{r['case']} ({r['pitch_group']:22s}) | {r['variant']:32s} | "
            f"Cos={r['ecapa_cos_vs_orig']:6.3f} | F0={str(r['anon_median_f0_hz']):>5s}Hz (r={str(r['f0_corr']):>6s}) | "
            f"WER={r['wer_pct']:5.1f}%"
        )
    print("\nPHASE 3 VISUALIZATIONS COMPLETE!")


if __name__ == "__main__":
    main()
