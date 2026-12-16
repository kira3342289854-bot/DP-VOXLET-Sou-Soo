"""
Extension 2 (Line 2): Quantifying Assumption 1 Prosody Leakage & Progressive DP-Pitch Defense.

Experiments on the exact 100 LibriSpeech test-clean utterances (10 speakers x 10 utts):
1. Assumption 1 Leakage Probe:
   - Pure-prosody 6-feature speaker classifier (5-fold CV, random chance = 10.0%) on Original,
     OpenVoice Official, NS3+Ext1, OpenVoice+DP-Pitch, NS3+Ext1+DP-Pitch (at sigma=5.0).
   - Multi-utterance aggregation attack (K = 1, 2, 3, 5 utterances averaged per speaker) on ECAPA-TDNN.
2. Progressive Controlled Evaluation across sigma in {1.0, 2.0, 5.0, 10.0} (mu_pitch_strict = 0.4):
   - OpenVoice Official          -> OpenVoice Official + DP-Pitch
   - NS3 Official -> NS3 + Ext1  -> NS3 + Ext1 + DP-Pitch
   with exact strict-2U mu-GDP composition: mu_total = sqrt(mu_timbre_strict^2 + mu_pitch_strict^2).
3. Publication Figures & Side-by-Side Listening Pairs:
   - experiments/figures/ext2_assumption1_leakage_probe.png
   - experiments/figures/ext2_progressive_evolution.png
   - experiments/figures/ext2_pareto_final.png
   - outputs/ext2_listening_pairs/
"""

from __future__ import annotations

import csv
import json
import math
import re
import shutil
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

import jiwer
import librosa
import matplotlib.pyplot as plt
import numpy as np
import torch
from faster_whisper import WhisperModel
from scipy.interpolate import interp1d
from scipy.optimize import brentq
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from speechbrain.inference.speaker import EncoderClassifier
from speechbrain.utils.fetching import LocalStrategy
from tqdm import tqdm

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "code"))
sys.path.insert(0, str(PROJECT_ROOT / "code" / "dpvc"))

import dpvc
from dp_pitch import apply_dp_pitch_shift, composed_gdp_mu, exact_eer_lower_bound, extract_prosody_features
from improved_dpvae import ImprovedDPVAE


RES_DIR = PROJECT_ROOT / "experiments" / "results"
FIG_DIR = PROJECT_ROOT / "experiments" / "figures"
OUT_P2 = PROJECT_ROOT / "outputs" / "phase2_eval"
OUT_EXT1 = PROJECT_ROOT / "outputs" / "ext1_eval"
OUT_EXT2 = PROJECT_ROOT / "outputs" / "ext2_eval"
LISTEN_DIR = PROJECT_ROOT / "outputs" / "ext2_listening_pairs"


def normalize_en(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9'\s]", " ", s.lower())).strip()


def compute_wer(refs: List[str], hyps: List[str]) -> Tuple[float, float]:
    nr = [normalize_en(r) for r in refs]
    nh = [normalize_en(h) for h in hyps]
    return round(float(jiwer.wer(nr, nh)) * 100.0, 2), round(float(np.mean([1.0 if len(h) == 0 else 0.0 for h in nh])) * 100.0, 2)


def compute_eer(enroll: np.ndarray, trial: np.ndarray, spks: List[str], same_set: bool) -> float:
    sim = enroll @ trial.T
    n = len(spks)
    spk_arr = np.array(spks)
    labels, scores = [], []
    for i in range(n):
        j0 = i + 1 if same_set else 0
        for j in range(j0, n):
            if i == j:
                continue
            labels.append(1 if spk_arr[i] == spk_arr[j] else 0)
            scores.append(float(sim[i, j]))
    fpr, tpr, _ = roc_curve(np.array(labels), np.array(scores), pos_label=1)
    eer = float(brentq(lambda x: 1.0 - x - interp1d(fpr, tpr)(x), 0.0, 1.0))
    return round(eer * 100.0, 2)


def compute_multi_utt_eer(embs: np.ndarray, spks: List[str], k: int, n_trials: int = 300, seed: int = 42) -> float:
    """
    Multi-utterance aggregation attack:
    Attacker averages K anonymized ECAPA-TDNN embeddings from the same speaker to suppress
    independent per-utterance timbre noise and expose residual prosody/content identity.
    """
    if k == 1:
        return compute_eer(embs, embs, spks, same_set=True)

    rng = np.random.default_rng(seed)
    unique_spks = sorted(set(spks))
    spk_indices = {s: np.where(np.array(spks) == s)[0] for s in unique_spks}

    labels, scores = [], []
    # Same-speaker K-vs-K disjoint group pairs
    for _ in range(n_trials):
        s = unique_spks[int(rng.integers(0, len(unique_spks)))]
        idx = rng.permutation(spk_indices[s])
        e1 = embs[idx[:k]].mean(axis=0)
        e2 = embs[idx[k : 2 * k]].mean(axis=0)
        e1 /= np.linalg.norm(e1) + 1e-8
        e2 /= np.linalg.norm(e2) + 1e-8
        labels.append(1)
        scores.append(float(np.dot(e1, e2)))

    # Different-speaker K-vs-K pairs
    for _ in range(n_trials * 2):
        s1, s2 = rng.choice(unique_spks, size=2, replace=False)
        i1 = rng.choice(spk_indices[s1], size=k, replace=False)
        i2 = rng.choice(spk_indices[s2], size=k, replace=False)
        e1 = embs[i1].mean(axis=0)
        e2 = embs[i2].mean(axis=0)
        e1 /= np.linalg.norm(e1) + 1e-8
        e2 /= np.linalg.norm(e2) + 1e-8
        labels.append(0)
        scores.append(float(np.dot(e1, e2)))

    fpr, tpr, _ = roc_curve(np.array(labels), np.array(scores), pos_label=1)
    eer = float(brentq(lambda x: 1.0 - x - interp1d(fpr, tpr)(x), 0.0, 1.0))
    return round(eer * 100.0, 2)


def run_prosody_probe(wav_paths: List[str], spks: List[str]) -> Dict[str, float]:
    """5-fold stratified 10-speaker classification using ONLY 6 scalar PyWORLD prosody features."""
    feats = []
    med_f0s = []
    for p in wav_paths:
        d = extract_prosody_features(p)
        feats.append([
            d["median_f0_hz"],
            d["mean_log2_f0"],
            d["std_log2_f0"],
            d["p10_f0_hz"],
            d["p90_f0_hz"],
            d["voiced_ratio"],
        ])
        med_f0s.append(d["median_f0_hz"])
    X = np.array(feats, dtype=np.float64)
    y = np.array(spks)
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=1.0, random_state=42))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    acc = cross_val_score(clf, X, y, cv=cv, scoring="accuracy")
    return {
        "prosody_10spk_acc_pct": round(float(acc.mean()) * 100.0, 1),
        "prosody_10spk_std_pct": round(float(acc.std()) * 100.0, 1),
        "mean_median_f0_hz": round(float(np.mean(med_f0s)), 1),
        "std_median_f0_hz": round(float(np.std(med_f0s)), 1),
    }


@torch.inference_mode()
def extract_ecapa_batch(asv: EncoderClassifier, wav_paths: List[str], device: str) -> np.ndarray:
    embs = []
    for p in wav_paths:
        y, _ = librosa.load(p, sr=16000, mono=True)
        if y.size < 1600:
            y = np.pad(y, (0, 1600 - y.size))
        sig = torch.from_numpy(y).float().unsqueeze(0).to(device)
        e = asv.encode_batch(sig).squeeze()
        e = torch.nn.functional.normalize(e, dim=-1)
        embs.append(e.cpu().numpy())
    return np.stack(embs, axis=0)


def transcribe_batch(asr: WhisperModel, wav_paths: List[str]) -> List[str]:
    hyps = []
    for p in wav_paths:
        try:
            segs, _ = asr.transcribe(p, beam_size=5, language="en")
            hyps.append(" ".join(s.text.strip() for s in segs))
        except Exception:
            hyps.append("")
    return hyps


def load_improved_vae(ckpt_path: Path, device: str) -> ImprovedDPVAE:
    ckpt = torch.load(ckpt_path, map_location=device)
    cfg = {k: v for k, v in ckpt["config"].items() if k != "beta"}
    model = ImprovedDPVAE(**cfg).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_assumption1_probe(probe_rows: List[Dict[str, Any]], multi_utt_rows: List[Dict[str, Any]], out_png: Path) -> None:
    plt.rcParams.update({"font.size": 10.0, "figure.dpi": 180})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.8))

    # Left: Pure-prosody 10-speaker classification accuracy (Assumption 1 leakage proof)
    labels = [r["label"] for r in probe_rows]
    accs = [r["prosody_10spk_acc_pct"] for r in probe_rows]
    errs = [r["prosody_10spk_std_pct"] for r in probe_rows]
    colors = ["#4c72b0", "#dd8452", "#55a868", "#c44e52", "#2ca02c"]

    x = np.arange(len(labels))
    bars = ax1.bar(x, accs, yerr=errs, capsize=4, width=0.58, color=colors[: len(labels)], alpha=0.9)
    ax1.axhline(10.0, color="black", linestyle="--", linewidth=1.4, label="Random Chance (10.0%, Perfect Assumption 1)")
    for b, v in zip(bars, accs):
        ax1.text(b.get_x() + b.get_width() / 2, v + 2.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.4)
    ax1.set_ylabel("10-Speaker Probe Accuracy (%) ↓ Better Privacy")
    ax1.set_ylim(0, 88)
    ax1.set_title("A. Assumption 1 Test: Pure-Prosody Speaker Leakage\n(6 F0/Voiced Features Only, Zero Timbre, σ=5.0)", fontweight="bold")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper right", fontsize=8.3)

    # Right: Multi-utterance aggregation attack (K = 1, 2, 3, 5)
    ks = [1, 2, 3, 5]
    series_cfg = [
        ("OpenVoice Official", "#1f77b4", "--o"),
        ("OpenVoice + DP-Pitch", "#17becf", "-^"),
        ("NS3 + Ext1 (Ours)", "#ff7f0e", "-.s"),
        ("NS3 + Ext1 + DP-Pitch (Ours)", "#2ca02c", "-D"),
    ]
    for name, col, fmt in series_cfg:
        sub = {r["k"]: r["eer_pct"] for r in multi_utt_rows if r["system"] == name}
        if not sub:
            continue
        ys = [sub[k] for k in ks]
        ax2.plot(ks, ys, fmt, color=col, lw=2.3 if "DP-Pitch" in name else 1.8, markersize=7, label=name)
        for k_v, y_v in zip(ks, ys):
            ax2.annotate(f"{y_v:.1f}%", (k_v, y_v), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8, color=col)

    ax2.axhline(50.0, color="gray", linestyle=":", lw=1.2, alpha=0.7)
    ax2.set_xticks(ks)
    ax2.set_xticklabels([f"K={k} utt{'s' if k>1 else ''}" for k in ks])
    ax2.set_ylabel("Multi-Utterance EER (A-A, %) ↑ Better Privacy")
    ax2.set_ylim(0, 56)
    ax2.set_title("B. Multi-Utterance Aggregation Attack (σ=5.0)\nAveraging K Utterances Exposes Residual Identity", fontweight="bold")
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="lower left", fontsize=8.3)

    fig.suptitle("Extension 2 Diagnosis: Proving Assumption 1 Prosody Leakage & DP-Pitch Mitigation", fontsize=12.2, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def plot_progressive_evolution(rows: List[Dict[str, Any]], out_png: Path) -> None:
    plt.rcParams.update({"font.size": 9.8, "figure.dpi": 180})
    sigmas = [1.0, 2.0, 5.0, 10.0]
    x = np.arange(len(sigmas))
    x_labels = [f"σ={s:g}" for s in sigmas]

    groups = [
        ("ov_official", "OpenVoice Official", "#1f77b4", "--o"),
        ("ov_plus_dppitch", "OpenVoice + DP-Pitch (Ext2)", "#17becf", "-^"),
        ("ns3_official", "NS3 Official (Broken)", "#d62728", ":x"),
        ("ns3_ours_ext1", "NS3 + Ext1 (β-VAE+Shrink)", "#ff7f0e", "-.s"),
        ("ns3_ours_ext1_dppitch", "NS3 + Ext1 + DP-Pitch (Full)", "#2ca02c", "-D"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.6))
    for key, lbl, col, fmt in groups:
        sub = {r["sigma"]: r for r in rows if r["group"] == key}
        if not sub:
            continue
        lw = 2.6 if key == "ns3_ours_ext1_dppitch" else 1.8
        axes[0].plot(x, [sub[s]["eer_aa_pct"] for s in sigmas], fmt, color=col, lw=lw, ms=6.5, label=lbl)
        axes[1].plot(x, [sub[s]["eer_oa_pct"] for s in sigmas], fmt, color=col, lw=lw, ms=6.5, label=lbl)
        axes[2].plot(x, [sub[s]["wer_pct"] for s in sigmas], fmt, color=col, lw=lw, ms=6.5, label=lbl)

    # Overlay exact strict-2U composed GDP lower bound on EER panels
    th_comp = [rows_item["eer_theory_composed_strict2U_pct"] for rows_item in [r for r in rows if r["group"] == "ns3_ours_ext1_dppitch"]]
    axes[0].plot(x, th_comp, "k:", lw=1.6, label="Composed Strict-2U Bound Φ(-μ_tot/2)")
    axes[1].plot(x, th_comp, "k:", lw=1.6, label="Composed Strict-2U Bound Φ(-μ_tot/2)")

    for ax, title, ylabel, ylim in [
        (axes[0], "A. Privacy: EER (A-A, %) ↑", "EER A-A (%)", (15, 54)),
        (axes[1], "B. Linkage Privacy: EER (O-A, %) ↑", "EER O-A (%)", (15, 54)),
        (axes[2], "C. Utility: WER (%) ↓", "WER (%)", (0, 36)),
    ]:
        ax.set_title(title, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels)
        ax.set_ylabel(ylabel)
        ax.set_ylim(*ylim)
        ax.grid(True, alpha=0.25)

    axes[0].legend(fontsize=7.6, loc="lower right")
    axes[2].legend(fontsize=7.6, loc="upper left")
    fig.suptitle("Progressive System Evolution: Official → +Ext1 (VAE/Shrinkage) → +Ext2 (DP-Pitch, μ_F0=0.4)", fontsize=12.4, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def plot_grand_pareto(rows: List[Dict[str, Any]], out_png: Path) -> None:
    plt.rcParams.update({"font.size": 10.2, "figure.dpi": 180})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.0))

    series = [
        ("ov_official", "OpenVoice Official", "#1f77b4", "o", "--"),
        ("ov_plus_dppitch", "OpenVoice + DP-Pitch", "#17becf", "^", "-"),
        ("ns3_official", "NS3 Official (Broken)", "#d62728", "x", ":"),
        ("ns3_ours_ext1", "NS3 + Ext1", "#ff7f0e", "s", "-."),
        ("ns3_ours_ext1_dppitch", "NS3 + Ext1 + DP-Pitch (Best)", "#2ca02c", "D", "-"),
    ]

    for ax, ykey, ylabel, title in [
        (ax1, "eer_aa_pct", "EER (A-A, %) ↑ Privacy", "A. Pareto Frontier: A-A Privacy vs WER"),
        (ax2, "eer_oa_pct", "EER (O-A, %) ↑ Linkage Privacy", "B. Pareto Frontier: O-A Linkage Privacy vs WER"),
    ]:
        for key, lbl, col, mk, ls in series:
            sub = sorted([r for r in rows if r["group"] == key], key=lambda d: d["sigma"])
            if not sub:
                continue
            xs = [r["wer_pct"] for r in sub]
            ys = [r[ykey] for r in sub]
            lw = 2.6 if key == "ns3_ours_ext1_dppitch" else 1.7
            ax.plot(xs, ys, linestyle=ls, marker=mk, color=col, lw=lw, ms=7.5, label=lbl)
            for r in sub:
                if r["sigma"] in (1.0, 5.0):
                    ax.annotate(f"σ={r['sigma']:g}", (r["wer_pct"], r[ykey]), textcoords="offset points", xytext=(4, 4), fontsize=7.8, color=col)
        ax.set_xlabel("Word Error Rate (WER, %) ↓ Better Utility")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight="bold")
        ax.set_xlim(4, 34)
        ax.set_ylim(18, 52)
        ax.grid(True, alpha=0.25)
        ax.legend(loc="lower right", fontsize=8.2, framealpha=0.94)

    fig.suptitle("Grand Privacy–Utility Pareto Frontier (LibriSpeech 100 utts, σ ∈ {1, 2, 5, 10})", fontsize=12.4, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------

def main() -> None:
    RES_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    OUT_EXT2.mkdir(parents=True, exist_ok=True)
    LISTEN_DIR.mkdir(parents=True, exist_ok=True)

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    mu_pitch_strict = 0.4  # Strict 2U GDP budget for pitch register

    manifest = json.loads((RES_DIR / "librispeech_subset_manifest.json").read_text(encoding="utf-8"))
    first10 = set(sorted(set(d["speaker_id"] for d in manifest))[:10])
    subset = [d for d in manifest if d["speaker_id"] in first10]
    for d in subset:
        d["abs_wav"] = str(OUT_P2 / "original_wavs" / f"{d['utt_id']}.wav")
    refs = [d["transcript"] for d in subset]
    spks = [d["speaker_id"] for d in subset]
    orig_wavs = [d["abs_wav"] for d in subset]

    # Reuse Extension 1 exact results for ov_official, ns3_official, ns3_ours_ext1
    ext1_data = json.loads((RES_DIR / "ext1_controlled_eval.json").read_text(encoding="utf-8"))
    ext1_map = {(r["group"], r["sigma"]): r for r in ext1_data}

    sigmas = [1.0, 2.0, 5.0, 10.0]

    # Step 1: Generate DP-Pitch shifted input WAVs ONCE per (utterance, sigma)
    print(f"=== [1/4] Applying PyWORLD DP-Pitch (strict mu_F0={mu_pitch_strict}) across 4 sigmas (400 clips) ===")
    dp_pitch_wavs: Dict[float, List[str]] = {}
    for sigma in sigmas:
        pdir = OUT_EXT2 / "dp_pitch_inputs" / f"sigma_{sigma}"
        pdir.mkdir(parents=True, exist_ok=True)
        paths = []
        for idx, d in enumerate(tqdm(subset, desc=f"DP-Pitch|σ={sigma}", leave=False)):
            out_w = pdir / f"{d['utt_id']}.wav"
            if not out_w.exists():
                # Independent random pitch seed per utterance & sigma
                seed = 8080 + idx * 31 + int(round(sigma * 100))
                apply_dp_pitch_shift(
                    input_wav=d["abs_wav"],
                    output_wav=out_w,
                    mu_pitch=mu_pitch_strict,
                    seed=seed,
                    formant_warp_strength=0.0,
                )
            paths.append(str(out_w))
        dp_pitch_wavs[sigma] = paths

    # Step 2: Run OpenVoice Official on DP-Pitch inputs
    print("\n=== [2/4] Synthesizing OpenVoice Official + DP-Pitch (400 clips) ===")
    ov_vc = dpvc.OpenVoiceWrapper(device=device)
    ov_anon = dpvc.Anonymizer(ov_vc)
    ov_dp_wavs: Dict[float, List[str]] = {}
    for sigma in sigmas:
        odir = OUT_EXT2 / "ov_plus_dppitch" / f"sigma_{sigma}"
        odir.mkdir(parents=True, exist_ok=True)
        ov_anon.AE.set_noise_mult(sigma)
        paths = []
        for idx, (d, pitch_in) in enumerate(tqdm(list(zip(subset, dp_pitch_wavs[sigma])), desc=f"OV+DP-Pitch|σ={sigma}", leave=False)):
            out_w = odir / f"{d['utt_id']}.wav"
            if not out_w.exists():
                seed = 2026 + idx * 17 + int(round(sigma * 100))
                src_emb = ov_vc.extract_embedding(pitch_in)
                with torch.inference_mode():
                    tgt_emb = ov_anon.AE(src_emb.squeeze(-1), seed=seed)
                ov_vc.inference(pitch_in, str(out_w), src_emb, tgt_emb)
            paths.append(str(out_w))
        ov_dp_wavs[sigma] = paths

    del ov_vc, ov_anon
    torch.cuda.empty_cache()

    # Step 3: Run NS3 Ours Full (Ext1) on DP-Pitch inputs
    print("\n=== [3/4] Synthesizing NS3 + Ext1 + DP-Pitch (400 clips) ===")
    ns3_vc = dpvc.NaturalSpeech3Wrapper()
    ns3_imp_vae = load_improved_vae(PROJECT_ROOT / "code/checkpoints_improved/ns3_improved_dpvae.pt", device)
    ns3_imp_vae.set_postproc_mode("variance_shrinkage")
    ns3_dp_wavs: Dict[float, List[str]] = {}
    for sigma in sigmas:
        ndir = OUT_EXT2 / "ns3_ext1_plus_dppitch" / f"sigma_{sigma}"
        ndir.mkdir(parents=True, exist_ok=True)
        ns3_imp_vae.set_noise_mult(sigma)
        paths = []
        for idx, (d, pitch_in) in enumerate(tqdm(list(zip(subset, dp_pitch_wavs[sigma])), desc=f"NS3+Ext1+DP-Pitch|σ={sigma}", leave=False)):
            out_w = ndir / f"{d['utt_id']}.wav"
            if not out_w.exists():
                seed = 2026 + idx * 17 + int(round(sigma * 100))
                src_emb = ns3_vc.extract_embedding(pitch_in)
                with torch.inference_mode():
                    tgt_emb = ns3_imp_vae(src_emb.squeeze(-1), seed=seed)
                ns3_vc.inference(pitch_in, str(out_w), src_emb, tgt_emb)
            paths.append(str(out_w))
        ns3_dp_wavs[sigma] = paths

    del ns3_vc, ns3_imp_vae
    torch.cuda.empty_cache()

    # Step 4: Evaluate all progressive groups with ECAPA-TDNN + Whisper + Prosody Probe + Multi-Utt Attack
    print("\n=== [4/4] Running ECAPA-TDNN, Whisper WER, Prosody Probe & Multi-Utt Attack ===")
    asv = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir=str(PROJECT_ROOT / "data/pretrained_asv/ecapa_voxceleb"),
        run_opts={"device": device},
        local_strategy=LocalStrategy.COPY,
    )
    asr = WhisperModel("base.en", device="cuda" if torch.cuda.is_available() else "cpu", compute_type="float16")
    orig_ecapa = extract_ecapa_batch(asv, orig_wavs, device)

    all_rows: List[Dict[str, Any]] = []

    # Add baseline rows from Ext1 with strict-2U accounting
    for old_g, new_g, backend in [
        ("ov_official", "ov_official", "openvoice"),
        ("ns3_official", "ns3_official", "naturalspeech3"),
        ("ns3_ours_full", "ns3_ours_ext1", "naturalspeech3"),
    ]:
        for sigma in sigmas:
            r0 = ext1_map[(old_g, sigma)]
            mu_s_strict = 2.0 / sigma
            all_rows.append({
                "group": new_g,
                "backend": backend,
                "sigma": sigma,
                "mu_timbre_strict2U": round(mu_s_strict, 4),
                "mu_pitch_strict2U": None,
                "mu_total_strict2U": round(mu_s_strict, 4),
                "eer_theory_composed_strict2U_pct": round(exact_eer_lower_bound(mu_s_strict) * 100.0, 2),
                "eer_aa_pct": r0["eer_aa_pct"],
                "eer_oa_pct": r0["eer_oa_pct"],
                "wer_pct": r0["wer_pct"],
                "empty_asr_pct": r0["empty_asr_pct"],
            })

    # Evaluate the two new DP-Pitch progressive systems
    ecapa_sigma5_cache: Dict[str, np.ndarray] = {}
    for gname, backend, wav_map in [
        ("ov_plus_dppitch", "openvoice", ov_dp_wavs),
        ("ns3_ours_ext1_dppitch", "naturalspeech3", ns3_dp_wavs),
    ]:
        for sigma in sigmas:
            wavs = wav_map[sigma]
            ecapa = extract_ecapa_batch(asv, wavs, device)
            if sigma == 5.0:
                ecapa_sigma5_cache[gname] = ecapa
            eer_aa = compute_eer(ecapa, ecapa, spks, same_set=True)
            eer_oa = compute_eer(orig_ecapa, ecapa, spks, same_set=False)
            hyps = transcribe_batch(asr, wavs)
            wer_pct, empty_pct = compute_wer(refs, hyps)

            mu_s_strict = 2.0 / sigma
            mu_tot = composed_gdp_mu(mu_s_strict, mu_pitch_strict)
            eer_th = round(exact_eer_lower_bound(mu_tot) * 100.0, 2)

            row = {
                "group": gname,
                "backend": backend,
                "sigma": sigma,
                "mu_timbre_strict2U": round(mu_s_strict, 4),
                "mu_pitch_strict2U": mu_pitch_strict,
                "mu_total_strict2U": round(mu_tot, 4),
                "eer_theory_composed_strict2U_pct": eer_th,
                "eer_aa_pct": eer_aa,
                "eer_oa_pct": eer_oa,
                "wer_pct": wer_pct,
                "empty_asr_pct": empty_pct,
            }
            all_rows.append(row)
            print(
                f"  {gname:22s} σ={sigma:4.1f} (μ_tot={mu_tot:.2f}, th>={eer_th:4.1f}%) | "
                f"EER(A-A)={eer_aa:5.2f}% | EER(O-A)={eer_oa:5.2f}% | WER={wer_pct:5.2f}% (empty={empty_pct:4.1f}%)"
            )

    # Prosody Probe & Multi-Utterance Aggregation Attack at sigma = 5.0
    print("\n=== Running Assumption 1 Prosody-Only Probe & Multi-Utterance Attack (σ=5.0) ===")
    ov_off_s5_wavs = [str(OUT_P2 / "openvoice_main" / "sigma_5.0" / f"{d['utt_id']}.wav") for d in subset]
    ns3_ext1_s5_wavs = [str(OUT_EXT1 / "ns3_ours_full" / "sigma_5.0" / f"{d['utt_id']}.wav") for d in subset]
    ecapa_sigma5_cache["ov_official"] = extract_ecapa_batch(asv, ov_off_s5_wavs, device)
    ecapa_sigma5_cache["ns3_ours_ext1"] = extract_ecapa_batch(asv, ns3_ext1_s5_wavs, device)

    probe_specs = [
        ("Original\n(Un-anon)", orig_wavs),
        ("OpenVoice\nOfficial", ov_off_s5_wavs),
        ("NS3 + Ext1\n(Ours)", ns3_ext1_s5_wavs),
        ("OpenVoice\n+ DP-Pitch", ov_dp_wavs[5.0]),
        ("NS3 + Ext1\n+ DP-Pitch", ns3_dp_wavs[5.0]),
    ]
    probe_rows = []
    for lbl, wlist in probe_specs:
        pr = run_prosody_probe(wlist, spks)
        pr["label"] = lbl
        probe_rows.append(pr)
        print(f"  Prosody Probe [{lbl.replace(chr(10), ' '):24s}] -> 10-spk Acc = {pr['prosody_10spk_acc_pct']:5.1f}% ± {pr['prosody_10spk_std_pct']:.1f}% (chance=10%)")

    multi_utt_rows = []
    for display_name, key in [
        ("OpenVoice Official", "ov_official"),
        ("OpenVoice + DP-Pitch", "ov_plus_dppitch"),
        ("NS3 + Ext1 (Ours)", "ns3_ours_ext1"),
        ("NS3 + Ext1 + DP-Pitch (Ours)", "ns3_ours_ext1_dppitch"),
    ]:
        for k in [1, 2, 3, 5]:
            e_k = compute_multi_utt_eer(ecapa_sigma5_cache[key], spks, k=k)
            multi_utt_rows.append({"system": display_name, "k": k, "eer_pct": e_k})
            print(f"  Multi-Utt [{display_name:28s}] K={k} -> EER = {e_k:5.2f}%")

    # Save tables & plots
    (RES_DIR / "ext2_progressive_eval.json").write_text(json.dumps(all_rows, indent=2, ensure_ascii=False), encoding="utf-8")
    with (RES_DIR / "ext2_progressive_eval.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    (RES_DIR / "ext2_assumption1_probe.json").write_text(
        json.dumps({"prosody_probe": probe_rows, "multi_utterance_attack": multi_utt_rows}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    plot_assumption1_probe(probe_rows, multi_utt_rows, FIG_DIR / "ext2_assumption1_leakage_probe.png")
    plot_progressive_evolution(all_rows, FIG_DIR / "ext2_progressive_evolution.png")
    plot_grand_pareto(all_rows, FIG_DIR / "ext2_pareto_final.png")

    # Copy Male (Case 2) & Female (Case 3) progressive listening pairs at sigma=5.0
    for tag, utt_id in [("male_case2", "1188-133604-0017"), ("female_case3", "1580-141083-0010")]:
        cdir = LISTEN_DIR / f"{tag}_{utt_id}"
        cdir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(OUT_P2 / "original_wavs" / f"{utt_id}.wav", cdir / "0_original.wav")
        shutil.copy2(OUT_P2 / "openvoice_main" / "sigma_5.0" / f"{utt_id}.wav", cdir / "1_openvoice_official_s5.wav")
        shutil.copy2(OUT_EXT2 / "ov_plus_dppitch" / "sigma_5.0" / f"{utt_id}.wav", cdir / "2_openvoice_plus_dppitch_s5.wav")
        shutil.copy2(OUT_P2 / "ns3_comparison" / "sigma_5.0" / f"{utt_id}.wav", cdir / "3_ns3_official_broken_s5.wav")
        shutil.copy2(OUT_EXT1 / "ns3_ours_full" / "sigma_5.0" / f"{utt_id}.wav", cdir / "4_ns3_ext1_ours_s5.wav")
        shutil.copy2(OUT_EXT2 / "ns3_ext1_plus_dppitch" / "sigma_5.0" / f"{utt_id}.wav", cdir / "5_ns3_ext1_plus_dppitch_s5.wav")

    print("\nEXTENSION 2 EVALUATION COMPLETE!")


if __name__ == "__main__":
    main()
