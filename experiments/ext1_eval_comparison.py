"""
Extension 1 (Part B): Controlled 4-Way Quantitative Evaluation & Publication Figures.

Evaluates on the EXACT same 100 LibriSpeech test-clean utterances (10 speakers x 10 utts)
from Phase 2 using independent SpeechBrain ECAPA-TDNN (EER) and faster-whisper base.en (WER):

NaturalSpeech 3 (4-way controlled ablation across sigma in {0, 0.5, 1, 2, 5, 10}):
  1. ns3_official    : Official broken-Loss VAE + Official hard L2(2U)+clamp(+-1)
  2. ns3_fix2_only   : Official broken-Loss VAE + Our Variance-Aligned Shrinkage
  3. ns3_fix1_only   : Our Retrained beta-DP-VAE + Official hard L2(2U)+clamp(+-1)
  4. ns3_ours_full   : Our Retrained beta-DP-VAE + Our Variance-Aligned Shrinkage

OpenVoice v2 (cross-backbone verification across sigma in {0, 0.5, 1, 2, 5, 10}):
  5. ov_official     : Official DP-VOXLET (computed on identical 100-utt subset)
  6. ov_ours_full    : Our Retrained beta-DP-VAE + Our Variance-Aligned Shrinkage (unified U=3.0)

Generates:
- experiments/results/ext1_controlled_eval.csv / .json
- experiments/figures/ext1_latent_diagnosis.png
- experiments/figures/ext1_ns3_4way_ablation.png
- experiments/figures/ext1_dual_backbone_pareto.png
- outputs/ext1_listening_pairs/ (side-by-side before/after demo WAVs)
"""

from __future__ import annotations

import csv
import json
import math
import re
import shutil
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

import jiwer
import librosa
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch
from faster_whisper import WhisperModel
from scipy.interpolate import interp1d
from scipy.optimize import brentq
from sklearn.metrics import roc_curve
from speechbrain.inference.speaker import EncoderClassifier
from speechbrain.utils.fetching import LocalStrategy
from tqdm import tqdm

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "code"))
sys.path.insert(0, str(PROJECT_ROOT / "code" / "dpvc"))

import dpvc
from dpvc.model_embedding_vae import VariationalAutoencoder
from improved_dpvae import ImprovedDPVAE, apply_variance_shrinkage_to_official_vae
from run_anonymize import sigma_to_mu, theoretical_eer_lower_bound


RES_DIR = PROJECT_ROOT / "experiments" / "results"
FIG_DIR = PROJECT_ROOT / "experiments" / "figures"
OUT_EXT = PROJECT_ROOT / "outputs" / "ext1_eval"
OUT_P2 = PROJECT_ROOT / "outputs" / "phase2_eval"
LISTEN_DIR = PROJECT_ROOT / "outputs" / "ext1_listening_pairs"


def normalize_en(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9'\s]", " ", s.lower())).strip()


def compute_wer(refs: List[str], hyps: List[str]) -> Tuple[float, float]:
    nr = [normalize_en(r) for r in refs]
    nh = [normalize_en(h) for h in hyps]
    wer_pct = round(float(jiwer.wer(nr, nh)) * 100.0, 2)
    empty_pct = round(float(np.mean([1.0 if len(h) == 0 else 0.0 for h in nh])) * 100.0, 2)
    return wer_pct, empty_pct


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


def compute_official_calibration(official_vae: VariationalAutoencoder, emb_pt: Path) -> Tuple[torch.Tensor, float, Tuple[float, float]]:
    raw = torch.load(emb_pt, map_location="cpu")
    x = (raw["data"] if isinstance(raw, dict) else raw).reshape(-1, 256).float()
    dev = next(official_vae.parameters()).device
    with torch.no_grad():
        mu, _ = official_vae.encoder(x.to(dev))
        lat_mean = mu.mean(dim=0, keepdim=True)
        z_c = official_vae.clip_by_l2norm(mu - lat_mean, official_vae.clip_threshold)
        lat_var = float((z_c.pow(2).sum(dim=1) / 6.0).mean().item())
        norms = x.norm(p=2, dim=1)
        n_bounds = (float(torch.quantile(norms, 0.02).item()), float(torch.quantile(norms, 0.98).item()))
    return lat_mean.cpu(), max(lat_var, 0.1), n_bounds


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def plot_latent_diagnosis(
    ns3_emb_path: Path,
    official_vae_path: Path,
    improved_vae_path: Path,
    out_png: Path,
) -> None:
    raw = torch.load(ns3_emb_path, map_location="cpu")["data"].reshape(-1, 256).float()[:2000]
    train_norms = raw.norm(p=2, dim=1).numpy()

    off_ae = VariationalAutoencoder(input_dim=256, latent_dims=6, clip_threshold=3.0, post_clip_threshold=1.0)
    off_ae.load_state_dict(torch.load(official_vae_path, map_location="cpu", weights_only=True))
    off_ae.eval()

    imp_ae = load_improved_vae(improved_vae_path, "cpu")
    imp_ae.set_noise_mult(5.0)
    imp_ae.set_postproc_mode("variance_shrinkage")

    with torch.no_grad():
        # Official sigma=5.0 post-clamped latents & decoded norms
        torch.manual_seed(42)
        mu_o, lv_o = off_ae.encoder(raw)
        z_o = off_ae.clip_by_l2norm(mu_o + torch.exp(0.5 * lv_o) * torch.randn_like(mu_o), 3.0)
        z_o = z_o + 3.0 * 5.0 * torch.randn_like(z_o)
        z_o = off_ae.clip_by_l2norm(z_o, 6.0)
        z_o_post = torch.clamp(z_o, -1.0, 1.0)
        dec_o_norms = off_ae.decoder(z_o_post).norm(p=2, dim=1).numpy()
        wall_o = float((z_o_post.abs() >= 1.0 - 1e-6).float().mean().item() * 100.0)

        # Improved sigma=5.0 post-shrinkage latents & decoded norms
        mu_i, _ = imp_ae.encode(raw)
        z_i_post, stats_i = imp_ae._apply_dp_mechanism(mu_i, noise_mult=5.0, seed=42)
        dec_i_norms = imp_ae.decode(z_i_post).norm(p=2, dim=1).numpy()
        z_i_centered = (z_i_post - imp_ae.latent_mean).numpy().ravel()

    plt.rcParams.update({"font.size": 10.2, "figure.dpi": 180})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))

    # Left: Latent coordinate histogram at sigma=5.0 (Official wall-smashing vs Ours Gaussian)
    ax1.hist(z_o_post.numpy().ravel(), bins=40, range=(-3.2, 3.2), density=True, alpha=0.65, color="#d62728",
             label=f"Official NS3 Hard Clamp (Wall-Hit = {wall_o:.1f}%)")
    ax1.hist(z_i_centered, bins=40, range=(-3.2, 3.2), density=True, alpha=0.65, color="#2ca02c",
             label="Ours: β-VAE + Variance Shrinkage (Wall-Hit = 0.0%)")
    xs = np.linspace(-3.2, 3.2, 200)
    ax1.plot(xs, (1.0 / np.sqrt(2 * np.pi)) * np.exp(-0.5 * xs ** 2), "k--", lw=1.4, label="Ideal Standard Normal N(0, 1)")
    ax1.set_title("A. Perturbed Latent Coordinate Distribution (NS3, σ=5.0)", fontweight="bold")
    ax1.set_xlabel("Latent Coordinate Value z_j")
    ax1.set_ylabel("Density")
    ax1.set_xlim(-3.2, 3.2)
    ax1.grid(True, alpha=0.2)
    ax1.legend(fontsize=8.3, loc="upper right")

    # Right: Decoded 256-d Speaker Embedding L2 Norm vs FACodec Valid Shell
    ax2.hist(train_norms, bins=35, range=(2.0, 10.5), density=True, alpha=0.55, color="#1f77b4",
             label=f"Real Training Shell ({train_norms.mean():.2f} ± {train_norms.std():.2f})")
    ax2.hist(dec_o_norms, bins=45, range=(2.0, 10.5), density=True, alpha=0.55, color="#d62728",
             label=f"Official Decoded @σ=5 ({dec_o_norms.mean():.2f}, max {dec_o_norms.max():.1f})")
    ax2.hist(dec_i_norms, bins=35, range=(2.0, 10.5), density=True, alpha=0.65, color="#2ca02c",
             label=f"Ours Decoded @σ=5 ({dec_i_norms.mean():.2f} ± {dec_i_norms.std():.2f})")
    ax2.set_title("B. Decoded 256-d Timbre Norm vs FACodec Valid Hypersphere", fontweight="bold")
    ax2.set_xlabel("Decoded Speaker Embedding L2 Norm ||Ŝ||₂")
    ax2.set_ylabel("Density")
    ax2.set_xlim(2.0, 10.5)
    ax2.grid(True, alpha=0.2)
    ax2.legend(fontsize=8.3, loc="upper right")

    fig.suptitle("Root-Cause Mechanism Diagnosis & Fix Verification (NaturalSpeech 3 FACodec, N=2,000)", fontsize=12.2, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def plot_ns3_4way_ablation(rows: List[Dict[str, Any]], out_png: Path) -> None:
    plt.rcParams.update({"font.size": 10.2, "figure.dpi": 180})
    sigmas = [0.0, 0.5, 1.0, 2.0, 5.0, 10.0]
    x = np.arange(len(sigmas))
    x_labels = [f"σ={s:g}" for s in sigmas]

    groups = [
        ("ns3_official", "NS3 Official (Broken ELBO + Hard Clamp)", "#d62728", "--o"),
        ("ns3_fix1_only", "NS3 Fix-1 Only (β-VAE + Hard Clamp)", "#ff7f0e", "-.^"),
        ("ns3_fix2_only", "NS3 Fix-2 Only (Official VAE + Shrinkage)", "#9467bd", ":s"),
        ("ns3_ours_full", "NS3 Ours Full (β-VAE + Shrinkage)", "#2ca02c", "-D"),
        ("ov_official", "OpenVoice Official (Paper Ref.)", "#1f77b4", "--x"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.8))
    for key, lbl, col, fmt in groups:
        sub = {r["sigma"]: r for r in rows if r["group"] == key}
        if not sub:
            continue
        eers = [sub[s]["eer_aa_pct"] for s in sigmas]
        wers = [sub[s]["wer_pct"] for s in sigmas]
        lw = 2.6 if key == "ns3_ours_full" else 1.8
        ax1.plot(x, eers, fmt, color=col, lw=lw, markersize=6.5, label=lbl)
        ax2.plot(x, wers, fmt, color=col, lw=lw, markersize=6.5, label=lbl)

    ax1.set_title("Privacy: EER (A-A, ECAPA-TDNN) ↑ Higher is Better", fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(x_labels)
    ax1.set_ylabel("EER (%)")
    ax1.set_ylim(0, 54)
    ax1.grid(True, alpha=0.25)
    ax1.legend(fontsize=8.0, loc="lower right")

    ax2.set_title("Utility: WER (Whisper base.en) ↓ Lower is Better", fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(x_labels)
    ax2.set_ylabel("WER (%)")
    ax2.set_ylim(0, 38)
    ax2.grid(True, alpha=0.25)
    ax2.legend(fontsize=8.0, loc="upper left")

    fig.suptitle("Controlled 4-Way Improvement Study on NaturalSpeech 3 (LibriSpeech 100 utts)", fontsize=12.4, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def plot_pareto_frontier(rows: List[Dict[str, Any]], out_png: Path) -> None:
    plt.rcParams.update({"font.size": 10.5, "figure.dpi": 180})
    fig, ax = plt.subplots(figsize=(8.0, 5.4))

    series = [
        ("ns3_official", "NS3 Official (Broken)", "#d62728", "s", "--"),
        ("ns3_ours_full", "NS3 Ours Full (Improved)", "#2ca02c", "D", "-"),
        ("ov_official", "OpenVoice Official", "#1f77b4", "o", "--"),
        ("ov_ours_full", "OpenVoice Ours Full (Unified U=3)", "#17becf", "^", "-"),
    ]

    for key, lbl, col, mk, ls in series:
        sub = sorted([r for r in rows if r["group"] == key and r["sigma"] > 0], key=lambda d: d["sigma"])
        if not sub:
            continue
        xs = [r["wer_pct"] for r in sub]
        ys = [r["eer_aa_pct"] for r in sub]
        ax.plot(xs, ys, linestyle=ls, marker=mk, color=col, lw=2.2 if "ours" in key else 1.6, markersize=7.5, label=lbl)
        for r in sub:
            if r["sigma"] in (0.5, 5.0):
                ax.annotate(f"σ={r['sigma']:g}", (r["wer_pct"], r["eer_aa_pct"]), textcoords="offset points", xytext=(5, 4), fontsize=8, color=col)

    ax.annotate("Ideal Region\n(High Privacy + Low WER)", xy=(6.5, 46.5), fontsize=9.5, fontweight="bold", color="#2ca02c",
                bbox=dict(boxstyle="round,pad=0.35", facecolor="#e8f5e9", edgecolor="#2ca02c", alpha=0.9))
    ax.set_xlabel("Word Error Rate (WER, %) ↓ Better Utility")
    ax.set_ylabel("Equal Error Rate (EER A-A, %) ↑ Better Privacy")
    ax.set_title("Privacy–Utility Pareto Frontier: Official vs Ours (LibriSpeech 100 utts, σ ∈ [0.5, 10])", fontweight="bold")
    ax.set_xlim(4, 35)
    ax.set_ylim(24, 50)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower right", fontsize=9.0, framealpha=0.95)
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------

def main() -> None:
    RES_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    OUT_EXT.mkdir(parents=True, exist_ok=True)
    LISTEN_DIR.mkdir(parents=True, exist_ok=True)

    # Ensure ns3_improved_dpvae.pt uses the best beta=0.03 checkpoint
    b003 = PROJECT_ROOT / "code/checkpoints_improved/ns3_improved_dpvae_b003.pt"
    ns3_ckpt = PROJECT_ROOT / "code/checkpoints_improved/ns3_improved_dpvae.pt"
    if b003.exists():
        shutil.copy2(b003, ns3_ckpt)
        b003.unlink(missing_ok=True)
        (PROJECT_ROOT / "code/checkpoints_improved/ns3_improved_dpvae_b005.pt").unlink(missing_ok=True)
        print("[Setup] Promoted beta=0.03 checkpoint -> ns3_improved_dpvae.pt")

    ov_ckpt = PROJECT_ROOT / "code/checkpoints_improved/openvoice_improved_dpvae.pt"
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    # 1. Generate root-cause diagnosis plot immediately
    print("[Plot] Generating ext1_latent_diagnosis.png...")
    plot_latent_diagnosis(
        ns3_emb_path=PROJECT_ROOT / "code/dpvc/examples/embeddings/naturalspeech_emb.pt",
        official_vae_path=PROJECT_ROOT / "code/dpvc/dpvc/naturalspeech3_embedding_vae.pt",
        improved_vae_path=ns3_ckpt,
        out_png=FIG_DIR / "ext1_latent_diagnosis.png",
    )

    # 2. Load the exact 100-utterance subset (first 10 speakers from Phase 2 manifest)
    manifest = json.loads((RES_DIR / "librispeech_subset_manifest.json").read_text(encoding="utf-8"))
    first10 = set(sorted(set(d["speaker_id"] for d in manifest))[:10])
    subset = [d for d in manifest if d["speaker_id"] in first10]
    for d in subset:
        d["abs_wav"] = str(OUT_P2 / "original_wavs" / f"{d['utt_id']}.wav")
    refs = [d["transcript"] for d in subset]
    spks = [d["speaker_id"] for d in subset]
    orig_wavs = [d["abs_wav"] for d in subset]

    # Load ASV and ASR once
    print("[Eval] Loading ECAPA-TDNN and faster-whisper base.en...")
    asv = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir=str(PROJECT_ROOT / "data/pretrained_asv/ecapa_voxceleb"),
        run_opts={"device": device},
        local_strategy=LocalStrategy.COPY,
    )
    asr = WhisperModel("base.en", device="cuda" if torch.cuda.is_available() else "cpu", compute_type="float16")
    orig_ecapa = extract_ecapa_batch(asv, orig_wavs, device)

    sigmas = [0.0, 0.5, 1.0, 2.0, 5.0, 10.0]
    all_rows: List[Dict[str, Any]] = []

    def eval_wav_list(group: str, backend: str, sigma: float, wavs: List[str], wall_pct: float, dec_norm_mean: float) -> Dict[str, Any]:
        ecapa = extract_ecapa_batch(asv, wavs, device)
        eer_aa = compute_eer(ecapa, ecapa, spks, same_set=True)
        eer_oa = compute_eer(orig_ecapa, ecapa, spks, same_set=False)
        hyps = transcribe_batch(asr, wavs)
        wer_pct, empty_pct = compute_wer(refs, hyps)
        mu_val = sigma_to_mu(sigma)
        row = {
            "group": group,
            "backend": backend,
            "sigma": sigma,
            "mu_paper": None if np.isinf(mu_val) else round(mu_val, 4),
            "eer_theory_pct": round(theoretical_eer_lower_bound(mu_val) * 100.0, 2),
            "eer_aa_pct": eer_aa,
            "eer_oa_pct": eer_oa,
            "wer_pct": wer_pct,
            "empty_asr_pct": empty_pct,
            "wall_hit_pct": round(wall_pct, 2),
            "decoded_emb_norm": round(dec_norm_mean, 3),
        }
        all_rows.append(row)
        print(
            f"  {group:15s} σ={sigma:4.1f} | EER(A-A)={eer_aa:5.2f}% | EER(O-A)={eer_oa:5.2f}% | "
            f"WER={wer_pct:5.2f}% (empty={empty_pct:4.1f}%) | wall={wall_pct:5.1f}% | ||Ŝ||={dec_norm_mean:.2f}"
        )
        return row

    # ------------------------------------------------------------------
    # PART 1: NaturalSpeech 3 Controlled 4-Way Study
    # ------------------------------------------------------------------
    print("\n=== [Part 1/2] NaturalSpeech 3 Controlled 4-Way Study (100 utts) ===")
    ns3_vc = dpvc.NaturalSpeech3Wrapper()
    ns3_off_vae = dpvc.Anonymizer(ns3_vc).AE
    ns3_imp_vae = load_improved_vae(ns3_ckpt, device)
    ns3_off_mean, ns3_off_var, ns3_norm_bounds = compute_official_calibration(
        ns3_off_vae, PROJECT_ROOT / "code/dpvc/examples/embeddings/naturalspeech_emb.pt"
    )

    print("  Pre-extracting NS3 source embeddings for 100 utterances...")
    ns3_src_embs = {d["utt_id"]: ns3_vc.extract_embedding(d["abs_wav"]) for d in tqdm(subset, leave=False)}

    # Group 1: NS3 Official (reuse Phase 2 cached audio directly!)
    for sigma in sigmas:
        wavs = [str(OUT_P2 / "ns3_comparison" / f"sigma_{sigma}" / f"{d['utt_id']}.wav") for d in subset]
        # Measure wall hit & decoded norm statistics on these 100 utterances
        walls, norms = [], []
        with torch.inference_mode():
            for idx, d in enumerate(subset):
                emb = ns3_src_embs[d["utt_id"]].squeeze(-1)
                mu, lv = ns3_off_vae.encoder(emb)
                if sigma > 0:
                    seed = 2026 + idx * 17 + int(round(sigma * 100))
                    gen = torch.Generator(device=mu.device).manual_seed(seed)
                    z = ns3_off_vae.clip_by_l2norm(mu + torch.exp(0.5 * lv) * torch.randn(mu.shape, generator=gen, device=mu.device), 3.0)
                    z = z + 3.0 * sigma * torch.randn(mu.shape, generator=gen, device=mu.device)
                    z = ns3_off_vae.clip_by_l2norm(z, 6.0)
                    z = torch.clamp(z, -1.0, 1.0)
                    walls.append(float((z.abs() >= 1.0 - 1e-6).float().mean().item() * 100.0))
                else:
                    z = mu
                    walls.append(0.0)
                norms.append(float(ns3_off_vae.decoder(z).norm(p=2).item()))
        eval_wav_list("ns3_official", "naturalspeech3", sigma, wavs, float(np.mean(walls)), float(np.mean(norms)))

    # Group 2: NS3 Fix-2 Only (Official VAE + Our Variance-Aligned Shrinkage)
    for sigma in sigmas:
        out_dir = OUT_EXT / "ns3_fix2_only" / f"sigma_{sigma}"
        out_dir.mkdir(parents=True, exist_ok=True)
        wavs, norms = [], []
        for idx, d in enumerate(tqdm(subset, desc=f"ns3_fix2|σ={sigma}", leave=False)):
            out_w = out_dir / f"{d['utt_id']}.wav"
            seed = 2026 + idx * 17 + int(round(sigma * 100))
            with torch.inference_mode():
                tgt, _ = apply_variance_shrinkage_to_official_vae(
                    ns3_off_vae, ns3_src_embs[d["utt_id"]], sigma, ns3_off_mean, ns3_off_var, ns3_norm_bounds, seed=seed
                )
            norms.append(float(tgt.norm(p=2).item()))
            if not out_w.exists():
                ns3_vc.inference(d["abs_wav"], str(out_w), ns3_src_embs[d["utt_id"]], tgt)
            wavs.append(str(out_w))
        eval_wav_list("ns3_fix2_only", "naturalspeech3", sigma, wavs, 0.0, float(np.mean(norms)))

    # Group 3: NS3 Fix-1 Only (Our Retrained beta-DP-VAE + Official Hard Clamp post=1.0)
    ns3_imp_vae.post_clip_threshold = 1.0
    ns3_imp_vae.use_output_norm_guard = False
    ns3_imp_vae.set_postproc_mode("official_clamp")
    for sigma in sigmas:
        ns3_imp_vae.set_noise_mult(sigma if sigma > 0 else None)
        out_dir = OUT_EXT / "ns3_fix1_only" / f"sigma_{sigma}"
        out_dir.mkdir(parents=True, exist_ok=True)
        wavs, walls, norms = [], [], []
        for idx, d in enumerate(tqdm(subset, desc=f"ns3_fix1|σ={sigma}", leave=False)):
            out_w = out_dir / f"{d['utt_id']}.wav"
            seed = 2026 + idx * 17 + int(round(sigma * 100))
            with torch.inference_mode():
                tgt = ns3_imp_vae(ns3_src_embs[d["utt_id"]].squeeze(-1), seed=seed)
            walls.append(ns3_imp_vae.last_dp_stats.get("wall_hit_rate", 0.0) * 100.0)
            norms.append(float(tgt.norm(p=2).item()))
            if not out_w.exists():
                ns3_vc.inference(d["abs_wav"], str(out_w), ns3_src_embs[d["utt_id"]], tgt)
            wavs.append(str(out_w))
        eval_wav_list("ns3_fix1_only", "naturalspeech3", sigma, wavs, float(np.mean(walls)), float(np.mean(norms)))

    # Group 4: NS3 Ours Full (Our Retrained beta-DP-VAE + Our Variance-Aligned Shrinkage)
    ns3_imp_vae.post_clip_threshold = 3.0
    ns3_imp_vae.use_output_norm_guard = True
    ns3_imp_vae.set_postproc_mode("variance_shrinkage")
    for sigma in sigmas:
        ns3_imp_vae.set_noise_mult(sigma if sigma > 0 else None)
        out_dir = OUT_EXT / "ns3_ours_full" / f"sigma_{sigma}"
        out_dir.mkdir(parents=True, exist_ok=True)
        wavs, walls, norms = [], [], []
        for idx, d in enumerate(tqdm(subset, desc=f"ns3_ours|σ={sigma}", leave=False)):
            out_w = out_dir / f"{d['utt_id']}.wav"
            seed = 2026 + idx * 17 + int(round(sigma * 100))
            with torch.inference_mode():
                tgt = ns3_imp_vae(ns3_src_embs[d["utt_id"]].squeeze(-1), seed=seed)
            walls.append(ns3_imp_vae.last_dp_stats.get("wall_hit_rate", 0.0) * 100.0)
            norms.append(float(tgt.norm(p=2).item()))
            if not out_w.exists():
                ns3_vc.inference(d["abs_wav"], str(out_w), ns3_src_embs[d["utt_id"]], tgt)
            wavs.append(str(out_w))
        eval_wav_list("ns3_ours_full", "naturalspeech3", sigma, wavs, float(np.mean(walls)), float(np.mean(norms)))

    # Copy Case 2 (1188-133604-0017) & example1 listening pairs for NS3
    hero_utt = "1188-133604-0017"
    shutil.copy2(OUT_P2 / "original_wavs" / f"{hero_utt}.wav", LISTEN_DIR / f"{hero_utt}_original.wav")
    shutil.copy2(OUT_P2 / "ns3_comparison" / "sigma_5.0" / f"{hero_utt}.wav", LISTEN_DIR / f"{hero_utt}_ns3_official_sigma5.wav")
    shutil.copy2(OUT_EXT / "ns3_ours_full" / "sigma_5.0" / f"{hero_utt}.wav", LISTEN_DIR / f"{hero_utt}_ns3_ours_sigma5.wav")
    if (PROJECT_ROOT / "outputs/phase1_ns3/example1_sigma_5.0.wav").exists():
        shutil.copy2(PROJECT_ROOT / "code/dpvc/examples/wavs/example1.wav", LISTEN_DIR / "example1_original.wav")
        shutil.copy2(PROJECT_ROOT / "outputs/phase1_ns3/example1_sigma_5.0.wav", LISTEN_DIR / "example1_ns3_official_sigma5.wav")
    if (PROJECT_ROOT / "outputs/ext1_quick/ns3_beta0.03_sigma5.wav").exists():
        shutil.copy2(PROJECT_ROOT / "outputs/ext1_quick/ns3_beta0.03_sigma5.wav", LISTEN_DIR / "example1_ns3_ours_sigma5.wav")

    del ns3_vc, ns3_off_vae, ns3_imp_vae
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # PART 2: OpenVoice v2 Official vs Ours Full (100 utts, unified U=3.0)
    # ------------------------------------------------------------------
    print("\n=== [Part 2/2] OpenVoice v2 Official vs Ours Full (100 utts) ===")
    ov_vc = dpvc.OpenVoiceWrapper(device=device)
    ov_off_vae = dpvc.Anonymizer(ov_vc).AE
    ov_imp_vae = load_improved_vae(ov_ckpt, device)
    ov_imp_vae.set_postproc_mode("variance_shrinkage")

    ov_src_embs = {d["utt_id"]: ov_vc.extract_embedding(d["abs_wav"]) for d in tqdm(subset, desc="OV extract", leave=False)}

    # Group 5: OpenVoice Official on exact same 100 utterances (reuse Phase 2 audio!)
    for sigma in sigmas:
        wavs = [str(OUT_P2 / "openvoice_main" / f"sigma_{sigma}" / f"{d['utt_id']}.wav") for d in subset]
        walls, norms = [], []
        with torch.inference_mode():
            for idx, d in enumerate(subset):
                emb = ov_src_embs[d["utt_id"]].squeeze(-1)
                mu, lv = ov_off_vae.encoder(emb)
                if sigma > 0:
                    seed = 2026 + idx * 17 + int(round(sigma * 100))
                    gen = torch.Generator(device=mu.device).manual_seed(seed)
                    z = ov_off_vae.clip_by_l2norm(mu + torch.exp(0.5 * lv) * torch.randn(mu.shape, generator=gen, device=mu.device), 10.0)
                    z = z + 10.0 * sigma * torch.randn(mu.shape, generator=gen, device=mu.device)
                    z = ov_off_vae.clip_by_l2norm(z, 20.0)
                    z = torch.clamp(z, -10.0, 10.0)
                    walls.append(float((z.abs() >= 10.0 - 1e-6).float().mean().item() * 100.0))
                else:
                    z = mu
                    walls.append(0.0)
                norms.append(float(ov_off_vae.decoder(z).norm(p=2).item()))
        eval_wav_list("ov_official", "openvoice", sigma, wavs, float(np.mean(walls)), float(np.mean(norms)))

    # Group 6: OpenVoice Ours Full (retrained beta-DP-VAE + variance shrinkage, unified U=3.0)
    for sigma in sigmas:
        ov_imp_vae.set_noise_mult(sigma if sigma > 0 else None)
        out_dir = OUT_EXT / "ov_ours_full" / f"sigma_{sigma}"
        out_dir.mkdir(parents=True, exist_ok=True)
        wavs, walls, norms = [], [], []
        for idx, d in enumerate(tqdm(subset, desc=f"ov_ours|σ={sigma}", leave=False)):
            out_w = out_dir / f"{d['utt_id']}.wav"
            seed = 2026 + idx * 17 + int(round(sigma * 100))
            with torch.inference_mode():
                tgt = ov_imp_vae(ov_src_embs[d["utt_id"]].squeeze(-1), seed=seed)
            walls.append(ov_imp_vae.last_dp_stats.get("wall_hit_rate", 0.0) * 100.0)
            norms.append(float(tgt.norm(p=2).item()))
            if not out_w.exists():
                ov_vc.inference(d["abs_wav"], str(out_w), ov_src_embs[d["utt_id"]], tgt)
            wavs.append(str(out_w))
        eval_wav_list("ov_ours_full", "openvoice", sigma, wavs, float(np.mean(walls)), float(np.mean(norms)))

    shutil.copy2(OUT_P2 / "openvoice_main" / "sigma_5.0" / f"{hero_utt}.wav", LISTEN_DIR / f"{hero_utt}_ov_official_sigma5.wav")
    shutil.copy2(OUT_EXT / "ov_ours_full" / "sigma_5.0" / f"{hero_utt}.wav", LISTEN_DIR / f"{hero_utt}_ov_ours_sigma5.wav")

    # Save tables & plots
    (RES_DIR / "ext1_controlled_eval.json").write_text(json.dumps(all_rows, indent=2, ensure_ascii=False), encoding="utf-8")
    with (RES_DIR / "ext1_controlled_eval.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    plot_ns3_4way_ablation(all_rows, FIG_DIR / "ext1_ns3_4way_ablation.png")
    plot_pareto_frontier(all_rows, FIG_DIR / "ext1_dual_backbone_pareto.png")

    print("\nEXTENSION 1 EVALUATION COMPLETE!")
    print(f"Tables : {RES_DIR / 'ext1_controlled_eval.csv'}")
    print(f"Figures: {FIG_DIR}")
    print(f"Audio  : {LISTEN_DIR}")


if __name__ == "__main__":
    main()
