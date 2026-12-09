"""
Phase 2 Quantitative Evaluation Pipeline for DP-VOXLET:
1. Prepares a deterministic LibriSpeech test-clean subset (20 speakers x 10 utts = 200 clips).
2. Evaluates Privacy (EER via independent WavLM-Base+-SV speaker verification model)
   and Utility (WER via faster-whisper base.en + jiwer) across:
   - Main Reproduction (Paper Fig. 3): OpenVoice v2, sigma in {0, 0.5, 1, 2, 5, 10}
   - Core Ablation (Paper Sec. 3): dp_voxlet vs no_clamp vs direct_noise at sigma in {1, 2, 5}
   - Cross-Backbone Comparison: NaturalSpeech 3 (FACodec v2) across sigma in {0, 0.5, 1, 2, 5, 10}
3. Saves structured CSV/JSON tables, embeddings for Phase 3 t-SNE visualization, and publication plots.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import jiwer
import librosa
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch
from faster_whisper import WhisperModel
from scipy.optimize import brentq
from scipy.interpolate import interp1d
from scipy.stats import norm
from sklearn.metrics import roc_curve
from speechbrain.inference.speaker import EncoderClassifier
from speechbrain.utils.fetching import LocalStrategy
from tqdm import tqdm

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CODE_DIR = PROJECT_ROOT / "code"
DPVC_ROOT = CODE_DIR / "dpvc"
for p in [str(DPVC_ROOT), str(CODE_DIR)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from run_anonymize import DPVoxletEngine, theoretical_eer_lower_bound, sigma_to_mu


# ---------------------------------------------------------------------------
# Text normalization & WER
# ---------------------------------------------------------------------------

def normalize_en_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9'\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def compute_wer_stats(refs: List[str], hyps: List[str]) -> Dict[str, float]:
    norm_refs = [normalize_en_text(r) for r in refs]
    norm_hyps = [normalize_en_text(h) for h in hyps]
    wer_val = float(jiwer.wer(norm_refs, norm_hyps))
    empty_rate = float(np.mean([1.0 if len(h) == 0 else 0.0 for h in norm_hyps]))
    return {
        "wer_pct": round(wer_val * 100.0, 2),
        "empty_asr_rate_pct": round(empty_rate * 100.0, 2),
    }


# ---------------------------------------------------------------------------
# LibriSpeech test-clean balanced subset preparation
# ---------------------------------------------------------------------------

def _resolve_wav_path(wav_path_str: str) -> Path:
    p = Path(wav_path_str)
    if p.is_absolute() and p.exists():
        return p
    rel = PROJECT_ROOT / wav_path_str
    if rel.exists():
        return rel
    return PROJECT_ROOT / "outputs" / "phase2_eval" / "original_wavs" / p.name


def prepare_librispeech_subset(
    librispeech_dir: Path,
    manifest_path: Path,
    wav_cache_dir: Path,
    num_speakers: int = 20,
    utts_per_speaker: int = 10,
    min_dur: float = 3.0,
    max_dur: float = 10.0,
) -> List[Dict[str, Any]]:
    if manifest_path.exists():
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        if len(data) == num_speakers * utts_per_speaker and all(_resolve_wav_path(d["wav_path"]).exists() for d in data):
            for d in data:
                d["wav_path"] = str(_resolve_wav_path(d["wav_path"]))
            print(f"[Data] Reusing cached manifest: {manifest_path} ({len(data)} utterances)")
            return data

    if not librispeech_dir.exists():
        raise FileNotFoundError(f"LibriSpeech test-clean directory not found: {librispeech_dir}")

    wav_cache_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    spk_dirs = sorted([d for d in librispeech_dir.iterdir() if d.is_dir()], key=lambda p: int(p.name))
    selected: List[Dict[str, Any]] = []
    chosen_speakers = 0

    for spk_dir in spk_dirs:
        if chosen_speakers >= num_speakers:
            break
        candidates: List[Tuple[str, Path, str, float]] = []
        for trans_file in sorted(spk_dir.rglob("*.trans.txt")):
            for line in trans_file.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split(" ", 1)
                if len(parts) != 2:
                    continue
                utt_id, transcript = parts
                flac_path = trans_file.parent / f"{utt_id}.flac"
                if not flac_path.exists():
                    continue
                info = sf.info(str(flac_path))
                if min_dur <= info.duration <= max_dur:
                    candidates.append((utt_id, flac_path, transcript, float(info.duration)))

        if len(candidates) < utts_per_speaker:
            continue

        # Deterministic selection evenly spaced across speaker's utterances
        indices = np.linspace(0, len(candidates) - 1, utts_per_speaker, dtype=int)
        for idx in indices:
            utt_id, flac_path, transcript, dur = candidates[idx]
            wav_path = wav_cache_dir / f"{utt_id}.wav"
            if not wav_path.exists():
                audio, sr = sf.read(str(flac_path), dtype="float32")
                if audio.ndim > 1:
                    audio = audio.mean(axis=1)
                sf.write(str(wav_path), audio, sr, subtype="PCM_16")
            selected.append({
                "utt_id": utt_id,
                "speaker_id": spk_dir.name,
                "transcript": transcript,
                "duration": round(dur, 3),
                "wav_path": wav_path.relative_to(PROJECT_ROOT).as_posix(),
            })
        chosen_speakers += 1

    if chosen_speakers < num_speakers:
        raise RuntimeError(f"Only found {chosen_speakers} speakers with >= {utts_per_speaker} utterances")

    manifest_path.write_text(json.dumps(selected, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Data] Prepared {len(selected)} utterances ({chosen_speakers} speakers x {utts_per_speaker})")
    return selected


# ---------------------------------------------------------------------------
# Independent Speaker Verification (SpeechBrain ECAPA-TDNN, VPC 2024 family)
# ---------------------------------------------------------------------------

class EcapaASV:
    """Pretrained SpeechBrain ECAPA-TDNN (VoxCeleb) for independent EER evaluation."""

    MODEL_ID = "speechbrain/spkrec-ecapa-voxceleb"

    def __init__(self, device: str = "cuda:0"):
        self.device = device if torch.cuda.is_available() else "cpu"
        save_dir = str(PROJECT_ROOT / "data" / "pretrained_asv" / "ecapa_voxceleb")
        print(f"[ASV] Loading {self.MODEL_ID} on {self.device}...")
        self.model = EncoderClassifier.from_hparams(
            source=self.MODEL_ID,
            savedir=save_dir,
            run_opts={"device": self.device},
            local_strategy=LocalStrategy.COPY,
        )

    @torch.inference_mode()
    def extract_embeddings(self, wav_paths: List[str]) -> np.ndarray:
        embs: List[np.ndarray] = []
        for p in wav_paths:
            wav, _ = librosa.load(p, sr=16000, mono=True)
            if wav.size < 1600:
                wav = np.pad(wav, (0, 1600 - wav.size))
            sig = torch.from_numpy(wav).float().unsqueeze(0).to(self.device)
            emb = self.model.encode_batch(sig).squeeze()  # (192,)
            emb = torch.nn.functional.normalize(emb, dim=-1)
            embs.append(emb.cpu().numpy())
        return np.stack(embs, axis=0)


def compute_eer_from_embeddings(
    enroll_embs: np.ndarray,
    trial_embs: np.ndarray,
    speaker_ids: List[str],
    same_set: bool = True,
) -> Dict[str, Any]:
    """
    Compute exact EER, cosine similarity stats, and ROC points over all valid speaker pairs.
    If same_set=True (A-A / O-O), uses upper triangle (i < j) to exclude self-pairs.
    If same_set=False (O-A), excludes identical utterance index (i != j).
    """
    sim_mat = enroll_embs @ trial_embs.T  # already L2-normalized
    n = len(speaker_ids)
    spk = np.array(speaker_ids)

    labels = []
    scores = []
    for i in range(n):
        j_start = i + 1 if same_set else 0
        for j in range(j_start, n):
            if i == j:
                continue
            labels.append(1 if spk[i] == spk[j] else 0)
            scores.append(float(sim_mat[i, j]))

    labels_arr = np.array(labels, dtype=np.int32)
    scores_arr = np.array(scores, dtype=np.float64)

    fpr, tpr, _ = roc_curve(labels_arr, scores_arr, pos_label=1)
    fnr = 1.0 - tpr
    eer = float(brentq(lambda x: 1.0 - x - interp1d(fpr, tpr)(x), 0.0, 1.0))

    same_scores = scores_arr[labels_arr == 1]
    diff_scores = scores_arr[labels_arr == 0]

    return {
        "eer_pct": round(eer * 100.0, 2),
        "mean_cos_same": round(float(same_scores.mean()), 4),
        "mean_cos_diff": round(float(diff_scores.mean()), 4),
        "num_same_pairs": int(labels_arr.sum()),
        "num_diff_pairs": int((labels_arr == 0).sum()),
    }


def compute_whitened_aa_eer(embs: np.ndarray, speaker_ids: List[str]) -> float:
    """
    Light semi-informed adaptation (centering + variance whitening fit on anonymized embeddings)
    to test how much an attacker who knows the anonymization distribution can recover.
    Uses 5-fold speaker-disjoint cross-validation to avoid leakage.
    """
    unique_spks = sorted(set(speaker_ids))
    spk_to_fold = {s: idx % 5 for idx, s in enumerate(unique_spks)}
    folds = np.array([spk_to_fold[s] for s in speaker_ids])
    spk_arr = np.array(speaker_ids)

    all_labels: List[int] = []
    all_scores: List[float] = []

    for f in range(5):
        train_mask = folds != f
        test_idx = np.where(folds == f)[0]
        if len(test_idx) < 4:
            continue

        mu = embs[train_mask].mean(axis=0, keepdims=True)
        std = embs[train_mask].std(axis=0, keepdims=True) + 1e-6

        test_e = (embs[test_idx] - mu) / std
        test_e = test_e / (np.linalg.norm(test_e, axis=1, keepdims=True) + 1e-8)
        sim = test_e @ test_e.T

        for a in range(len(test_idx)):
            for b in range(a + 1, len(test_idx)):
                all_labels.append(1 if spk_arr[test_idx[a]] == spk_arr[test_idx[b]] else 0)
                all_scores.append(float(sim[a, b]))

    fpr, tpr, _ = roc_curve(np.array(all_labels), np.array(all_scores), pos_label=1)
    eer = float(brentq(lambda x: 1.0 - x - interp1d(fpr, tpr)(x), 0.0, 1.0))
    return round(eer * 100.0, 2)


# ---------------------------------------------------------------------------
# Fast batch anonymization (extract source embedding ONCE per utterance)
# ---------------------------------------------------------------------------

def anonymize_batch_fast(
    engine: DPVoxletEngine,
    subset: List[Dict[str, Any]],
    source_embeddings: Dict[str, torch.Tensor],
    out_dir: Path,
    noise_level: float,
    mode: str = "dp_voxlet",
    base_seed: int = 2026,
) -> Tuple[List[str], float]:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_paths: List[str] = []
    t0 = time.perf_counter()

    for idx, item in enumerate(tqdm(subset, desc=f"{engine.backend}|{mode}|σ={noise_level}", leave=False)):
        utt_id = item["utt_id"]
        out_wav = out_dir / f"{utt_id}.wav"
        if not out_wav.exists():
            src_emb = source_embeddings[utt_id]
            # Independent random perturbation per utterance (matching paper Section 4)
            seed = base_seed + idx * 17 + int(round(noise_level * 100))
            tgt_emb = engine._perturb_embedding(src_emb, noise_level=noise_level, seed=seed, mode=mode)
            engine.vc_wrapper.inference(item["wav_path"], str(out_wav), src_emb, tgt_emb)
        out_paths.append(str(out_wav))

    total_time = time.perf_counter() - t0
    return out_paths, total_time


def transcribe_batch(asr: WhisperModel, wav_paths: List[str]) -> List[str]:
    hyps: List[str] = []
    for p in wav_paths:
        try:
            segs, _ = asr.transcribe(p, beam_size=5, language="en")
            hyps.append(" ".join(s.text.strip() for s in segs))
        except Exception:
            hyps.append("")
    return hyps


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def plot_figure3_reproduction(main_rows: List[Dict[str, Any]], out_png: Path) -> None:
    plt.rcParams.update({"font.size": 11, "figure.dpi": 180})

    # Exclude 'orig' for the sigma curve, show orig as reference
    sigma_rows = [r for r in main_rows if r["setting"] != "original"]
    sigmas = [r["sigma"] for r in sigma_rows]
    x_pos = np.arange(len(sigmas))
    x_labels = [f"σ={s:g}\n(μ={'∞' if s==0 else f'{1/s:g}'})" for s in sigmas]

    eer_aa = [r["eer_aa_pct"] for r in sigma_rows]
    eer_oa = [r["eer_oa_pct"] for r in sigma_rows]
    eer_theory = [r["eer_theory_paper_pct"] for r in sigma_rows]
    wer = [r["wer_pct"] for r in sigma_rows]

    # Paper Figure 3 reference points on LibriSpeech-test (OpenVoice, semi-informed)
    paper_eer = [4.6, 34.0, 37.3, 36.8, 39.2, 41.2]
    paper_wer = [3.0, 2.8, 3.1, 3.3, 3.5, 3.4]

    fig, ax1 = plt.subplots(figsize=(9.2, 5.4))

    l1, = ax1.plot(x_pos, eer_aa, "-o", color="#1f77b4", linewidth=2.4, markersize=7, label="Reproduced EER (A-A, ECAPA-TDNN)")
    l2, = ax1.plot(x_pos, eer_oa, "--s", color="#17becf", linewidth=1.8, markersize=6, label="Reproduced EER (O-A, ECAPA-TDNN)")
    l3, = ax1.plot(x_pos, eer_theory, ":^", color="#2ca02c", linewidth=1.8, markersize=6, label="Theoretical EER Lower Bound Φ(-μ/2)")
    if len(sigmas) == len(paper_eer):
        l4, = ax1.plot(x_pos, paper_eer, "-.d", color="#9467bd", linewidth=1.6, markersize=5.5, alpha=0.85, label="Paper Fig.3 EER (VPC 2024)")
    else:
        l4 = None

    ax1.axhline(50.0, color="gray", linestyle="--", linewidth=1.0, alpha=0.6)
    ax1.set_ylabel("Equal Error Rate (EER, %) ↑ Better Privacy", color="#1f77b4")
    ax1.tick_params(axis="y", labelcolor="#1f77b4")
    ax1.set_ylim(0, 56)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(x_labels, fontsize=9.5)
    ax1.grid(True, alpha=0.25)

    ax2 = ax1.twinx()
    l5, = ax2.plot(x_pos, wer, "-o", color="#d62728", linewidth=2.4, markersize=7, label="Reproduced WER (Whisper base.en)")
    if len(sigmas) == len(paper_wer):
        l6, = ax2.plot(x_pos, paper_wer, "--x", color="#ff7f0e", linewidth=1.5, markersize=6, alpha=0.85, label="Paper Fig.3 WER")
    else:
        l6 = None

    ax2.set_ylabel("Word Error Rate (WER, %) ↓ Better Utility", color="#d62728")
    ax2.tick_params(axis="y", labelcolor="#d62728")
    ax2.set_ylim(0, 22)

    lines = [l for l in [l1, l2, l3, l4, l5, l6] if l is not None]
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="upper left", fontsize=8.5, framealpha=0.92, ncol=2)
    ax1.set_title("DP-VOXLET Reproduction (OpenVoice v2, LibriSpeech test-clean 200 utts): Privacy (EER) vs Utility (WER)")

    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def plot_ablation_comparison(ablation_rows: List[Dict[str, Any]], out_png: Path) -> None:
    plt.rcParams.update({"font.size": 10.5, "figure.dpi": 180})
    sigmas = sorted(set(r["sigma"] for r in ablation_rows))
    modes = ["dp_voxlet", "no_clamp", "direct_noise"]
    mode_labels = {
        "dp_voxlet": "Full DP-VOXLET (VAE + L∞ Clamp)",
        "no_clamp": "w/o L∞ Clamping",
        "direct_noise": "w/o VAE (Direct 256-d Noise)",
    }
    colors = {"dp_voxlet": "#1f77b4", "no_clamp": "#ff7f0e", "direct_noise": "#d62728"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    x = np.arange(len(sigmas))
    w = 0.25

    for idx, m in enumerate(modes):
        sub = {r["sigma"]: r for r in ablation_rows if r["mode"] == m}
        eers = [sub[s]["eer_aa_pct"] for s in sigmas]
        wers = [sub[s]["wer_pct"] for s in sigmas]
        offset = (idx - 1) * w

        b1 = ax1.bar(x + offset, eers, width=w, color=colors[m], label=mode_labels[m], alpha=0.9)
        b2 = ax2.bar(x + offset, wers, width=w, color=colors[m], label=mode_labels[m], alpha=0.9)
        for bar in b1:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=8)
        for bar in b2:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=8)

    for ax, title, ylabel, ymax in [
        (ax1, "Privacy: EER (A-A, %) ↑", "EER (%)", 60),
        (ax2, "Utility: WER (%) ↓ (Lower = Intelligible)", "WER (%)", 115),
    ]:
        ax.set_xticks(x)
        ax.set_xticklabels([f"σ={s:g}" for s in sigmas])
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, ymax)
        ax.grid(axis="y", alpha=0.25)

    ax2.legend(loc="upper left", fontsize=8.8, framealpha=0.95)
    fig.suptitle("Ablation Study on OpenVoice v2 (LibriSpeech 100 utts): Effect of DP-VAE & L∞ Clamping", y=1.02)
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def plot_backbone_comparison(ov_rows: List[Dict[str, Any]], ns3_rows: List[Dict[str, Any]], out_png: Path) -> None:
    plt.rcParams.update({"font.size": 10.5, "figure.dpi": 180})
    ov_sig = [r for r in ov_rows if r["setting"] != "original"]
    ns3_sig = [r for r in ns3_rows if r["setting"] != "original"]
    sigmas = [r["sigma"] for r in ov_sig]
    x = np.arange(len(sigmas))
    x_labels = [f"σ={s:g}" for s in sigmas]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.5))

    ax1.plot(x, [r["eer_aa_pct"] for r in ov_sig], "-o", color="#1f77b4", lw=2.2, label="OpenVoice v2 (EER A-A)")
    ax1.plot(x, [r["eer_aa_pct"] for r in ns3_sig], "-s", color="#ff7f0e", lw=2.2, label="NaturalSpeech 3 (EER A-A)")
    ax1.plot(x, [r["eer_theory_paper_pct"] for r in ov_sig], ":^", color="#2ca02c", lw=1.6, label="Theoretical Bound Φ(-μ/2)")
    ax1.set_title("Privacy Comparison: EER (A-A, %) ↑")
    ax1.set_xticks(x)
    ax1.set_xticklabels(x_labels)
    ax1.set_ylabel("EER (%)")
    ax1.set_ylim(0, 56)
    ax1.grid(True, alpha=0.25)
    ax1.legend(fontsize=8.8)

    ax2.plot(x, [r["wer_pct"] for r in ov_sig], "-o", color="#1f77b4", lw=2.2, label="OpenVoice v2 (WER)")
    ax2.plot(x, [r["wer_pct"] for r in ns3_sig], "-s", color="#d62728", lw=2.2, label="NaturalSpeech 3 (WER)")
    ax2.set_title("Utility Comparison: WER (%) ↓")
    ax2.set_xticks(x)
    ax2.set_xticklabels(x_labels)
    ax2.set_ylabel("WER (%)")
    ax2.set_ylim(0, max(105, max(r["wer_pct"] for r in ns3_sig) + 10))
    ax2.grid(True, alpha=0.25)
    ax2.legend(fontsize=8.8)

    fig.suptitle("Cross-Backbone Evaluation: OpenVoice v2 vs NaturalSpeech 3 (FACodec v2)", y=1.02)
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def save_table(rows: List[Dict[str, Any]], csv_path: Path, json_path: Path) -> None:
    json_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="DP-VOXLET Phase 2 Quantitative EER/WER Evaluation")
    parser.add_argument("--num-speakers", type=int, default=20, help="Speakers for main eval (default: 20)")
    parser.add_argument("--utts-per-speaker", type=int, default=10, help="Utterances per speaker (default: 10)")
    parser.add_argument("--ablation-speakers", type=int, default=10, help="Speakers for ablation & NS3 (default: 10)")
    parser.add_argument("--skip-ns3", action="store_true", help="Skip NaturalSpeech 3 comparison")
    args = parser.parse_args()

    res_dir = PROJECT_ROOT / "experiments" / "results"
    fig_dir = PROJECT_ROOT / "experiments" / "figures"
    out_root = PROJECT_ROOT / "outputs" / "phase2_eval"
    res_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    out_root.mkdir(parents=True, exist_ok=True)

    libri_dir = PROJECT_ROOT / "data" / "librispeech" / "LibriSpeech" / "test-clean"
    manifest_path = res_dir / "librispeech_subset_manifest.json"
    wav_cache_dir = out_root / "original_wavs"

    subset = prepare_librispeech_subset(
        librispeech_dir=libri_dir,
        manifest_path=manifest_path,
        wav_cache_dir=wav_cache_dir,
        num_speakers=args.num_speakers,
        utts_per_speaker=args.utts_per_speaker,
    )
    refs = [d["transcript"] for d in subset]
    spks = [d["speaker_id"] for d in subset]
    orig_wavs = [d["wav_path"] for d in subset]

    # Smaller subset for ablation & NS3 comparison (first N speakers)
    ablation_spks = set(sorted(set(spks))[: args.ablation_speakers])
    sub_idx = [i for i, s in enumerate(spks) if s in ablation_spks]
    subset_small = [subset[i] for i in sub_idx]
    refs_small = [refs[i] for i in sub_idx]
    spks_small = [spks[i] for i in sub_idx]

    # Load independent ASV and ASR models
    asv = EcapaASV(device="cuda:0")
    print("[ASR] Loading faster-whisper base.en on CUDA FP16...")
    asr = WhisperModel("base.en", device="cuda", compute_type="float16")

    # ------------------------------------------------------------------
    # 0. Original (un-anonymized) baseline
    # ------------------------------------------------------------------
    print("\n=== [0/3] Evaluating Original Un-anonymized Baseline (200 utts) ===")
    orig_asv_embs = asv.extract_embeddings(orig_wavs)
    orig_eer = compute_eer_from_embeddings(orig_asv_embs, orig_asv_embs, spks, same_set=True)
    orig_hyps = transcribe_batch(asr, orig_wavs)
    orig_wer = compute_wer_stats(refs, orig_hyps)

    orig_row = {
        "setting": "original",
        "backend": "none",
        "mode": "original",
        "sigma": None,
        "mu_paper": None,
        "eer_theory_paper_pct": 0.0,
        "eer_aa_pct": orig_eer["eer_pct"],
        "eer_oa_pct": orig_eer["eer_pct"],
        "eer_aa_whitened_pct": compute_whitened_aa_eer(orig_asv_embs, spks),
        "mean_cos_same_aa": orig_eer["mean_cos_same"],
        "mean_cos_diff_aa": orig_eer["mean_cos_diff"],
        "wer_pct": orig_wer["wer_pct"],
        "empty_asr_rate_pct": orig_wer["empty_asr_rate_pct"],
        "avg_infer_sec": 0.0,
    }
    print(f"  Original -> EER={orig_row['eer_aa_pct']:.2f}% | WER={orig_row['wer_pct']:.2f}%")

    # ------------------------------------------------------------------
    # 1. Main Reproduction: OpenVoice v2 across 6 sigma levels (200 utts)
    # ------------------------------------------------------------------
    print("\n=== [1/3] Main Experiment: OpenVoice v2 across 6 sigma levels (200 utts) ===")
    ov_engine = DPVoxletEngine(backend="openvoice")

    print("  Pre-extracting OpenVoice source embeddings once for 200 utterances...")
    ov_src_embs: Dict[str, torch.Tensor] = {}
    t_ext = time.perf_counter()
    for item in tqdm(subset, desc="OpenVoice extract_embedding", leave=False):
        ov_src_embs[item["utt_id"]] = ov_engine.vc_wrapper.extract_embedding(item["wav_path"])
    print(f"  Extracted 200 OpenVoice embeddings in {time.perf_counter() - t_ext:.1f}s")

    sigmas_main = [0.0, 0.5, 1.0, 2.0, 5.0, 10.0]
    main_rows: List[Dict[str, Any]] = [orig_row]
    saved_embs_for_tsne: Dict[str, np.ndarray] = {
        "speaker_ids": np.array(spks),
        "orig_ecapa": orig_asv_embs,
        "orig_ov_256d": np.stack([ov_src_embs[d["utt_id"]].reshape(-1).cpu().numpy() for d in subset]),
    }

    for sigma in sigmas_main:
        out_dir = out_root / "openvoice_main" / f"sigma_{sigma}"
        wavs, total_t = anonymize_batch_fast(
            ov_engine, subset, ov_src_embs, out_dir, noise_level=sigma, mode="dp_voxlet"
        )
        asv_embs = asv.extract_embeddings(wavs)
        eer_aa = compute_eer_from_embeddings(asv_embs, asv_embs, spks, same_set=True)
        eer_oa = compute_eer_from_embeddings(orig_asv_embs, asv_embs, spks, same_set=False)
        eer_white = compute_whitened_aa_eer(asv_embs, spks)
        hyps = transcribe_batch(asr, wavs)
        wer_stat = compute_wer_stats(refs, hyps)

        mu_val = sigma_to_mu(sigma)
        eer_th = round(theoretical_eer_lower_bound(mu_val) * 100.0, 2)

        row = {
            "setting": f"sigma_{sigma}",
            "backend": "openvoice",
            "mode": "dp_voxlet",
            "sigma": sigma,
            "mu_paper": None if np.isinf(mu_val) else round(mu_val, 4),
            "eer_theory_paper_pct": eer_th,
            "eer_aa_pct": eer_aa["eer_pct"],
            "eer_oa_pct": eer_oa["eer_pct"],
            "eer_aa_whitened_pct": eer_white,
            "mean_cos_same_aa": eer_aa["mean_cos_same"],
            "mean_cos_diff_aa": eer_aa["mean_cos_diff"],
            "wer_pct": wer_stat["wer_pct"],
            "empty_asr_rate_pct": wer_stat["empty_asr_rate_pct"],
            "avg_infer_sec": round(total_t / len(subset), 3),
        }
        main_rows.append(row)
        print(
            f"  OpenVoice σ={sigma:4.1f} (μ={'∞' if np.isinf(mu_val) else f'{mu_val:4.2f}'}) | "
            f"EER(A-A)={row['eer_aa_pct']:5.2f}% | EER(O-A)={row['eer_oa_pct']:5.2f}% | "
            f"EER(White)={row['eer_aa_whitened_pct']:5.2f}% | Theory>={eer_th:5.2f}% | "
            f"WER={row['wer_pct']:5.2f}% | avg={row['avg_infer_sec']:.2f}s"
        )
        if sigma in (0.0, 1.0, 5.0, 10.0):
            saved_embs_for_tsne[f"ov_sigma_{sigma}_ecapa"] = asv_embs

    save_table(main_rows, res_dir / "phase2_main_openvoice.csv", res_dir / "phase2_main_openvoice.json")
    plot_figure3_reproduction(main_rows, fig_dir / "figure3_eer_wer_reproduction.png")

    # ------------------------------------------------------------------
    # 2. Core Ablation Study (100 utts, sigma in {1.0, 2.0, 5.0})
    # ------------------------------------------------------------------
    print(f"\n=== [2/3] Ablation Study: OpenVoice v2 ({len(subset_small)} utts) ===")
    orig_asv_small = orig_asv_embs[sub_idx]
    ablation_sigmas = [1.0, 2.0, 5.0]
    ablation_modes = ["dp_voxlet", "no_clamp", "direct_noise"]
    ablation_rows: List[Dict[str, Any]] = []

    for mode in ablation_modes:
        for sigma in ablation_sigmas:
            if mode == "dp_voxlet":
                # Reuse already generated main-experiment audio for these utterances!
                wavs = [str(out_root / "openvoice_main" / f"sigma_{sigma}" / f"{d['utt_id']}.wav") for d in subset_small]
                total_t = 0.0
            else:
                out_dir = out_root / f"openvoice_ablation_{mode}" / f"sigma_{sigma}"
                wavs, total_t = anonymize_batch_fast(
                    ov_engine, subset_small, ov_src_embs, out_dir, noise_level=sigma, mode=mode
                )
            asv_embs = asv.extract_embeddings(wavs)
            eer_aa = compute_eer_from_embeddings(asv_embs, asv_embs, spks_small, same_set=True)
            eer_oa = compute_eer_from_embeddings(orig_asv_small, asv_embs, spks_small, same_set=False)
            hyps = transcribe_batch(asr, wavs)
            wer_stat = compute_wer_stats(refs_small, hyps)

            row = {
                "mode": mode,
                "sigma": sigma,
                "eer_aa_pct": eer_aa["eer_pct"],
                "eer_oa_pct": eer_oa["eer_pct"],
                "mean_cos_same_aa": eer_aa["mean_cos_same"],
                "mean_cos_diff_aa": eer_aa["mean_cos_diff"],
                "wer_pct": wer_stat["wer_pct"],
                "empty_asr_rate_pct": wer_stat["empty_asr_rate_pct"],
            }
            ablation_rows.append(row)
            print(
                f"  Ablation {mode:12s} σ={sigma:3.1f} | EER(A-A)={row['eer_aa_pct']:5.2f}% | "
                f"EER(O-A)={row['eer_oa_pct']:5.2f}% | WER={row['wer_pct']:6.2f}% | empty={row['empty_asr_rate_pct']:5.1f}%"
            )
            if sigma == 5.0 and mode in ("direct_noise", "no_clamp"):
                saved_embs_for_tsne[f"ov_ablation_{mode}_sigma5_ecapa"] = asv_embs

    save_table(ablation_rows, res_dir / "phase2_ablation.csv", res_dir / "phase2_ablation.json")
    plot_ablation_comparison(ablation_rows, fig_dir / "ablation_comparison.png")

    # Save perturbed 256-d OpenVoice speaker embeddings for Phase 3 manifold t-SNE
    ov_dp_5 = []
    ov_direct_5 = []
    for idx, item in enumerate(subset):
        src_e = ov_src_embs[item["utt_id"]]
        seed = 2026 + idx * 17 + 500
        ov_dp_5.append(ov_engine._perturb_embedding(src_e, 5.0, seed=seed, mode="dp_voxlet").reshape(-1).cpu().numpy())
        ov_direct_5.append(ov_engine._perturb_embedding(src_e, 5.0, seed=seed, mode="direct_noise").reshape(-1).cpu().numpy())
    saved_embs_for_tsne["ov_dp_sigma5_256d"] = np.stack(ov_dp_5)
    saved_embs_for_tsne["ov_direct_sigma5_256d"] = np.stack(ov_direct_5)

    # Free OpenVoice VRAM before loading NS3
    del ov_engine
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # 3. Cross-Backbone Comparison: NaturalSpeech 3 (100 utts)
    # ------------------------------------------------------------------
    if not args.skip_ns3:
        print(f"\n=== [3/3] Cross-Backbone Comparison: NaturalSpeech 3 ({len(subset_small)} utts) ===")
        ns3_engine = DPVoxletEngine(backend="naturalspeech3")
        ns3_src_embs: Dict[str, torch.Tensor] = {}
        for item in tqdm(subset_small, desc="NS3 extract_embedding", leave=False):
            ns3_src_embs[item["utt_id"]] = ns3_engine.vc_wrapper.extract_embedding(item["wav_path"])

        ns3_rows: List[Dict[str, Any]] = []
        for sigma in sigmas_main:
            out_dir = out_root / "ns3_comparison" / f"sigma_{sigma}"
            wavs, total_t = anonymize_batch_fast(
                ns3_engine, subset_small, ns3_src_embs, out_dir, noise_level=sigma, mode="dp_voxlet"
            )
            asv_embs = asv.extract_embeddings(wavs)
            eer_aa = compute_eer_from_embeddings(asv_embs, asv_embs, spks_small, same_set=True)
            eer_oa = compute_eer_from_embeddings(orig_asv_small, asv_embs, spks_small, same_set=False)
            hyps = transcribe_batch(asr, wavs)
            wer_stat = compute_wer_stats(refs_small, hyps)
            mu_val = sigma_to_mu(sigma)
            eer_th = round(theoretical_eer_lower_bound(mu_val) * 100.0, 2)

            row = {
                "setting": f"sigma_{sigma}",
                "backend": "naturalspeech3",
                "mode": "dp_voxlet",
                "sigma": sigma,
                "mu_paper": None if np.isinf(mu_val) else round(mu_val, 4),
                "eer_theory_paper_pct": eer_th,
                "eer_aa_pct": eer_aa["eer_pct"],
                "eer_oa_pct": eer_oa["eer_pct"],
                "mean_cos_same_aa": eer_aa["mean_cos_same"],
                "mean_cos_diff_aa": eer_aa["mean_cos_diff"],
                "wer_pct": wer_stat["wer_pct"],
                "empty_asr_rate_pct": wer_stat["empty_asr_rate_pct"],
                "avg_infer_sec": round(total_t / len(subset_small), 3),
            }
            ns3_rows.append(row)
            print(
                f"  NS3       σ={sigma:4.1f} | EER(A-A)={row['eer_aa_pct']:5.2f}% | "
                f"EER(O-A)={row['eer_oa_pct']:5.2f}% | WER={row['wer_pct']:6.2f}% | "
                f"empty={row['empty_asr_rate_pct']:5.1f}% | avg={row['avg_infer_sec']:.2f}s"
            )

        save_table(ns3_rows, res_dir / "phase2_ns3_comparison.csv", res_dir / "phase2_ns3_comparison.json")
        plot_backbone_comparison(main_rows, ns3_rows, fig_dir / "backbone_openvoice_vs_ns3.png")

    np.savez_compressed(res_dir / "phase2_embeddings_for_tsne.npz", **saved_embs_for_tsne)
    print("\nALL PHASE 2 EVALUATIONS COMPLETE!")
    print(f"Results saved to: {res_dir}")
    print(f"Figures saved to: {fig_dir}")


if __name__ == "__main__":
    main()
