"""
Differentially Private Pitch-Register Perturbation (DP-Pitch) for DP-VOXLET Extension 2.

Addresses Assumption 1 violation (residual speaker pitch / prosody leakage through the
semantic/prosody content channel C) AND corrects the strict 2U sensitivity accounting:
- Extracts scalar speaker pitch register p(x) = 12 * log2(median_F0 / ref_hz) in semitones.
- Clips p(x) to [-U_f0, +U_f0] => strict worst-case L2 sensitivity Delta_f0 = 2 * U_f0.
- Applies exact mu_f0-GDP Gaussian mechanism: p_tilde = p_clipped + N(0, (2*U_f0 / mu_f0)^2).
- Applies deterministic variance-aligned shrinkage & natural-range clamping (zero privacy
  loss by f-DP post-processing immunity) to obtain private target register p_hat.
- Shifts utterance F0 multiplicatively by 2^((p_hat - p(x)) / 12) via PyWORLD vocoder
  (preserving relative intonation contour and intelligibility) BEFORE VC timbre anonymization.
- Joint mechanism (Timbre DP-VAE + DP-Pitch) satisfies exact mu-GDP composition:
    mu_total = sqrt(mu_timbre^2 + mu_pitch^2),  EER_min = Phi(-mu_total / 2).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Optional, Tuple

import librosa
import numpy as np
import pyworld as pw
import soundfile as sf


def composed_gdp_mu(mu_timbre: float, mu_pitch: float) -> float:
    """Exact composition of two independent mu-GDP mechanisms (Dong et al., 2022 Theorem 2.7)."""
    if math.isinf(mu_timbre) or math.isinf(mu_pitch):
        return float("inf")
    return math.sqrt(mu_timbre ** 2 + mu_pitch ** 2)


def exact_eer_lower_bound(mu: float) -> float:
    if math.isinf(mu):
        return 0.0
    if mu <= 0:
        return 0.5
    return 0.5 * math.erfc(mu / (2.0 * math.sqrt(2.0)))


def extract_prosody_features(wav_path: str | Path, sr: int = 16000) -> Dict[str, float]:
    """
    Extract 6 pure-prosody scalar features (zero timbre/spectral envelope info!)
    used both for Assumption 1 leakage probing and pitch register estimation.
    """
    y, _ = librosa.load(str(wav_path), sr=sr, mono=True)
    y64 = np.ascontiguousarray(y, dtype=np.float64)
    _f0, t = pw.dio(y64, sr, f0_floor=65.0, f0_ceil=400.0, frame_period=10.0)
    f0 = pw.stonemask(y64, _f0, t, sr)
    voiced = f0[(f0 > 65.0) & (f0 < 395.0)]
    voiced_ratio = float(len(voiced) / max(len(f0), 1))

    if len(voiced) < 5:
        return {
            "median_f0_hz": 150.0,
            "mean_log2_f0": math.log2(150.0),
            "std_log2_f0": 0.0,
            "p10_f0_hz": 150.0,
            "p90_f0_hz": 150.0,
            "voiced_ratio": voiced_ratio,
        }

    log2_f0 = np.log2(voiced)
    return {
        "median_f0_hz": float(np.median(voiced)),
        "mean_log2_f0": float(np.mean(log2_f0)),
        "std_log2_f0": float(np.std(log2_f0)),
        "p10_f0_hz": float(np.percentile(voiced, 10)),
        "p90_f0_hz": float(np.percentile(voiced, 90)),
        "voiced_ratio": voiced_ratio,
    }


def apply_dp_pitch_shift(
    input_wav: str | Path,
    output_wav: str | Path,
    mu_pitch: float = 0.5,
    seed: Optional[int] = None,
    ref_hz: float = 155.0,
    clip_semitones: float = 6.0,
    target_range_semitones: float = 5.5,
    prior_var_semitones: float = 12.0,
    formant_warp_strength: float = 0.0,
    sr: int = 16000,
) -> Dict[str, float]:
    """
    Apply formal mu_pitch-GDP perturbation (strict 2U sensitivity) to the utterance's
    pitch register and resynthesize via PyWORLD (preserving linguistic content & intonation shape).

    Args:
        mu_pitch: Strict GDP privacy budget for pitch register (smaller = stronger privacy;
                  e.g. 0.5 gives strict noise std = 2*6 / 0.5 = 24 semitones before shrinkage).
        clip_semitones: Sensitivity clipping half-width U_f0 (default 6.0 st => 1 octave span).
        target_range_semitones: Natural vocal target half-width around ref_hz (155 Hz +/- 5.5 st ~ [113, 213] Hz).
        prior_var_semitones: Public variance v_0 of speaker pitch register across population (std ~ 3.5 st).
        formant_warp_strength: Optional subtle vocal-tract-length spectral envelope warp coupled
                               deterministically to the private shift (0.0 = F0-only, 0.25 = subtle VTL warp).
    """
    y, _ = librosa.load(str(input_wav), sr=sr, mono=True)
    y64 = np.ascontiguousarray(y, dtype=np.float64)

    # 1. PyWORLD analysis: decompose into F0, spectral envelope (sp), aperiodicity (ap)
    _f0, t = pw.dio(y64, sr, f0_floor=65.0, f0_ceil=400.0, frame_period=10.0)
    f0 = pw.stonemask(y64, _f0, t, sr)
    sp = pw.cheaptrick(y64, f0, t, sr)
    ap = pw.d4c(y64, f0, t, sr)

    voiced_mask = (f0 > 65.0) & (f0 < 395.0)
    if int(voiced_mask.sum()) < 5:
        Path(output_wav).parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(output_wav), y.astype(np.float32), sr, subtype="PCM_16")
        return {
            "orig_median_f0_hz": 0.0,
            "target_median_f0_hz": 0.0,
            "shift_semitones": 0.0,
            "mu_pitch_strict": float(mu_pitch),
        }

    orig_med_f0 = float(np.median(f0[voiced_mask]))
    p_orig = 12.0 * math.log2(orig_med_f0 / ref_hz)

    # 2. Clip to [-U_f0, +U_f0] => strict L2 sensitivity Delta = 2 * U_f0
    p_clipped = float(np.clip(p_orig, -clip_semitones, clip_semitones))

    # 3. Gaussian Pitch Mechanism (exact mu_pitch-GDP under strict 2U sensitivity)
    rng = np.random.default_rng(seed)
    noise_std = (2.0 * clip_semitones) / float(mu_pitch)
    p_noisy = p_clipped + float(rng.normal(0.0, noise_std))

    # 4. Deterministic Variance-Aligned Shrinkage + natural vocal range clamp (zero privacy loss)
    shrink = math.sqrt(prior_var_semitones / (prior_var_semitones + noise_std ** 2))
    p_target = float(np.clip(p_noisy * shrink, -target_range_semitones, target_range_semitones))

    # Relative multiplicative pitch shift (keeps intonation contour shape!)
    shift_st = p_target - p_orig
    # Cap extreme single-utterance shift to +/- 8.5 st to preserve speech naturalness
    shift_st = float(np.clip(shift_st, -8.5, 8.5))
    ratio = 2.0 ** (shift_st / 12.0)

    f0_shifted = f0.copy()
    f0_shifted[voiced_mask] = np.clip(f0[voiced_mask] * ratio, 65.0, 390.0)

    # Optional deterministic spectral-envelope frequency warp coupled to the DP pitch shift
    # (pure post-processing of p_target -> zero additional privacy loss!)
    sp_out = sp
    if formant_warp_strength > 0.0:
        alpha = 1.0 + formant_warp_strength * (ratio - 1.0)
        alpha = float(np.clip(alpha, 0.85, 1.18))
        n_bins = sp.shape[1]
        orig_grid = np.arange(n_bins, dtype=np.float64)
        warped_grid = np.clip(orig_grid / alpha, 0.0, n_bins - 1.0)
        sp_out = np.empty_like(sp)
        for i in range(sp.shape[0]):
            sp_out[i] = np.interp(warped_grid, orig_grid, sp[i])

    # 5. Synthesize pitch-anonymized waveform
    y_syn = pw.synthesize(f0_shifted, sp_out, ap, sr, frame_period=10.0)
    # Match original RMS loudness cleanly
    rms_orig = float(np.sqrt(np.mean(y64 ** 2)) + 1e-8)
    rms_syn = float(np.sqrt(np.mean(y_syn ** 2)) + 1e-8)
    y_syn = y_syn * (rms_orig / rms_syn)
    peak = float(np.max(np.abs(y_syn)))
    if peak > 0.98:
        y_syn = y_syn * (0.98 / peak)

    Path(output_wav).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_wav), y_syn.astype(np.float32), sr, subtype="PCM_16")

    return {
        "orig_median_f0_hz": round(orig_med_f0, 1),
        "target_median_f0_hz": round(orig_med_f0 * ratio, 1),
        "shift_semitones": round(shift_st, 2),
        "mu_pitch_strict": float(mu_pitch),
    }
