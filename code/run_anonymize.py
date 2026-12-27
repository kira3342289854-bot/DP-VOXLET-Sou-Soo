"""
Unified DP-VOXLET inference engine and CLI for wild audio speaker anonymization.

Supports:
- Both OpenVoice v2 (paper primary backbone) and NaturalSpeech 3 FACodec v2
- Arbitrary wild audio formats (.wav, .mp3, .m4a, .flac, .ogg, .webm) via ffmpeg/pydub
- Privacy budget conversion: noise_level (sigma) <-> mu-GDP <-> theoretical EER lower bound
- Ablation modes (dp_voxlet / direct_noise / no_clamp) for Phase 2 experiments
- Reusable Python API for evaluation scripts (Phase 2/3) and Web frontend (Phase 4/5)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import time
import warnings
from pathlib import Path
from typing import Any, Dict, Literal, Optional

# Ensure Conda FFmpeg bin is automatically on PATH on Windows (works even without `conda activate`)
_CONDA_LIB_BIN = str(Path(sys.executable).resolve().parent / "Library" / "bin")
if os.path.isdir(_CONDA_LIB_BIN) and _CONDA_LIB_BIN not in os.environ.get("PATH", ""):
    os.environ["PATH"] = _CONDA_LIB_BIN + os.pathsep + os.environ.get("PATH", "")

# Ensure code/dpvc/dpvc takes precedence over namespace shadowing from code/dpvc/
_DPVC_REPO_ROOT = str(Path(__file__).resolve().parent / "dpvc")
if os.path.isdir(_DPVC_REPO_ROOT) and _DPVC_REPO_ROOT not in sys.path:
    sys.path.insert(0, _DPVC_REPO_ROOT)

import numpy as np
import soundfile as sf
import torch

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)


BackendName = Literal["openvoice", "naturalspeech3"]
AblationMode = Literal["dp_voxlet", "direct_noise", "no_clamp"]


# ---------------------------------------------------------------------------
# Theoretical privacy math (Gaussian Differential Privacy, Defs. 1-3)
# ---------------------------------------------------------------------------

def _norm_cdf(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def sigma_to_mu(noise_level: float) -> float:
    """Convert normalized noise level (sigma) to privacy parameter mu (paper convention: mu = 1/sigma)."""
    if noise_level < 0:
        raise ValueError("noise_level must be >= 0")
    if noise_level == 0:
        return float("inf")
    return 1.0 / float(noise_level)


def mu_to_sigma(mu: float) -> float:
    """Convert privacy parameter mu to normalized noise level (sigma = 1/mu)."""
    if mu < 0:
        raise ValueError("mu must be >= 0")
    if math.isinf(mu):
        return 0.0
    if mu == 0:
        raise ValueError("mu = 0 corresponds to infinite noise and cannot be sampled numerically")
    return 1.0 / float(mu)


def theoretical_eer_lower_bound(mu: float) -> float:
    """
    Theoretical EER lower bound under mu-GDP (Def. 2):
      G_mu(alpha) = Phi(Phi^{-1}(1 - alpha) - mu)
      At EER, alpha = G_mu(alpha) => EER_min(mu) = Phi(-mu / 2).
    Returns a float in [0.0, 0.5].
    """
    if math.isinf(mu):
        return 0.0
    if mu <= 0:
        return 0.5
    return _norm_cdf(-mu / 2.0)


def privacy_summary(noise_level: float) -> Dict[str, float]:
    """Return both paper-convention mu and strict 2U-sensitivity mu along with EER lower bounds."""
    mu_paper = sigma_to_mu(noise_level)
    eer_paper = theoretical_eer_lower_bound(mu_paper)
    # Note: For two vectors clipped to ||z||_2 <= U, worst-case L2 sensitivity is 2U
    mu_strict = float("inf") if noise_level == 0 else 2.0 / float(noise_level)
    eer_strict = theoretical_eer_lower_bound(mu_strict)
    return {
        "noise_level": float(noise_level),
        "mu_paper": mu_paper,
        "eer_lower_bound_paper": eer_paper,
        "mu_strict_2U": mu_strict,
        "eer_lower_bound_strict_2U": eer_strict,
    }


# ---------------------------------------------------------------------------
# Wild audio preprocessing
# ---------------------------------------------------------------------------

def prepare_input_wav(input_path: str | Path, tmp_dir: str, target_sr: int = 16000) -> tuple[str, float]:
    """
    Convert any input audio (.wav, .mp3, .m4a, .flac, .ogg, .webm, etc.) to a clean
    mono PCM WAV file suitable for OpenVoice / NaturalSpeech 3.
    Returns (prepared_wav_path, duration_seconds).
    """
    input_path = Path(input_path)
    if not input_path.exists():
        raise FileNotFoundError(f"Input audio not found: {input_path}")

    out_wav = str(Path(tmp_dir) / f"{input_path.stem}_prepared.wav")

    try:
        # Fast path for formats supported directly by soundfile (WAV/FLAC/OGG)
        audio, sr = sf.read(str(input_path), always_2d=True)
        audio = audio.mean(axis=1).astype(np.float32)  # mono
        if sr != target_sr:
            import librosa
            audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)
            sr = target_sr
    except Exception:
        # General fallback via pydub + ffmpeg (MP3/M4A/WEBM/AAC/AMR/etc.)
        from pydub import AudioSegment
        seg = AudioSegment.from_file(str(input_path))
        seg = seg.set_channels(1).set_frame_rate(target_sr)
        samples = np.array(seg.get_array_of_samples(), dtype=np.float32)
        max_val = float(1 << (8 * seg.sample_width - 1))
        audio = samples / max_val
        sr = target_sr

    if audio.size == 0 or len(audio) / sr < 0.15:
        raise ValueError(f"Input audio is empty or too short (<0.15s): {input_path}")

    # Prevent clipping while preserving natural loudness
    peak = float(np.max(np.abs(audio)))
    if peak > 0.99:
        audio = audio * (0.99 / peak)

    sf.write(out_wav, audio, sr, subtype="PCM_16")
    return out_wav, float(len(audio) / sr)


# ---------------------------------------------------------------------------
# Reusable DP-VOXLET Engine
# ---------------------------------------------------------------------------

class DPVoxletEngine:
    """Reusable speaker anonymization engine wrapping dpvc backends."""

    def __init__(self, backend: BackendName = "openvoice", device: Optional[str] = None):
        import dpvc

        self.backend: BackendName = backend
        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")

        if backend == "openvoice":
            self.vc_wrapper = dpvc.OpenVoiceWrapper(device=self.device)
        elif backend == "naturalspeech3":
            self.vc_wrapper = dpvc.NaturalSpeech3Wrapper()
            self.device = self.vc_wrapper.device
        else:
            raise ValueError(f"Unsupported backend: {backend}. Choose 'openvoice' or 'naturalspeech3'.")

        self.anonymizer = dpvc.Anonymizer(self.vc_wrapper)
        self.vae_config = self.vc_wrapper.get_vae_config()

    @torch.inference_mode()
    def _perturb_embedding(
        self,
        source_embedding: torch.Tensor,
        noise_level: float,
        seed: Optional[int],
        mode: AblationMode,
    ) -> torch.Tensor:
        import dpvc.utils as dpvc_utils

        emb_2d = source_embedding.squeeze(-1)  # shape: (1, 256)
        if emb_2d.ndim == 1:
            emb_2d = emb_2d.unsqueeze(0)

        ae = self.anonymizer.AE

        if mode == "dp_voxlet":
            ae.set_noise_mult(noise_level if noise_level > 0 else None)
            dpvc_utils.set_seed(seed)
            return ae(emb_2d, seed=seed)

        if mode == "no_clamp":
            # Ablation: DP-VAE latent perturbation WITHOUT post-processing L2/L_inf clamping
            dpvc_utils.set_seed(seed)
            mu, logvar = ae.encoder(emb_2d)
            z = ae.reparameterize(mu, logvar)
            if noise_level > 0:
                z = ae.clip_by_l2norm(z, ae.clip_threshold)
                dpvc_utils.set_seed(seed)
                z = z + ae.clip_threshold * noise_level * torch.randn_like(z)
            return ae.decoder(z)

        if mode == "direct_noise":
            # Ablation: Gaussian speaker mechanism applied directly to 256-d speaker embedding (NO VAE)
            dpvc_utils.set_seed(seed)
            if noise_level <= 0:
                return emb_2d
            clip_u = float(ae.clip_threshold)
            norms = emb_2d.norm(p=2, dim=1, keepdim=True)
            clipped = emb_2d * torch.clamp(clip_u / (norms + 1e-8), max=1.0)
            return clipped + clip_u * noise_level * torch.randn_like(clipped)

        raise ValueError(f"Unknown ablation mode: {mode}")

    @torch.inference_mode()
    def anonymize_file(
        self,
        input_path: str | Path,
        output_path: str | Path,
        noise_level: float = 1.0,
        seed: Optional[int] = None,
        mode: AblationMode = "dp_voxlet",
        compute_embedding_cosine: bool = True,
    ) -> Dict[str, Any]:
        """Run end-to-end anonymization on any wild audio file and return metadata + metrics."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        target_sr = 22050 if self.backend == "openvoice" else 16000

        with tempfile.TemporaryDirectory() as tmp_dir:
            prepared_wav, input_dur = prepare_input_wav(input_path, tmp_dir, target_sr=target_sr)

            t0 = time.perf_counter()
            source_embedding = self.vc_wrapper.extract_embedding(prepared_wav)
            target_embedding = self._perturb_embedding(
                source_embedding=source_embedding,
                noise_level=noise_level,
                seed=seed,
                mode=mode,
            )
            self.vc_wrapper.inference(
                prepared_wav,
                str(output_path),
                source_embedding,
                target_embedding,
            )
            infer_time = time.perf_counter() - t0

            out_info = sf.info(str(output_path))

            emb_cos: Optional[float] = None
            if compute_embedding_cosine:
                out_embedding = self.vc_wrapper.extract_embedding(str(output_path))
                s_vec = source_embedding.reshape(1, -1).float()
                o_vec = out_embedding.reshape(1, -1).float()
                emb_cos = float(torch.nn.functional.cosine_similarity(s_vec, o_vec).item())

        priv = privacy_summary(noise_level)
        return {
            "backend": self.backend,
            "mode": mode,
            "device": str(self.device),
            "input_path": str(Path(input_path).resolve()),
            "output_path": str(output_path.resolve()),
            "seed": seed,
            "input_duration_sec": round(input_dur, 3),
            "output_duration_sec": round(float(out_info.duration), 3),
            "output_sample_rate": int(out_info.samplerate),
            "inference_time_sec": round(infer_time, 3),
            "embedding_cosine_similarity": round(emb_cos, 4) if emb_cos is not None else None,
            **priv,
        }


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="DP-VOXLET: Provable Speaker Anonymization CLI for wild audio"
    )
    parser.add_argument("-i", "--input", required=True, help="Input audio file path (.wav/.mp3/.m4a/.flac/...)")
    parser.add_argument("-o", "--output", required=True, help="Output anonymized .wav path")
    parser.add_argument(
        "-b", "--backend",
        choices=["openvoice", "naturalspeech3"],
        default="openvoice",
        help="Voice conversion backbone (default: openvoice)",
    )
    parser.add_argument(
        "-s", "--sigma", "--noise-level",
        dest="noise_level",
        type=float,
        default=None,
        help="Normalized Gaussian noise level sigma (default: 1.0; mutually exclusive with --mu)",
    )
    parser.add_argument(
        "--mu",
        type=float,
        default=None,
        help="Target privacy parameter mu (paper convention: sigma = 1/mu)",
    )
    parser.add_argument(
        "--mode",
        choices=["dp_voxlet", "direct_noise", "no_clamp"],
        default="dp_voxlet",
        help="Perturbation mode (default: dp_voxlet; others for ablation)",
    )
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility")
    parser.add_argument("--device", type=str, default=None, help="Device override (e.g., cuda:0 or cpu)")
    parser.add_argument("--no-cosine", action="store_true", help="Skip post-inference embedding cosine check")
    parser.add_argument("--json", action="store_true", help="Print result as JSON")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.noise_level is not None and args.mu is not None:
        raise SystemExit("Error: specify either --noise-level or --mu, not both.")
    if args.mu is not None:
        noise_level = mu_to_sigma(args.mu)
    else:
        noise_level = 1.0 if args.noise_level is None else args.noise_level

    engine = DPVoxletEngine(backend=args.backend, device=args.device)
    result = engine.anonymize_file(
        input_path=args.input,
        output_path=args.output,
        noise_level=noise_level,
        seed=args.seed,
        mode=args.mode,
        compute_embedding_cosine=not args.no_cosine,
    )

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        mu_str = "inf" if math.isinf(result["mu_paper"]) else f"{result['mu_paper']:.3f}"
        print("=" * 60)
        print(f"DP-VOXLET Anonymization Complete ({result['backend']} | {result['mode']})")
        print("-" * 60)
        print(f"Input  : {result['input_path']} ({result['input_duration_sec']}s)")
        print(f"Output : {result['output_path']} ({result['output_duration_sec']}s @ {result['output_sample_rate']}Hz)")
        print(f"Privacy: sigma={result['noise_level']} | mu={mu_str} | Theoretical EER lower bound={result['eer_lower_bound_paper']*100:.1f}%")
        print(f"Timing : {result['inference_time_sec']}s on {result['device']}")
        if result["embedding_cosine_similarity"] is not None:
            print(f"Spk Cos: {result['embedding_cosine_similarity']:.4f} (lower = stronger voice change)")
        print("=" * 60)


if __name__ == "__main__":
    main()
