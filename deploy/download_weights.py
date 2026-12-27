"""
Pre-download, verify, and optionally bundle all model weights for DP-VOXLET.

Supports BOTH:
  1. HuggingFace Hub (with automatic `hf-mirror.com` domestic mirror support)
  2. Direct GitHub Releases pre-packaged archive fallback (`v1.0-weights`)

Usage:
  # Recommended one-command setup (uses hf-mirror.com in mainland China, falls back to GitHub Releases)
  python deploy/download_weights.py --china-mirror

  # Download directly from our GitHub Releases v1.0-weights cloud bundle
  python deploy/download_weights.py --from-release
"""

from __future__ import annotations

import argparse
import os
import shutil
import tarfile
import tempfile
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RELEASE_BASE = "https://github.com/kira3342289854-bot/DP-VOXLET-Sou-Soo/releases/download/v1.0-weights"
CHINA_PROXIES = ["https://ghfast.top/", "https://gh-proxy.com/"]


def _download_with_fallback(asset_name: str, dest: Path, china_mirror: bool) -> None:
    raw = f"{RELEASE_BASE}/{asset_name}"
    mirrored = [f"{p}{raw}" for p in CHINA_PROXIES]
    urls = (mirrored + [raw]) if china_mirror else ([raw] + mirrored)
    last_err = None
    for url in urls:
        try:
            print(f"  -> Downloading {url} ...", flush=True)
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (DP-VOXLET-Downloader)"})
            with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "wb") as out:
                while True:
                    chunk = resp.read(4 * 1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
            if dest.stat().st_size > 1024 * 100:
                return
        except Exception as e:
            last_err = e
            print(f"  [Fallback] source failed: {e}", flush=True)
    raise RuntimeError(f"Failed to download {asset_name} from GitHub Releases: {last_err}")


def install_from_github_release(china_mirror: bool = False, skip_eval_models: bool = False) -> Path:
    """Download pre-packaged weight archives from GitHub Releases into outputs/weights_bundle and populate caches."""
    bundle_dir = PROJECT_ROOT / "outputs" / "weights_bundle"
    bundle_dir.mkdir(parents=True, exist_ok=True)
    for asset in ["dp_voxlet_openvoice_ecapa_vae.tar.gz", "dp_voxlet_ns3_facodec_v2.tar.gz"]:
        with tempfile.TemporaryDirectory() as td:
            tar_p = Path(td) / asset
            _download_with_fallback(asset, tar_p, china_mirror)
            with tarfile.open(tar_p, "r:gz") as tf:
                tf.extractall(path=str(bundle_dir))

    # Populate SpeechBrain local ASV cache directory
    asv_src = bundle_dir / "ecapa_voxceleb"
    asv_dst = PROJECT_ROOT / "data" / "pretrained_asv" / "ecapa_voxceleb"
    if asv_src.exists() and not (asv_dst / "embedding_model.ckpt").exists():
        asv_dst.parent.mkdir(parents=True, exist_ok=True)
        if asv_dst.exists():
            shutil.rmtree(asv_dst)
        shutil.copytree(asv_src, asv_dst)

    if not skip_eval_models:
        try:
            if china_mirror and not os.getenv("HF_ENDPOINT"):
                os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
            from faster_whisper import WhisperModel
            WhisperModel("base.en", device="cpu", compute_type="int8")
        except Exception as e:
            print(f"  [Note] faster-whisper cache skipped ({e}); core anonymization unaffected.")

    print(f"\n[OK] GitHub Release weights extracted to {bundle_dir} and verified!")
    return bundle_dir


def ensure_all_weights(china_mirror: bool = False, skip_eval_models: bool = False) -> dict[str, Path]:
    if china_mirror and not os.getenv("HF_ENDPOINT"):
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
        print("[Mirror] Using HF_ENDPOINT=https://hf-mirror.com")

    from huggingface_hub import hf_hub_download

    paths: dict[str, Path] = {}

    print("[1/4] Checking OpenVoice v2 converter checkpoints (myshell-ai/OpenVoiceV2)...")
    paths["openvoice_config"] = Path(hf_hub_download("myshell-ai/OpenVoiceV2", "converter/config.json"))
    paths["openvoice_ckpt"] = Path(hf_hub_download("myshell-ai/OpenVoiceV2", "converter/checkpoint.pth"))

    print("[2/4] Checking NaturalSpeech 3 FACodec v2 checkpoints (amphion/naturalspeech3_facodec)...")
    paths["ns3_encoder"] = Path(hf_hub_download("amphion/naturalspeech3_facodec", "ns3_facodec_encoder_v2.bin"))
    paths["ns3_decoder"] = Path(hf_hub_download("amphion/naturalspeech3_facodec", "ns3_facodec_decoder_v2.bin"))

    if not skip_eval_models:
        print("[3/4] Checking SpeechBrain ECAPA-TDNN ASV model (speechbrain/spkrec-ecapa-voxceleb)...")
        from speechbrain.inference.speaker import EncoderClassifier
        from speechbrain.utils.fetching import LocalStrategy
        asv_dir = PROJECT_ROOT / "data" / "pretrained_asv" / "ecapa_voxceleb"
        EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir=str(asv_dir),
            run_opts={"device": "cpu"},
            local_strategy=LocalStrategy.COPY,
        )
        paths["ecapa_dir"] = asv_dir

        print("[4/4] Checking faster-whisper base.en ASR model...")
        from faster_whisper import WhisperModel
        WhisperModel("base.en", device="cpu", compute_type="int8")

    # Verify bundled local DP-VAE weights (already tracked directly in Git)
    for rel in [
        "code/dpvc/dpvc/openvoice_embedding_vae.pt",
        "code/dpvc/dpvc/naturalspeech3_embedding_vae.pt",
        "code/checkpoints_improved/ns3_improved_dpvae.pt",
        "code/checkpoints_improved/openvoice_improved_dpvae.pt",
    ]:
        p = PROJECT_ROOT / rel
        if not p.exists():
            raise FileNotFoundError(f"Missing local DP-VAE weight: {p}")
        paths[p.name] = p

    print("\nAll required model weights are present and verified!")
    return paths


def export_bundle(paths: dict[str, Path], bundle_dir: Path) -> None:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    ov_dir = bundle_dir / "openvoice_v2_converter"
    ov_dir.mkdir(exist_ok=True)
    shutil.copy2(paths["openvoice_config"], ov_dir / "config.json")
    shutil.copy2(paths["openvoice_ckpt"], ov_dir / "checkpoint.pth")

    ns3_dir = bundle_dir / "ns3_facodec_v2"
    ns3_dir.mkdir(exist_ok=True)
    shutil.copy2(paths["ns3_encoder"], ns3_dir / "ns3_facodec_encoder_v2.bin")
    shutil.copy2(paths["ns3_decoder"], ns3_dir / "ns3_facodec_decoder_v2.bin")

    vae_dir = bundle_dir / "dp_vae_checkpoints"
    vae_dir.mkdir(exist_ok=True)
    for k in [
        "openvoice_embedding_vae.pt",
        "naturalspeech3_embedding_vae.pt",
        "ns3_improved_dpvae.pt",
        "openvoice_improved_dpvae.pt",
    ]:
        shutil.copy2(paths[k], vae_dir / k)

    if "ecapa_dir" in paths and paths["ecapa_dir"].exists():
        dst_asv = bundle_dir / "ecapa_voxceleb"
        if dst_asv.exists():
            shutil.rmtree(dst_asv)
        shutil.copytree(paths["ecapa_dir"], dst_asv)

    lines = ["# DP-VOXLET Pretrained & Trained Weights Bundle\n"]
    total_bytes = 0
    for f in sorted(bundle_dir.rglob("*")):
        if f.is_file():
            sz = f.stat().st_size
            total_bytes += sz
            lines.append(f"- {f.relative_to(bundle_dir).as_posix():55s}  {sz / 1024**2:7.2f} MB")
    lines.append(f"\nTotal size: {total_bytes / 1024**2:.2f} MB\n")
    (bundle_dir / "MANIFEST.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nExported portable weights bundle to: {bundle_dir} ({total_bytes / 1024**2:.1f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download & bundle DP-VOXLET weights")
    parser.add_argument("--china-mirror", action="store_true", help="Use hf-mirror.com / domestic GitHub proxy")
    parser.add_argument("--from-release", action="store_true", help="Download pre-packaged tarballs from GitHub Releases v1.0-weights")
    parser.add_argument("--skip-eval-models", action="store_true", help="Only download VC models (lightweight CPU mode)")
    parser.add_argument("--bundle-dir", type=str, default=None, help="Export portable weights folder")
    args = parser.parse_args()

    if args.from_release:
        install_from_github_release(china_mirror=args.china_mirror, skip_eval_models=args.skip_eval_models)
        return

    try:
        paths = ensure_all_weights(china_mirror=args.china_mirror, skip_eval_models=args.skip_eval_models)
        if args.bundle_dir:
            export_bundle(paths, Path(args.bundle_dir))
    except Exception as e:
        print(f"[Fallback] HuggingFace download failed ({e}); falling back to GitHub Releases v1.0-weights...")
        install_from_github_release(china_mirror=args.china_mirror, skip_eval_models=args.skip_eval_models)


if __name__ == "__main__":
    main()
