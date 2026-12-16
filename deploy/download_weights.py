"""
Pre-download, verify, and optionally bundle all model weights for Huawei Cloud
deployment and Baidu Netdisk submission.

Usage:
  # 1. Pre-download all weights (use --china-mirror on Huawei Cloud in mainland China)
  python deploy/download_weights.py --china-mirror

  # 2. Export a clean portable folder `weights_bundle/` ready to zip & upload to Baidu Netdisk
  python deploy/download_weights.py --bundle-dir outputs/weights_bundle
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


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

    # Verify bundled local DP-VAE weights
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
    # 1. OpenVoice v2
    ov_dir = bundle_dir / "openvoice_v2_converter"
    ov_dir.mkdir(exist_ok=True)
    shutil.copy2(paths["openvoice_config"], ov_dir / "config.json")
    shutil.copy2(paths["openvoice_ckpt"], ov_dir / "checkpoint.pth")

    # 2. NaturalSpeech 3 FACodec v2
    ns3_dir = bundle_dir / "ns3_facodec_v2"
    ns3_dir.mkdir(exist_ok=True)
    shutil.copy2(paths["ns3_encoder"], ns3_dir / "ns3_facodec_encoder_v2.bin")
    shutil.copy2(paths["ns3_decoder"], ns3_dir / "ns3_facodec_decoder_v2.bin")

    # 3. Improved & Official DP-VAE checkpoints
    vae_dir = bundle_dir / "dp_vae_checkpoints"
    vae_dir.mkdir(exist_ok=True)
    for k in [
        "openvoice_embedding_vae.pt",
        "naturalspeech3_embedding_vae.pt",
        "ns3_improved_dpvae.pt",
        "openvoice_improved_dpvae.pt",
    ]:
        shutil.copy2(paths[k], vae_dir / k)

    # 4. ECAPA-TDNN (if downloaded)
    if "ecapa_dir" in paths and paths["ecapa_dir"].exists():
        dst_asv = bundle_dir / "ecapa_voxceleb"
        if dst_asv.exists():
            shutil.rmtree(dst_asv)
        shutil.copytree(paths["ecapa_dir"], dst_asv)

    # Write manifest with sizes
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
    parser.add_argument("--china-mirror", action="store_true", help="Use hf-mirror.com for mainland China servers")
    parser.add_argument("--skip-eval-models", action="store_true", help="Only download VC models (lightweight CPU mode)")
    parser.add_argument("--bundle-dir", type=str, default=None, help="Export portable weights folder for Baidu Netdisk")
    args = parser.parse_args()

    paths = ensure_all_weights(china_mirror=args.china_mirror, skip_eval_models=args.skip_eval_models)
    if args.bundle_dir:
        export_bundle(paths, Path(args.bundle_dir))


if __name__ == "__main__":
    main()
