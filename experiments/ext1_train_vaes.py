"""
Extension 1 (Part A): Train scale-aligned beta-DP-VAEs for NaturalSpeech 3 and OpenVoice,
comparing latent distribution health against the official (ELBO-mismatched) checkpoints.

Saves:
- code/checkpoints_improved/ns3_improved_dpvae.pt
- code/checkpoints_improved/openvoice_improved_dpvae.pt
- experiments/results/ext1_vae_training_summary.json
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import torch

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "code"))
sys.path.insert(0, str(PROJECT_ROOT / "code" / "dpvc"))

from dpvc.model_embedding_vae import VariationalAutoencoder
from improved_dpvae import train_improved_dpvae


def inspect_official_vae(vae_path: Path, embeddings: torch.Tensor, U: float, post_clip: float) -> dict:
    x = embeddings.reshape(embeddings.shape[0], -1).float()
    ae = VariationalAutoencoder(input_dim=256, latent_dims=6, clip_threshold=U, post_clip_threshold=post_clip)
    ae.load_state_dict(torch.load(vae_path, map_location="cpu", weights_only=True))
    ae.eval()
    with torch.no_grad():
        mu, lv = ae.encoder(x)
        std = torch.exp(0.5 * lv)
        recon = ae.decoder(mu)
        cos = float(torch.nn.functional.cosine_similarity(x, recon, dim=1).mean().item())
        mse = float(((x - recon) ** 2).sum(dim=1).mean().item())
        kl = float((-0.5 * (1.0 + lv - mu.pow(2) - lv.exp()).sum(dim=1)).mean().item())
        norms = mu.norm(p=2, dim=1)
        # Measure wall-hit rate at sigma = 5.0
        torch.manual_seed(42)
        z_c = ae.clip_by_l2norm(mu + std * torch.randn_like(std), U)
        z_n = z_c + U * 5.0 * torch.randn_like(z_c)
        z_l2 = ae.clip_by_l2norm(z_n, 2.0 * U)
        z_p = torch.clamp(z_l2, -post_clip, post_clip)
        wall_rate = float((z_p.abs() >= post_clip - 1e-6).float().mean().item() * 100.0)
        dec_n = ae.decoder(z_p)
        dec_norm_mean = float(dec_n.norm(p=2, dim=1).mean().item())
        dec_norm_max = float(dec_n.norm(p=2, dim=1).max().item())
    return {
        "recon_mse": round(mse, 4),
        "kl_per_sample": round(kl, 4),
        "recon_cosine": round(cos, 4),
        "posterior_std_mean": round(float(std.mean().item()), 4),
        "latent_mu_norm_mean": round(float(norms.mean().item()), 4),
        "wall_hit_rate_sigma5_pct": round(wall_rate, 2),
        "decoded_norm_sigma5_mean": round(dec_norm_mean, 3),
        "decoded_norm_sigma5_max": round(dec_norm_max, 3),
    }


def main() -> None:
    ckpt_dir = PROJECT_ROOT / "code" / "checkpoints_improved"
    res_dir = PROJECT_ROOT / "experiments" / "results"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    summary = {}

    specs = [
        {
            "name": "naturalspeech3",
            "emb_path": PROJECT_ROOT / "code/dpvc/examples/embeddings/naturalspeech_emb.pt",
            "official_vae": PROJECT_ROOT / "code/dpvc/dpvc/naturalspeech3_embedding_vae.pt",
            "official_U": 3.0,
            "official_post": 1.0,
            "save_name": "ns3_improved_dpvae.pt",
            "betas": [0.1, 0.25, 0.5, 1.0],
            "chosen_beta": 0.25,
            "epochs": 120,
            "batch_size": 1024,
        },
        {
            "name": "openvoice",
            "emb_path": PROJECT_ROOT / "code/dpvc/examples/embeddings/openvoice_random_embeddings_cv.pt",
            "official_vae": PROJECT_ROOT / "code/dpvc/dpvc/openvoice_embedding_vae.pt",
            "official_U": 10.0,
            "official_post": 10.0,
            "save_name": "openvoice_improved_dpvae.pt",
            "betas": [0.25, 0.5, 1.0, 2.0],
            "chosen_beta": 0.5,
            "epochs": 180,
            "batch_size": 512,
        },
    ]

    for sp in specs:
        print(f"\n================ {sp['name'].upper()} ================")
        raw = torch.load(sp["emb_path"], map_location="cpu")
        embs = raw["data"] if isinstance(raw, dict) else raw
        embs = embs.reshape(embs.shape[0], -1).float()

        off_stats = inspect_official_vae(sp["official_vae"], embs[:2000], sp["official_U"], sp["official_post"])
        print("  [Official VAE] :", off_stats)

        sweep_results = []
        best_model = None
        best_metrics = None

        for beta in sp["betas"]:
            t0 = time.perf_counter()
            model, m = train_improved_dpvae(
                embeddings=embs,
                latent_dims=6,
                beta=beta,
                clip_threshold=3.0,
                epochs=sp["epochs"],
                batch_size=sp["batch_size"],
                lr=2e-3,
                seed=42,
            )
            dt = time.perf_counter() - t0
            m["train_sec"] = round(dt, 2)
            # Check sigma=5.0 wall hit rate & decoded norm stability
            model.eval()
            model.set_noise_mult(5.0)
            model.set_postproc_mode("variance_shrinkage")
            with torch.no_grad():
                sample_x = embs[:1000].to(next(model.parameters()).device)
                dec5 = model(sample_x, seed=42)
                m["wall_hit_rate_sigma5_pct"] = round(model.last_dp_stats["wall_hit_rate"] * 100.0, 2)
                m["decoded_norm_sigma5_mean"] = round(float(dec5.norm(p=2, dim=1).mean().item()), 3)
                m["decoded_norm_sigma5_max"] = round(float(dec5.norm(p=2, dim=1).max().item()), 3)
            sweep_results.append(m)
            print(
                f"  [Improved β={beta:4.2f}] ({dt:4.1f}s) | val_cos={m['val_recon_cosine']:.4f} | "
                f"post_std={m['posterior_std_mean']:.4f} | ||μ||={m['latent_mu_norm_mean']:.2f} | "
                f"wall@σ5={m['wall_hit_rate_sigma5_pct']:.1f}% | dec_norm@σ5={m['decoded_norm_sigma5_mean']:.2f} (max {m['decoded_norm_sigma5_max']:.2f})"
            )
            if abs(beta - sp["chosen_beta"]) < 1e-9:
                best_model = model
                best_metrics = m

        assert best_model is not None
        save_path = ckpt_dir / sp["save_name"]
        torch.save(
            {
                "state_dict": best_model.cpu().state_dict(),
                "config": {
                    "input_dim": 256,
                    "latent_dims": 6,
                    "clip_threshold": 3.0,
                    "post_clip_threshold": 3.0,
                    "soft_radius_cap": 3.8,
                    "use_output_norm_guard": True,
                    "beta": sp["chosen_beta"],
                },
                "metrics": best_metrics,
            },
            save_path,
        )
        print(f"  Saved improved checkpoint -> {save_path}")

        summary[sp["name"]] = {
            "official": off_stats,
            "beta_sweep": sweep_results,
            "selected": best_metrics,
            "checkpoint": str(save_path.relative_to(PROJECT_ROOT).as_posix()),
        }

    out_json = res_dir / "ext1_vae_training_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved training summary -> {out_json}")


if __name__ == "__main__":
    main()
