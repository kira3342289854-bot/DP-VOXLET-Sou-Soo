"""
Reproduce DP-VOXLET Paper Figure 1:
Theoretical Type-I vs Type-II error trade-off curves under mu-Gaussian Differential Privacy
and exact EER lower bounds EER_min(mu) = Phi(-mu / 2).

Outputs:
- experiments/figures/figure1_eer_lower_bound.png
- experiments/results/figure1_theory_bounds.csv
- experiments/results/figure1_theory_bounds.json
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm


def gdp_tradeoff(alpha: np.ndarray, mu: float) -> np.ndarray:
    """G_mu(alpha) = Phi(Phi^{-1}(1 - alpha) - mu), clipped away from 0/1 singularities."""
    a = np.clip(alpha, 1e-12, 1.0 - 1e-12)
    return norm.cdf(norm.ppf(1.0 - a) - mu)


def exact_eer_lower_bound(mu: float) -> float:
    """Solve alpha = G_mu(alpha) => EER_min(mu) = Phi(-mu / 2)."""
    if np.isinf(mu):
        return 0.0
    if mu <= 0:
        return 0.5
    return float(norm.cdf(-mu / 2.0))


def main() -> None:
    root = Path(__file__).resolve().parent
    fig_dir = root / "figures"
    res_dir = root / "results"
    fig_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    # Paper Figure 1 curves: mu in {0.5, 1.0, 2.0, 5.0} (and perfect privacy mu = 0)
    fig1_mus = [0.0, 0.5, 1.0, 2.0, 5.0]
    alphas = np.linspace(0.0, 1.0, 1000)

    plt.rcParams.update({
        "font.size": 11,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "figure.dpi": 180,
    })

    fig, ax = plt.subplots(figsize=(6.8, 5.6))

    colors = {
        0.0: "#666666",
        0.5: "#1f77b4",
        1.0: "#ff7f0e",
        2.0: "#2ca02c",
        5.0: "#d62728",
    }

    for mu in fig1_mus:
        beta = gdp_tradeoff(alphas, mu)
        beta[0] = 1.0
        beta[-1] = 0.0
        eer = exact_eer_lower_bound(mu)
        if mu == 0.0:
            label = f"μ=0.0 (Perfect Privacy, EER=50.0%)"
            ax.plot(alphas, beta, linestyle="--", linewidth=1.6, color=colors[mu], label=label)
        else:
            sigma = 1.0 / mu
            label = f"μ={mu:.1f}, σ={sigma:.2f} (EER≥{eer*100:.1f}%)"
            ax.plot(alphas, beta, linewidth=2.2, color=colors[mu], label=label)
        # Mark EER intersection on diagonal y = x
        ax.scatter([eer], [eer], color=colors[mu], s=36, zorder=5)

    # Diagonal y = x (EER locus)
    ax.plot([0, 1], [0, 1], linestyle=":", linewidth=1.4, color="black", alpha=0.7, label="EER line (Type I = Type II)")

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Type I Error (False Positive Rate, α)")
    ax.set_ylabel("Type II Error (False Negative Rate, β)")
    ax.set_title("DP-VOXLET Figure 1 Reproduction: μ-GDP Trade-off & EER Lower Bounds")
    ax.legend(loc="upper right", fontsize=9.2, framealpha=0.95)
    ax.set_aspect("equal", adjustable="box")

    out_png = fig_dir / "figure1_eer_lower_bound.png"
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)

    # Export full reference table covering paper Figure 1 and Figure 3 settings
    sigmas_table = [0.0, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0]
    rows = []
    for s in sigmas_table:
        mu_paper = float("inf") if s == 0 else 1.0 / s
        eer_paper = exact_eer_lower_bound(mu_paper)
        mu_strict = float("inf") if s == 0 else 2.0 / s
        eer_strict = exact_eer_lower_bound(mu_strict)
        rows.append({
            "sigma": s,
            "mu_paper_U": None if np.isinf(mu_paper) else round(mu_paper, 4),
            "eer_lower_bound_paper_pct": round(eer_paper * 100.0, 2),
            "mu_strict_2U": None if np.isinf(mu_strict) else round(mu_strict, 4),
            "eer_lower_bound_strict_2U_pct": round(eer_strict * 100.0, 2),
        })

    out_json = res_dir / "figure1_theory_bounds.json"
    out_csv = res_dir / "figure1_theory_bounds.csv"
    out_json.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved Figure 1 plot : {out_png}")
    print(f"Saved theory table  : {out_csv}")
    print("\n=== Exact Theoretical EER Lower Bounds ===")
    for r in rows:
        print(
            f"sigma={r['sigma']:4.1f} | mu(paper)={str(r['mu_paper_U']):>6s} -> EER>={r['eer_lower_bound_paper_pct']:5.2f}% "
            f"| mu(strict 2U)={str(r['mu_strict_2U']):>6s} -> EER>={r['eer_lower_bound_strict_2U_pct']:5.2f}%"
        )


if __name__ == "__main__":
    main()
