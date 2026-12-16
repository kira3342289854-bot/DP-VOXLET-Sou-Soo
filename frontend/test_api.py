"""
End-to-end automated smoke test for the DP-VOXLET FastAPI server & Web UI.
Tests HTML page, health/modes/presets/gallery/privacy endpoints, and real audio
anonymization + acoustic analysis across all 4 modes.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

FRONTEND_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(FRONTEND_DIR))

from fastapi.testclient import TestClient
from server import app


def main() -> None:
    client = TestClient(app)

    r_html = client.get("/")
    assert r_html.status_code == 200 and "DP-VOXLET" in r_html.text
    print("[OK] GET / -> HTML page loaded", len(r_html.text), "chars")

    r_health = client.get("/api/health").json()
    assert r_health["status"] == "ok"
    print("[OK] GET /api/health ->", r_health["device"], "| GPU:", r_health["gpu_name"])

    r_presets = client.get("/api/presets").json()["presets"]
    assert len(r_presets) >= 1
    print(f"[OK] GET /api/presets -> {len(r_presets)} presets ({[p['id'] for p in r_presets]})")

    r_gallery = client.get("/api/gallery").json()["figures"]
    assert len(r_gallery) >= 10
    r_fig = client.get(r_gallery[0]["url"])
    assert r_fig.status_code == 200 and r_fig.content[:8] == b"\x89PNG\r\n\x1a\n"
    print(f"[OK] GET /api/gallery -> {len(r_gallery)} figures verified (PNG valid)")

    r_priv = client.get("/api/privacy-info?sigma=5.0&mode=ns3_ext1_dppitch&mu_pitch=0.4").json()
    print(f"[OK] GET /api/privacy-info -> μ_paper={r_priv['mu_paper']}, μ_total_2U={r_priv['mu_total_strict2U']}, EER≥{r_priv['eer_lower_bound_paper_pct']}%")

    # Test real inference across all 4 modes on preset example1 (with analysis on ns3_ext1 & openvoice_official)
    for mode, do_ana in [
        ("ns3_ext1", True),
        ("ns3_ext1_dppitch", True),
        ("openvoice_official", True),
        ("ns3_official", False),
    ]:
        resp = client.post(
            "/api/anonymize",
            data={
                "preset_id": "example1",
                "mode": mode,
                "sigma": "5.0",
                "mu_pitch": "0.4",
                "seed": "42",
                "run_analysis": "true" if do_ana else "false",
            },
        )
        assert resp.status_code == 200, f"Failed {mode}: {resp.text}"
        d = resp.json()
        # Verify returned WAV artifact
        wav_r = client.get(d["anonymized_audio_url"])
        assert wav_r.status_code == 200 and wav_r.content[:4] == b"RIFF"
        ana = d["analysis"]
        if do_ana:
            png_r = client.get(ana["comparison_plot_url"])
            assert png_r.status_code == 200 and png_r.content[:8] == b"\x89PNG\r\n\x1a\n"
            print(
                f"[OK] POST /api/anonymize ({mode:18s}) | infer={d['inference_time_sec']}s | "
                f"wall={d['wall_hit_pct']}% | ECAPA_cos={ana['ecapa_cosine_similarity']:.3f} | "
                f"F0={ana['orig_median_f0_hz']}->{ana['anon_median_f0_hz']}Hz | ASR=\"{ana['anon_transcript']}\""
            )
        else:
            print(f"[OK] POST /api/anonymize ({mode:18s}) | infer={d['inference_time_sec']}s | WAV={len(wav_r.content)//1024}KB")

    print("\nALL FRONTEND & REST API TESTS PASSED!")


if __name__ == "__main__":
    main()
