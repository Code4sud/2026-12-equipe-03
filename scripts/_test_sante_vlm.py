"""Sonde la santé de l'agent VLM sur Oreus. Écrit TOUJOURS dans sante_vlm_log.txt.

La console ne remonte rien de Python dans ce shell : ne t'appuie que sur le
journal (et le code de sortie, 0 = VLM préet, 1 = pas préet).

Lancer : python scripts/_test_sante_vlm.py
"""

from __future__ import annotations

import time
import traceback

import httpx
from dotenv import dotenv_values

LOG = "sante_vlm_log.txt"


def log(t: str = "") -> None:
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(t + "\n")


def main() -> int:
    open(LOG, "w", encoding="utf-8").close()
    log(f"sonde {time.strftime('%H:%M:%S')}")
    env = dotenv_values(".env") or {}
    cle = env.get("VLM_API_KEY") or ""
    base = (env.get("VLM_BASE_URL") or "https://app.oreus.ai/api/v1/external/inference").rstrip("/")
    modele = env.get("VLM_MODEL") or ""
    log(f"modele={modele!r} cle={cle[:5]}...-{cle[-2:]}, base={base}")

    t0 = time.time()
    try:
        r = httpx.post(
            base + "/chat/completions",
            headers={"Authorization": f"Bearer {cle}", "Content-Type": "application/json"},
            json={"model": modele, "messages": [{"role": "user", "content": "reponds juste PRET"}], "stream": False},
            timeout=25.0,
        )
        choix = r.json().get("choices") or [{}]
        corps = (choix[0].get("message", {}) or {}).get("content") or ""
        panne = any(
            m in corps.lower()
            for m in ("model provider request failed", "provider request failed", "model not loaded")
        )
        log(f"HTTP {r.status_code} en {time.time() - t0:.1f}s, panne={panne}, corps={corps[:120]!r}")
        if r.status_code == 200 and corps.strip() and not panne:
            log("VLMPRET")
            return 0
        log("VLMPASPRET")
        return 1
    except BaseException:
        log(f"ECHEC_RESEAU en {time.time() - t0:.1f}s\n{traceback.format_exc()}")
        log("VLMPASPRET")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
