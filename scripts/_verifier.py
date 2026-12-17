"""Vérification du pipeline VLM : compile, test unitaire, scénario S1 complet.

Tout est écrit dans verification_log.txt (la sortie console n'est pas toujours
affichée). Lancer :  python scripts/_verifier.py
"""

from __future__ import annotations

import os
import py_compile
import subprocess
import sys
import time

LOG = "verification_log.txt"
LIGNES: list[str] = []


def log(txt: str = "") -> None:
    LIGNES.append(txt)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(txt + "\n")


def sep(titre: str) -> None:
    log()
    log(f"===== {titre} =====")


def main() -> int:
    open(LOG, "w", encoding="utf-8").close()
    log(f"verification du {time.strftime('%Y-%m-%d %H:%M:%S')}")

    # 0. environnement (présence des clés, sans rien révéler)
    sep("0. environnement")
    existe_env = os.path.exists(".env")
    log(f"  .env présent : {existe_env}")
    for cle in ("LLM_API_KEY", "VLM_API_KEY", "LLM_BASE_URL", "VLM_BASE_URL", "VLM_MODEL", "VLM_CREATE_FILE",
                "SANDBOX_URL"):
        log(f"  {cle} : {'d�finie' if os.getenv(cle) else 'absente'}")

    # 1. compile
    sep("1. compilation")
    fichiers = [
        "agent/agent.py", "agent/vision.py", "agent/vlm.py",
        "agent/server.py", "agent/sandbox.py", "scripts/test_vlm_vision.py",
        "scripts/test_scenario.py",
    ]
    compile_ok = True
    for f in fichiers:
        try:
            py_compile.compile(f, doraise=True)
            log(f"  OK   {f}")
        except Exception as e:  # noqa: BLE001
            compile_ok = False
            log(f"  ECHEC {f} : {type(e).__name__}: {e}")

    # 2. test unitaire du pipeline d'observation (réponse VLM simulée)
    sep("2. test unitaire observation VLM (réponse simulée)")
    r = subprocess.run([sys.executable, "scripts/test_vlm_vision.py"],
                       capture_output=True, text=True, timeout=60)
    log(f"  code retour : {r.returncode}")
    for ligne in (r.stdout or "").splitlines():
        log(f"  stdout | {ligne}")
    for ligne in (r.stderr or "").splitlines():
        log(f"  stderr | {ligne}")
    unite_ok = r.returncode == 0

    # 3. scénario S1 complet sur la sandbox
    sep("3. scénario S1 sur la sandbox")
    try:
        r = subprocess.run([sys.executable, "scripts/test_scenario.py", "S1"],
                           capture_output=True, text=True, timeout=240)
        log(f"  code retour : {r.returncode}")
        for ligne in (r.stdout or "").splitlines():
            log(f"  stdout | {ligne}")
        for ligne in (r.stderr or "").splitlines():
            log(f"  stderr | {ligne}")
        scenario_ok = r.returncode == 0
    except subprocess.TimeoutExpired:
        scenario_ok = False
        log("  ECHEC : délai dépassé (240 s)")

    sep("synthese")
    log(f"  compilation      : {'OK' if compile_ok else 'ECHEC'}")
    log(f"  test unitaire    : {'OK' if unite_ok else 'ECHEC'}")
    log(f"  scenario S1      : {'OK' if scenario_ok else 'ECHEC'}")
    tout_ok = compile_ok and unite_ok and scenario_ok
    log(f"  RESULTAT GLOBAL  : {'OK' if tout_ok else 'ECHEC'}")
    log()
    return 0 if tout_ok else 1


if __name__ == "__main__":
    sys.exit(main())
