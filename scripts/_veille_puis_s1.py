"""Surveille le VLM puis lance le scénario S1 dès qu'il repond.

Appelle la sonde existante scripts/_test_sante_vlm.py via subprocess (elle est
reprise TELLE QUE, c'est elle qui reecrit sante_vlm_log.txt a chaque essai).
Attente entre les essais dans ce script (pas de sleep cote shell).
Arret immediat des que VLMPRET, puis lancement de scripts/test_scenario.py S1
avec capture stdout+stderr, et redaction de rapport_s1_log.txt.

Trace d'avancement horodatee dans veille_out.txt.
"""

from __future__ import annotations

import subprocess
import sys
import time

VEILLE = "veille_out.txt"
SANTE = "sante_vlm_log.txt"
RAPPORT = "rapport_s1_log.txt"
S1_OUT = "s1_out.txt"
MAX_ESSAIS = 20
PAUSE = 40


def trace(t: str) -> None:
    with open(VEILLE, "a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%H:%M:%S')} | {t}\n")


def sonder() -> tuple[int, str]:
    """Lance la sonde existante, relit son journal, renvoie (code, derniere ligne)."""
    p = subprocess.run(
        [sys.executable, "scripts/_test_sante_vlm.py"],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    try:
        with open(SANTE, encoding="utf-8", errors="replace") as f:
            lignes = [l.strip() for l in f.read().splitlines() if l.strip()]
    except OSError as e:
        return 9, f"journal illisible: {e}"
    dernier = lignes[-1] if lignes else "(journal vide)"
    return p.returncode, dernier


def lancer_s1() -> tuple[int, str]:
    p = subprocess.run(
        [sys.executable, "scripts/test_scenario.py", "S1"],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    sortie = (p.stdout or "") + (("\n[stderr]\n" + p.stderr) if p.stderr else "")
    with open(S1_OUT, "w", encoding="utf-8") as f:
        f.write(sortie)
    return p.returncode, sortie


def ecrire_rapport(entete: str, corps: str) -> None:
    with open(RAPPORT, "w", encoding="utf-8") as f:
        f.write(f"{entete}\n\n{corps}\n")


def main() -> int:
    with open(VEILLE, "w", encoding="utf-8") as fh:
        fh.write(f"veille demarree {time.strftime('%H:%M:%S')}\n")

    for essai in range(1, MAX_ESSAIS + 1):
        code, dernier = sonder()
        pret = dernier == "VLMPRET" or (code == 0 and "VLMPRET" in dernier)
        trace(f"essai {essai}/{MAX_ESSAIS} code={code} dernier={dernier} -> {'PRET' if pret else 'PAS PRET'}")
        if pret:
            trace("VLM pret, lancement de S1")
            try:
                c, sortie = lancer_s1()
            except BaseException as e:  # noqa: BLE001
                ecrire_rapport("S1 ECHEC", f"lancement impossible : {e!r}")
                trace(f"S1 non lancable : {e!r}")
                return 1
            lignes = [l for l in sortie.splitlines() if l.strip()]
            fin = "\n".join(lignes[-25:]) if lignes else "(sortie vide)"
            if c == 0 and "REUSSI" in sortie:
                ecrire_rapport(f"S1 REUSSI (code {c}, apres {essai} essai(s) de veille)", fin)
                trace(f"S1 REUSSI code={c}")
                return 0
            ecrire_rapport(f"S1 ECHEC (code {c}, apres {essai} essai(s) de veille)", fin)
            trace(f"S1 ECHEC code={c}")
            return 1
        if essai < MAX_ESSAIS:
            time.sleep(PAUSE)

    ecrire_rapport(
        "abandon : VLM toujours non repondant apres 20 essais",
        "Aucun VLMPRET obtenu ; S1 non lance.",
    )
    trace("abandon apres 20 essais")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
