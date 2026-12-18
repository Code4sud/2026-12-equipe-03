"""Test de bout en bout sans LLM : S1 « Dépose le cube bleu sur le plateau bleu. »

Enchaîne la boucle complète — observer, saisir, déposer, vérifier — sans passer
par l'agent Oreus, pour valider la vision, la calibration et le bras.

    .venv/bin/python scripts/test_scenario.py S1
"""

from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: F401,E402

from agent.agent import Agent  # noqa: E402


def main(scenario: str = "S1") -> int:
    servo = os.getenv("PAIPER_SERVO", "0").lower() not in ("0", "false", "no")
    a = Agent(servo=servo)
    print(f"mode mouvement : {'servo visuel' if servo else 'calibration'}")
    print(f"== scénario {scenario}")
    a.charger_scenario(scenario)
    time.sleep(1.0)

    sc = a.scene()
    print("cubes   :", [(c["id"], c["color"], c["size"], c["x"], c["y"])
                        for c in sc if c["kind"] == "cube"])
    print("plateaux:", [(p["id"], p["color"], p["x"], p["y"])
                        for p in sc if p["kind"] == "tray"])

    cube = next((
        c for c in sc
        if c["kind"] == "cube"
        and c["color"] == "bleu"
        and 0.12 <= c["x"] <= 0.30
        and -0.20 <= c["y"] <= 0.20
    ), None)
    plateau = next((p for p in sc if p["kind"] == "tray" and p["color"] == "bleu"), None)
    if not cube or not plateau:
        print("ÉCHEC : cube bleu ou plateau bleu introuvable")
        a.garer()
        return 1

    print(f"-> saisir {cube['id']} (bleu) à ({cube['x']}, {cube['y']})")
    prise = a.saisir_cube(cube["id"])
    print("   saisie :", prise.get("ok"), "tenu :", prise.get("tenu"))
    if not prise.get("ok"):
        print("ÉCHEC : le cube n'a pas été saisi")
        a.garer()
        return 1

    print(f"-> déposer sur {plateau['id']} (bleu) à ({plateau['x']}, {plateau['y']})")
    pose = a.deposer_au_point(plateau_id=plateau["id"])
    print("   dépôt :", pose.get("ok"), [c["color"] for c in pose.get("cubes_sur_place", [])])

    # vérification finale : un cube bleu est sur le plateau
    final = a.scene()
    sur_plateau = [
        c for c in final
        if c["kind"] == "cube" and c["color"] == "bleu"
        and abs(c["x"] - plateau["x"]) < 0.05 and abs(c["y"] - plateau["y"]) < 0.05
    ]
    print("vérification : bleus sur le plateau =", len(sur_plateau))
    print("journal :")
    for l in a.journal[-14:]:
        print("  ", l["genre"], "|", l["texte"])
    a.garer()
    if sur_plateau:
        print("RÉUSSI")
        return 0
    print("ÉCHEC : aucun cube bleu sur le plateau")
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "S1"))
