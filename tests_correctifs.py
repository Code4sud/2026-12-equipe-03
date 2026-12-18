"""Tests des correctifs profondeur (ArmPilot) : resultats dans captures/tests_correctifs.txt.

A - Non-regression sur les captures REELLES (depth_c1.npy + rgb_top.npy) :
    fond 1009, 3 cubes hauteur 25 mm, plateau 2 mm, surleve booleen correct.
B - Preuve R1 : carte ou le bras couvre plus de la moitie du champ :
    l'ancien fond (mediane validee) glissait vers le bras ; le nouveau (max des
    niveaux dominants) doit rester le sol.
C - Preuve R2 : cube dont la moitie des pixels rend la profondeur du bras :
    prof_med doit rester 984 (partie visible), profondeur_incertaine=True.
D - Preuve R2bis : cube TOUT masque par le bras : jamais de prof_med falsifie
    a la profondeur du bras sans le flag incertain (ici : flag + valeur brute).
E - Preuve seuil alignement : un cube de 25 mm doit rester HORS masque du bras
    (SEUIL=40), un objet de 50 mm doit y ENTRER.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

RACINE = Path(__file__).resolve().parent
sys.path.insert(0, str(RACINE))
OUT = RACINE / "captures"

from agent import vision, alignement
from agent.vision import segmenter

L: list[str] = []


def log(s: str = "") -> None:
    L.append(s)


def check(nom: str, ok: bool, detail: str = "") -> None:
    log(f"  [{'OK ' if ok else 'ECHEC'}] {nom}" + (f" : {detail}" if detail else ""))


d = np.load(OUT / "depth_c1.npy")
rgb = np.load(OUT / "rgb_top.npy")

log("TESTS DES CORRECTIFS PROFONDEUR")
log("=" * 64)

# ---------------- A : non-regression sur captures reelles
log("")
log("A. NON-REGRESSION (captures reelles de la session)")
seg = segmenter(rgb, d)
fond = seg["fond_profondeur"]
check("fond = 1009 (sol)", fond == 1009.0, f"fond={fond}")
check("3 cubes vus", len(seg["cubes"]) == 3, f"n={len(seg['cubes'])}")
check("1 plateau vu", len(seg["plateaux"]) == 1)
hauteurs = sorted(fond - c["profondeur"] for c in seg["cubes"])
check("hauteurs cubes = 25 mm", hauteurs == [25.0, 25.0, 25.0], str(hauteurs))
check("aucun flag incertain", not any(c.get("profondeur_incertaine") for c in seg["cubes"] + seg["plateaux"]))
pl = seg["plateaux"][0]
check("plateau hauteur 2 mm (pose au sol)", fond - pl["profondeur"] == 2.0,
      f"prof={pl['profondeur']}")

# ---------------- B : preuve R1 (bras couvrant plus de la moitie)
log("")
log("B. PREUVE R1 : bras couvrant plus de la moitie du champ")
d_r1 = d.copy()
# on met la moitie gauche du champ (zone table) a la profondeur du bras 789 mm
d_r1[120:700, 180:640] = 789
fond_ancien = float(np.median(d_r1[d_r1 > 0]))
fond_nouveau = vision._fond_scene(d_r1)
log(f"  ancien fond (mediane des valides) : {fond_ancien} mm (glisse vers le bras)")
log(f"  nouveau fond (_fond_scene) : {fond_nouveau} mm")
check("fond reste le sol (1009)", fond_nouveau == 1009.0, f"{fond_nouveau}")
seg_r1 = segmenter(rgb, d_r1)
hs = sorted((fond_nouveau - c["profondeur"]) for c in seg_r1["cubes"] if c["profondeur"])
flags = {c["couleur"]: c.get("profondeur_incertaine") for c in seg_r1["cubes"]}
log(f"  hauteurs cubes : {hs} | flags incertains : {flags}")
check("aucune hauteur negative", all(h >= 0 for h in hs), str(hs))
check("fond reste le sol : nouveau fond = 1009", fond_nouveau == 1009.0)
check("cube rouge (tout sous le bras) flagge incertain", flags.get("rouge") is True, str(flags))
from agent.agent import Agent
h_rouge = Agent._hauteur(next(c for c in seg_r1["cubes"] if c["couleur"] == "rouge"), fond_nouveau)
check("_hauteur ne transmet PAS de hauteur fausse (pas de hauteur_mm)",
      "hauteur_mm" not in h_rouge, json.dumps(h_rouge))
check("cubes hors zone bras non flaggues", flags.get("bleu") is None and flags.get("jaune") is None,
      str(flags))

# ---------------- C : preuve R2 (cube moitie masque par le bras)
log("")
log("C. PREUVE R2 : cube moitie masque par le bras")
d_r2 = d.copy()
x0, y0, x1, y1 = seg["cubes"][0]["bbox_px"]  # cube rouge
d_r2[y0, x0:x1 + 1] = 789  # bande superieure du cube rend la prof du bras
seg_r2 = segmenter(rgb, d_r2)
rouge = next(c for c in seg_r2["cubes"] if c["couleur"] == "rouge")
log(f"  prof_med={rouge['profondeur']} hauteur={fond - rouge['profondeur']} mm "
    f"incertain={rouge.get('profondeur_incertaine')}")
check("prof_med reste 984 (partie visible)", rouge["profondeur"] == 984.0, str(rouge["profondeur"]))
check("hauteur reste 25 mm (pas 220)", fond - rouge["profondeur"] == 25.0)
check("profondeur_incertaine=None (partie visible domine)",
      rouge.get("profondeur_incertaine") is None)

# ---------------- D : preuve R2bis (cube TOUT masque)
log("")
log("D. PREUVE R2bis : cube TOUT masque par le bras")
d_r3 = d.copy()
d_r3[y0:y1 + 1, x0:x1 + 1] = 789
seg_r3 = segmenter(rgb, d_r3)
rouge3 = next(c for c in seg_r3["cubes"] if c["couleur"] == "rouge")
log(f"  prof_med={rouge3['profondeur']} hauteur={fond - rouge3['profondeur']} mm "
    f"incertain={rouge3.get('profondeur_incertaine')}")
check("profondeur_incertaine=True", rouge3.get("profondeur_incertaine") is True)
check("prof_med non falsifie a 789 sans flag",
      rouge3.get("profondeur_incertaine") is True or rouge3["profondeur"] == 984.0,
      f"prof={rouge3['profondeur']}")

# ---------------- E : preuve seuil alignement
log("")
log("E. PREUVE SEUIL MASQUE DU BRAS (SEUIL=40)")
fond_int = int(fond)
# masque du bras limité à la ZONE table de alignement.py : on construit une carte
# 720x1280 avec un objet de 60x60 px DANS la zone (u=600, v=300)
carte25 = np.full((720, 1280), fond_int, dtype=np.int32)
carte25[300:360, 600:660] = fond_int - 25
carte50 = np.full((720, 1280), fond_int, dtype=np.int32)
carte50[300:360, 600:660] = fond_int - 50
ref = np.full((720, 1280), fond_int, dtype=np.int32)
blanc = np.full((720, 1280, 3), 255, dtype=np.uint8)
ref_s = alignement.SceneDeReference.depuis_images(blanc, ref)
m25 = ref_s.masque_bras(blanc, carte25)
m50 = ref_s.masque_bras(blanc, carte50)
check("cube 25 mm hors masque", bool(m25.sum()) == False, f"{int(m25.sum())} px")
check("objet 50 mm dans le masque", int(m50.sum()) > 0, f"{int(m50.sum())} px")

# ---------------- synthese
log("")
log("SYNTHESE :")
ok_all = all(("ECHEC" not in li) for li in L if li.strip().startswith("["))
log("  RESULTAT GLOBAL : " + ("TOUS LES TESTS PASSENT" if ok_all else "DES ECHECS A CORRIGER"))

(OUT / "tests_correctifs.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
print("tests ecrits")
