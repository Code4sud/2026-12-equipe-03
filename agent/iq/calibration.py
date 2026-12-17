"""Calibration caméra du dessus : pixel (u, v) -> mètres (x, y) à hauteur de saisie.

Principe, sans rien écrire en dur :
1. on gare le bras et on photographie la scène (référence de profondeur) ;
2. on présente la pince sur une grille de positions CONNUES, à la hauteur
   où l'on saisit ;
3. la soustraction des cartes de profondeur ne laisse que le bras, dont le
   point le plus éloigné de l'embase est la pointe de la pince ;
4. on ajuste une homographie pixel -> (x, y), vérifiée sur des points qui
   n'ont pas servi à l'ajuster.

Le modèle mesuré est relu dans agent/iq/calibration.json.
Lancement : python -m agent.iq.calibration  (touche au simulateur).
"""

from __future__ import annotations

import json
import os
import time

import numpy as np

FICHIER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calibration.json")

POSE_REPOS = (0.106, 0.0, 0.238)
Z_CALIB = 0.10                 # hauteur de saisie : la parallaxe y est celle du travail
SEUIL_PROFONDEUR = 40          # un pixel du bras est nettement plus près que la table

# Zones à ignorer : bordures parasite et structures fixes hors table
BORD_GAUCHE, BORD_DROITE, BORD_HAUT, BORD_BAS = 180, 1100, 120, 600

# Grille de mesure : positions vérifiées atteignables sur la sandbox
GRILLE = [
    (0.16, 0.00), (0.16, 0.12), (0.16, -0.12),
    (0.21, 0.00), (0.21, 0.14), (0.21, -0.14),
    (0.26, 0.00), (0.26, 0.12), (0.26, -0.12),
    (0.30, 0.00), (0.28, 0.06), (0.28, -0.06),
]
GRILLE_TEST = [(0.18, 0.06), (0.24, -0.08), (0.29, 0.04)]


def _masque_bras(reference: np.ndarray, profondeur: np.ndarray) -> np.ndarray:
    """Pixels où le bras est apparu devant la scène de référence."""
    ref = reference.astype(int)
    d = profondeur.astype(int)
    m = (d > 0) & (ref > 0) & (d < ref - SEUIL_PROFONDEUR)
    m[:, :BORD_GAUCHE] = False
    m[:, BORD_DROITE:] = False
    m[:BORD_HAUT, :] = False
    m[BORD_BAS:, :] = False
    return m


def _ajuster_homographie(points) -> np.ndarray:
    """Homographie (u, v, 1) -> (x, y, w) par moindres carrés (DLT)."""
    A = []
    for x, y, u, v in points:
        A.append([u, v, 1, 0, 0, 0, -x * u, -x * v, -x])
        A.append([0, 0, 0, u, v, 1, -y * u, -y * v, -y])
    _, _, Vt = np.linalg.svd(np.array(A, dtype=float))
    H = Vt[-1].reshape(3, 3)
    return H / H[2, 2]


def _pointe_pince(reference, profondeur):
    m = _masque_bras(reference, profondeur)
    ys, xs = np.nonzero(m)
    if len(xs) < 100:
        return None
    # pointe = pixel le plus éloigné de l'embase du bras (en bas de l'image)
    d2 = np.hypot(xs - 640.0, ys - 719.0)
    loin = d2 >= d2.max() - 6
    return float(xs[loin].mean()), float(ys[loin].mean())


def mesurer(sandbox, z: float = Z_CALIB) -> dict:
    """Mesure la grille, ajuste puis VÉRIFIE l'homographie sur points réservés."""
    sandbox.move_pose(*POSE_REPOS)
    time.sleep(0.7)
    reference = sandbox.top_depth()[1]

    points = []
    for x, y in GRILLE:
        r = sandbox.move_pose(x, y, z)
        if not r.get("success"):
            continue
        time.sleep(0.35)
        uv = _pointe_pince(reference, sandbox.top_depth()[1])
        if uv:
            points.append((x, y, uv[0], uv[1]))

    if len(points) < 5:
        raise RuntimeError("calibration impossible : trop peu de poses mesurées")

    H = _ajuster_homographie(points)

    # Validation : positions jamais utilisées pour l'ajustement
    sandbox.move_pose(*POSE_REPOS)
    time.sleep(0.6)
    erreurs = []
    for x, y in GRILLE_TEST:
        r = sandbox.move_pose(x, y, z)
        if not r.get("success"):
            continue
        time.sleep(0.35)
        uv = _pointe_pince(reference, sandbox.top_depth()[1])
        if not uv:
            continue
        px, py = appliquer_h(H, *uv)
        erreurs.append(float(np.hypot(px - x, py - y)))

    residus = [float(np.hypot(*np.subtract(appliquer_h(H, u, v), (x, y))))
               for x, y, u, v in points]

    modele = {
        "H": H.tolist(),
        "z_calib": z,
        "erreur_ajustement_m": float(np.mean(residus)) if residus else None,
        "erreur_validation_m": float(np.mean(erreurs)) if erreurs else None,
        "points": [{"x": x, "y": y, "u": u, "v": v} for x, y, u, v in points],
        "validation": [{"x": x, "y": y, "erreur_m": e} for (x, y), e in zip(GRILLE_TEST, erreurs)],
    }
    with open(FICHIER, "w", encoding="utf-8") as f:
        json.dump(modele, f, indent=2)
    return modele


def appliquer_h(H, u: float, v: float) -> tuple[float, float]:
    p = np.array(H, dtype=float) @ np.array([u, v, 1.0])
    return float(p[0] / p[2]), float(p[1] / p[2])


def charger() -> dict:
    if not os.path.exists(FICHIER):
        raise RuntimeError("calibration absente : lance `python -m agent.iq.calibration` une fois")
    with open(FICHIER, encoding="utf-8") as f:
        return json.load(f)


def pixel_vers_base(modele: dict, u: float, v: float) -> tuple[float, float]:
    return appliquer_h(modele["H"], u, v)


def base_vers_pixel(modele: dict, x: float, y: float) -> tuple[float, float]:
    return appliquer_h(np.linalg.inv(np.array(modele["H"], dtype=float)), x, y)


if __name__ == "__main__":
    from agent.iq.client import Sandbox

    sandbox = Sandbox()
    m = mesurer(sandbox)
    sandbox.move_pose(*POSE_REPOS)
    for p in m["points"]:
        print("  x=%.2f y=%+.2f  ->  u=%6.1f v=%6.1f" % (p["x"], p["y"], p["u"], p["v"]))
    print("résidus d'ajustement  : %.1f mm" % (m["erreur_ajustement_m"] * 1000))
    if m["erreur_validation_m"]:
        print("validation (vus neuf) : %.1f mm" % (m["erreur_validation_m"] * 1000))
        for v in m["validation"]:
            print("   x=%.2f y=%+.2f -> %.1f mm" % (v["x"], v["y"], v["erreur_m"] * 1000))
