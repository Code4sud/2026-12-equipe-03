"""Calibration camera du dessus : pixel (u, v) -> metres (x, y) a hauteur de saisie.

Principe, sans rien ecrire en dur :
1. on gare le bras et on photographie la scene (reference de profondeur) ;
2. on presente la pince sur une grille de positions CONNUES, a la hauteur ou
   l'on saisit ;
3. la soustraction des cartes de profondeur ne laisse que le bras, dont le
   point le plus eloigne de l'embase est la pointe de la pince ;
4. on ajuste une homographie pixel -> (x, y), et on la verifie sur des points
   qui n'ont pas servi a l'ajuster.

Le modele mesure est relu dans agent/calibration.json.
"""

from __future__ import annotations

import json
import os
import time

import numpy as np

FICHIER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calibration.json")

POSE_REPOS = (0.106, 0.0, 0.238)
Z_CALIB = 0.10                 # hauteur de saisie : la parallaxe y est celle du travail
SEUIL_PROFONDEUR = 40          # un pixel du bras est nettement plus pres que la table

# Zones a ignorer : bordures parasitees et structures fixes hors table
BORD_GAUCHE, BORD_DROITE, BORD_HAUT, BORD_BAS = 180, 1100, 120, 600

# Grille de mesure : des points verifies atteignables sur la sandbox
GRILLE = [
    (0.16, 0.00), (0.16, 0.12), (0.16, -0.12),
    (0.21, 0.00), (0.21, 0.14), (0.21, -0.14),
    (0.26, 0.00), (0.26, 0.12), (0.26, -0.12),
    (0.30, 0.00), (0.28, 0.06), (0.28, -0.06),
]
GRILLE_TEST = [(0.18, 0.06), (0.24, -0.08), (0.29, 0.04)]


def _masque_bras(reference: np.ndarray, profondeur: np.ndarray) -> np.ndarray:
    """Pixels ou le bras est apparu devant la scene de reference."""
    ref = reference.astype(int)
    d = profondeur.astype(int)
    m = (d > 0) & (ref > 0) & (d < ref - SEUIL_PROFONDEUR)
    m[:, :BORD_GAUCHE] = False
    m[:, BORD_DROITE:] = False
    m[:BORD_HAUT, :] = False
    m[BORD_BAS:, :] = False
    return m


def _ajuster_homographie(points) -> np.ndarray:
    """Homographie (u, v, 1) -> (x, y, w) par moindres carres sur les Droits directs."""
    A = []
    for x, y, u, v in points:
        A.append([u, v, 1, 0, 0, 0, -x * u, -x * v, -x])
        A.append([0, 0, 0, u, v, 1, -y * u, -y * v, -y])
    _, _, Vt = np.linalg.svd(np.array(A, dtype=float))
    H = Vt[-1].reshape(3, 3)
    return H / H[2, 2]


def mesurer(sandbox, z: float = Z_CALIB) -> dict:
    """Mesure la grille, ajuste puis VERIFIE l'homographie sur des points reserves."""
    sandbox.move_pose(*POSE_REPOS)
    time.sleep(0.7)
    reference = sandbox.top_depth()

    points = []
    for x, y in GRILLE:
        r = sandbox.move_pose(x, y, z)
        if not r.get("success"):
            continue
        time.sleep(0.35)
        m = _masque_bras(reference, sandbox.top_depth())
        ys, xs = np.nonzero(m)
        if len(xs) < 100:
            continue
        # pointe = pixel le plus eloigne de l'embase du bras (en bas de l'image)
        d2 = np.hypot(xs - 640.0, ys - 719.0)
        loin = d2 >= d2.max() - 6
        points.append((x, y, float(xs[loin].mean()), float(ys[loin].mean())))

    if len(points) < 5:
        raise RuntimeError("calibration impossible : trop peu de poses mesurees")

    H = _ajuster_homographie(points)

    # Validation : des positions jamais utilisees pour l'ajustement
    sandbox.move_pose(*POSE_REPOS)
    time.sleep(0.6)
    erreurs = []
    for x, y in GRILLE_TEST:
        r = sandbox.move_pose(x, y, z)
        if not r.get("success"):
            continue
        time.sleep(0.35)
        m = _masque_bras(reference, sandbox.top_depth())
        ys, xs = np.nonzero(m)
        if len(xs) < 100:
            continue
        d2 = np.hypot(xs - 640.0, ys - 719.0)
        loin = d2 >= d2.max() - 6
        u, v = float(xs[loin].mean()), float(ys[loin].mean())
        px, py = appliquer_h(H, u, v)
        erreurs.append(float(np.hypot(px - x, py - y)))

    residus = []
    for x, y, u, v in points:
        px, py = appliquer_h(H, u, v)
        residus.append(float(np.hypot(px - x, py - y)))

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
        raise RuntimeError("calibration absente : lance `python -m agent.calibration` une fois")
    with open(FICHIER, encoding="utf-8") as f:
        return json.load(f)


def pixel_vers_base(modele: dict, u: float, v: float) -> tuple[float, float]:
    return appliquer_h(modele["H"], u, v)


def base_vers_pixel(modele: dict, x: float, y: float) -> tuple[float, float]:
    return appliquer_h(np.linalg.inv(np.array(modele["H"], dtype=float)), x, y)


if __name__ == "__main__":
    import sys

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from agent.sandbox import Sandbox

    sandbox = Sandbox()
    m = mesurer(sandbox)
    sandbox.move_pose(*POSE_REPOS)
    for p in m["points"]:
        print("  x=%.2f y=%+.2f  ->  u=%6.1f v=%6.1f" % (p["x"], p["y"], p["u"], p["v"]))
    print("residus d'ajustement  : %.1f mm" % (m["erreur_ajustement_m"] * 1000))
    if m["erreur_validation_m"]:
        print("validation (vus neuf) : %.1f mm" % (m["erreur_validation_m"] * 1000))
        for v in m["validation"]:
            print("   x=%.2f y=%+.2f -> %.1f mm" % (v["x"], v["y"], v["erreur_m"] * 1000))
