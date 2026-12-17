"""Perception unique de la scène PAIPER : vue du dessus -> objets en mètres.

Entrée : RGB top (1280x720) + carte de profondeur 16 bits de la sandbox.
Sortie : table d'objets {id, kind cube|tray, color, size, x, y} prete a
etre envoyée a l'agent Oreus, plus une image annotée pour revue humaine.

Pur numpy + scipy, pas de dépendance OpenCV. Aucune position écrite en dur :
tout sort de l'image et de la calibration pixel -> mètres (calibration.py).
"""
from __future__ import annotations

import json
import os

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")

# Seuils de la vue du dessus (1280x720)
SOL_COULEUR = 0.25        # saturation minimale d'un pixel coloré (HSV)
AIRE_CUBE_MIN = 120       # pixels
AIRE_CUBE_MAX = 2500
AIRE_PLATEAU_MIN = 2500   # un plateau est grand
ECART_SOL_MM = 8          # un cube dépasse du sol en profondeur

# Seuil "grand/petit" relatif : comparé à la médiane des aires des cubes.
RATIO_GRAND = 1.15
RATIO_PETIT = 0.85

# ---- lecture fiable de la carte de profondeur (mm) ----
# La carte de profondeur d'une caméra du dessus est souvent fausse (pixels
# manquants, réflexions sur les bords, profondeur qui dérave). Avant de
# descendre le bras, on lit ici ET on recoupe : fenêtre de voisinage,
# bornes physiques, dispersion faible, et deux images indépendantes
# identiques. Tout écart -> lecture rejetée (None).
PROF_MIN_MM = 150.0          # plan de travail attendu entre 150 et 2500 mm,
PROF_MAX_MM = 2500.0         # bornes physiques de la caméra du dessus
PROF_FENETRE = 9             # fenêtre de lecture (px)
PROF_VALIDES_MIN = 30        # pixels valides minimum pour accepter une lecture
PROF_MAD_RATIO_MAX = 0.06    # dispersion relative (MAD/médiane) : au-delà, rejet
PROF_TOL_CONFORME_MM = 12.0  # deux images indépendantes doivent coïncider à 12 mm
PROF_TOL_PLAN_MM = 25.0      # plan local : les lectures autour de la cible doivent
                             # rester concordantes entre elles


def profondeur_fiable(profondeur, u: float, v: float, fenetre: int = PROF_FENETRE):
    """Lecture LOCALE de la carte de profondeur (mm) en (u, v), ou None.

    Trois contrôles, tous obligatoires : assez de pixels valides autour de la
    cible, médiane dans les bornes physiques, dispersion (MAD / médiane) faible.
    Une valeur douteuse rend None au lieu d'entraîner une descente en l'air.
    """
    h, w = profondeur.shape[:2]
    u0, v0 = int(round(u)), int(round(v))
    if not (0 <= u0 < w and 0 <= v0 < h):
        return None
    f = max(1, fenetre // 2)
    zone = profondeur[max(0, v0 - f):min(h, v0 + f + 1),
                      max(0, u0 - f):min(w, u0 + f + 1)].astype(float)
    valides = zone[zone > 0]
    if valides.size < PROF_VALIDES_MIN:
        return None
    med = float(np.median(valides))
    if not (PROF_MIN_MM <= med <= PROF_MAX_MM):
        return None
    mad = float(np.median(np.abs(valides - med)))
    if med and mad / med > PROF_MAD_RATIO_MAX:
        return None
    return med


def profondeur_confirmee(profondeur_a, profondeur_b, u: float, v: float,
                         fenetre: int = PROF_FENETRE,
                         tol_mm: float = PROF_TOL_CONFORME_MM):
    """DOUBLE contrôle : deux images de profondeur indépendantes doivent
    coïncider à tol_mm près, sinon la lecture est rejetée (None)."""
    a = profondeur_fiable(profondeur_a, u, v, fenetre)
    b = profondeur_fiable(profondeur_b, u, v, fenetre)
    if a is None or b is None:
        return None
    if abs(a - b) > tol_mm:
        return None
    return (a + b) / 2.0


def plan_local(profondeur_a, profondeur_b, u: float, v: float, rayon: int = 80):
    """Profondeur du plan de travail LOCAL autour de l'objet (u, v), ou None.

    Quatre lectures confirmées autour de la cible ; si elles divergent (objets
    voisins, bord de table), on ne tranche pas -> None.
    """
    lectures = []
    for du, dv in ((rayon, rayon), (-rayon, rayon), (rayon, -rayon), (-rayon, -rayon)):
        p = profondeur_confirmee(profondeur_a, profondeur_b, u + du, v + dv, fenetre=11)
        if p is not None:
            lectures.append(p)
    if len(lectures) < 2:
        return None
    if max(lectures) - min(lectures) > PROF_TOL_PLAN_MM:
        return None
    return float(np.median(lectures))

# Familles de teinte (0-1) pour ne pas fusionner deux objets de couleurs
# différentes qui se touchent.
FAMILLES = {
    "rouge": lambda h: (h < 0.05) | (h >= 0.94),
    "orange": lambda h: (h >= 0.05) & (h < 0.11),
    "jaune": lambda h: (h >= 0.11) & (h < 0.20),
    "vert": lambda h: (h >= 0.20) & (h < 0.45),
    "cyan": lambda h: (h >= 0.45) & (h < 0.55),
    "bleu": lambda h: (h >= 0.55) & (h < 0.74),
    "violet": lambda h: (h >= 0.74) & (h < 0.94),
}


def rgb_to_hsv01(rgb: np.ndarray):
    """RGB uint8 -> (teinte 0-1, saturation 0-1, valeur 0-1) vectorisé."""
    r, g, b = [rgb[..., i].astype(np.float32) / 255.0 for i in range(3)]
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    delta = mx - mn
    teinte = np.zeros_like(mx)
    mask = delta > 1e-6
    idx = mask & (mx == r)
    teinte[idx] = ((g[idx] - b[idx]) / delta[idx]) % 6
    idx = mask & (mx == g) & (mx != r)
    teinte[idx] = (b[idx] - r[idx]) / delta[idx] + 2
    idx = mask & (mx == b) & (mx != r) & (mx != g)
    teinte[idx] = (r[idx] - g[idx]) / delta[idx] + 4
    teinte = teinte / 6.0
    sat = np.divide(delta, mx, out=np.zeros_like(mx), where=mx > 1e-6)
    return teinte, sat, mx


def nom_couleur(rgb_moyen) -> str:
    """Nomme une couleur à partir de son RGB moyen (rouge, bleu, jaune...)."""
    import colorsys
    r, g, b = [float(c) / 255.0 for c in rgb_moyen]
    h, s, _ = colorsys.rgb_to_hsv(r, g, b)
    deg = h * 360
    if s < 0.12:
        return "gris"
    if deg < 15 or deg >= 345:
        return "rouge"
    if deg < 45:
        return "orange"
    if deg < 70:
        return "jaune"
    if deg < 160:
        return "vert"
    if deg < 200:
        return "cyan"
    if deg < 255:
        return "bleu"
    if deg < 290:
        return "violet"
    return "rose"


def detecter(rgb: np.ndarray, profondeur: np.ndarray | None = None) -> dict:
    """Repère les objets colorés de la scène.

    Retourne {"cubes": [...], "plateaux": [...]}, chaque objet avec son
    centre en pixels, sa bbox, son aire et sa couleur.
    """
    teinte, sat, _ = rgb_to_hsv01(rgb)
    colore = sat > SOL_COULEUR

    cubes, plateaux = [], []
    fond_prof = None
    if profondeur is not None:
        valides = profondeur[profondeur > 0]
        if valides.size:
            fond_prof = float(np.median(valides))

    for masque_famille in FAMILLES.values():
        masque = colore & masque_famille(teinte)
        if not masque.any():
            continue
        labels, n = ndimage.label(masque)
        for i in range(1, n + 1):
            region = labels == i
            aire = int(region.sum())
            if aire < AIRE_CUBE_MIN:
                continue
            ys, xs = np.nonzero(region)
            rgb_moyen = rgb[ys, xs].mean(axis=0)
            prof_med = float(np.median(profondeur[region])) if profondeur is not None else None
            surleve = (
                profondeur is not None and fond_prof is not None
                and prof_med is not None and prof_med < fond_prof - ECART_SOL_MM
            )
            est_plateau = aire >= AIRE_PLATEAU_MIN or (not surleve and aire > AIRE_CUBE_MAX)
            objet = {
                "couleur": nom_couleur(rgb_moyen),
                "rgb": [int(c) for c in rgb_moyen],
                "pixel": {"u": float(xs.mean()), "v": float(ys.mean())},
                "bbox_px": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
                "aire_px": aire,
                "profondeur": prof_med,
            }
            (plateaux if est_plateau else cubes).append(objet)

    cubes.sort(key=lambda o: o["pixel"]["u"])
    plateaux.sort(key=lambda o: o["pixel"]["u"])
    return {"cubes": cubes, "plateaux": plateaux, "fond_profondeur": fond_prof}


def scene_table(rgb: np.ndarray, profondeur: np.ndarray, calibration: dict | None) -> list[dict]:
    """Objets détectés convertis en table pour l'agent Oreus.

    Chaque objet : {id, kind cube|tray, color, size small|large|None,
    x, y (mètres si calibration fournie, sinon pixels), aire_px}.
    Les ids sont C1..Cn (cubes) et P1..Pn (plateaux), triés gauche -> droite.
    """
    from agent.iq import calibration as calib

    brutes = detecter(rgb, profondeur)
    aires = sorted(o["aire_px"] for o in brutes["cubes"])
    mediane = aires[len(aires) // 2] if aires else 0.0

    def to_xy(o):
        u, v = o["pixel"]["u"], o["pixel"]["v"]
        if calibration is not None:
            x, y = calib.pixel_vers_base(calibration, u, v)
            return round(x, 3), round(y, 3)
        return round(u, 1), round(v, 1)

    objets = []
    for i, o in enumerate(brutes["cubes"], 1):
        x, y = to_xy(o)
        taille = ("grand" if o["aire_px"] > mediane * RATIO_GRAND
                  else "petit" if o["aire_px"] < mediane * RATIO_PETIT else "moyen")
        objets.append({"id": f"C{i}", "kind": "cube", "color": o["couleur"],
                       "size": taille, "x": x, "y": y, "aire_px": o["aire_px"],
                       "pixel": (round(o["pixel"]["u"], 1), round(o["pixel"]["v"], 1)),
                       "rgb": o.get("rgb")})
    for i, o in enumerate(brutes["plateaux"], 1):
        x, y = to_xy(o)
        objets.append({"id": f"P{i}", "kind": "tray", "color": o["couleur"],
                       "size": None, "x": x, "y": y, "aire_px": o["aire_px"],
                       "pixel": (round(o["pixel"]["u"], 1), round(o["pixel"]["v"], 1)),
                       "rgb": o.get("rgb")})
    return objets


def pixel_objet_proche(rgb: np.ndarray, couleur_rgb, u0: float, v0: float, fenetre: int = 70):
    """Pixel du plus gros groupe de pixels de la couleur donnee, dans une fenetre.

    Mesure LOCALE : elle ne depend que des pixels voisins, donc elle annule
    l'erreur globale de la calibration quand on la compare a la pince, mesuree
    de la meme facon au meme endroit.
    """
    h, w = rgb.shape[:2]
    u_lo, u_hi = max(0, int(u0) - fenetre), min(w, int(u0) + fenetre)
    v_lo, v_hi = max(0, int(v0) - fenetre), min(h, int(v0) + fenetre)
    zone = rgb[v_lo:v_hi, u_lo:u_hi].astype(int)
    distance = np.abs(zone - np.array(couleur_rgb, dtype=int)).sum(axis=2)
    m = distance < 110
    if m.sum() < 25:
        return None
    labels, n = ndimage.label(m)
    if n == 0:
        return None
    tailles = ndimage.sum(m, labels, range(1, n + 1))
    plus_gros = int(np.argmax(tailles)) + 1
    ys, xs = np.nonzero(labels == plus_gros)
    return float(xs.mean() + u_lo), float(ys.mean() + v_lo)


def annotate(rgb: np.ndarray, objets: list[dict], brutes: dict) -> Image.Image:
    """Image annotée (bbox + label) pour revue humaine rapide."""
    im = Image.fromarray(rgb).convert("RGB")
    d = ImageDraw.Draw(im)
    by_id = {o.get("id"): o for o in objets}
    for o in brutes["cubes"] + brutes["plateaux"]:
        x0, y0, x1, y1 = o["bbox_px"]
        d.rectangle([x0, y0, x1, y1], outline=(255, 255, 255), width=3)
        label = f"{o['couleur']} {o['aire_px']}px"
        ty = y0 - 16 if y0 > 20 else y1 + 4
        d.text((x0 + 2, ty), label, fill=(255, 255, 0))
    return im


def parse_scene(rgb, profondeur, out_dir: str = None, calibration: dict | None = None):
    """Détecte, annote, écrit out/scene.json, retourne la table d'objets."""
    out_dir = out_dir or OUT_DIR
    os.makedirs(out_dir, exist_ok=True)
    if isinstance(rgb, str):
        rgb = np.array(Image.open(rgb).convert("RGB"))
    if isinstance(profondeur, str):
        profondeur = np.array(Image.open(profondeur))
    brutes = detecter(rgb, profondeur)
    objets = scene_table(rgb, profondeur, calibration)
    annotate(rgb, objets, brutes).save(os.path.join(out_dir, "scene_annotated.png"))
    with open(os.path.join(out_dir, "scene.json"), "w", encoding="utf-8") as f:
        json.dump({"image_size": [int(rgb.shape[1]), int(rgb.shape[0])],
                   "objects": objets}, f, indent=2, ensure_ascii=False)
    return objets


if __name__ == "__main__":
    import sys
    rgb_path = sys.argv[1] if len(sys.argv) > 1 else "agent/iq/samples/top_rgb.png"
    depth_path = sys.argv[2] if len(sys.argv) > 2 else "agent/iq/samples/top_depth.bin"
    objs = parse_scene(rgb_path, depth_path)
    print(f"{len(objs)} objets:")
    for o in objs:
        print(f"  {o['id']:3} {o['kind']:5} {o['color']:7} size={o['size']} "
              f"x={o['x']} y={o['y']} aire={o['aire_px']}px")
