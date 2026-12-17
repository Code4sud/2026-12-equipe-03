"""Vision de la scène : le VLM InternVL3 regarde les 3 caméras et repère les objets.

L'observation n'est plus une segmentation couleur/heuristique : les trois vues
de la sandbox (dessus RGB, dessus profondeur, pince) sont montrées à InternVL3
(via agent/vlm.py) qui décrit cubes, plateaux et obstacles.

La FIABILITÉ mesurée reste locale : les rectangles annoncés par le modèle
donnent les pixels, et les mesures métriques (mètres, profondeur, hauteur,
couleur moyenne) sont recalculées ICI par :
  - l'homographie de calibration pixel -> (x, y) en mètres (calibration.py) ;
  - la carte de profondeur de la caméra du dessus (mesure médiane dans le
    rectangle) ;
  - la couleur moyenne des pixels du rectangle (redirectToRoute si le modèle
    ne nomme pas la couleur).
Coordonnées inventées ou trous dans la carte de profondeur : on renvoie une
plage inconnue/explicite, jamais une valeur fabriquée.
"""

from __future__ import annotations

import colorsys

import numpy as np

from agent.calibration import pixel_vers_base
from agent.vlm import VLM


# ---------- utilitaires locaux (mesures) ----------


def _hsv(rgb: np.ndarray):
    """Retourne (teinte 0-1, saturation 0-1, valeur 0-1) par pixel."""
    r, g, b = [rgb[..., i].astype(np.float32) / 255.0 for i in range(3)]
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    delta = mx - mn
    teinte = np.zeros_like(mx)
    mask = delta > 1e-6
    idx = mask & (mx == r)
    teinte[idx] = ((g[idx] - b[idx]) / delta[idx]) % 6
    idx = mask & (mx == g)
    teinte[idx] = (b[idx] - r[idx]) / delta[idx] + 2
    idx = mask & (mx == b) & (mx != r) & (mx != g)
    teinte[idx] = (r[idx] - g[idx]) / delta[idx] + 4
    teinte = teinte / 6.0
    sat = np.divide(delta, mx, out=np.zeros_like(mx), where=mx > 1e-6)
    return teinte, sat, mx


def nom_couleur(rgb_moyen) -> str:
    """Nomme une couleur à partir de son RGB moyen (rouge, bleu, jaune, vert...)."""
    r, g, b = [float(c) / 255.0 for c in rgb_moyen]
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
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


def _normaliser_rect(rect, w: int, h: int) -> tuple[int, int, int, int] | None:
    """Rect annoncé par le modèle -> (u0, v0, u1, v1) borné à l'image, ou None."""
    if not isinstance(rect, (list, tuple)) or len(rect) != 4:
        return None
    try:
        u0, v0, u1, v1 = (int(round(float(t))) for t in rect)
    except (TypeError, ValueError):
        return None
    u0, u1 = sorted((u0, u1))
    v0, v1 = sorted((v0, v1))
    u0 = max(0, min(u0, w - 1))
    u1 = max(0, min(u1, w - 1))
    v0 = max(0, min(v0, h - 1))
    v1 = max(0, min(v1, h - 1))
    return (u0, v0, u1, v1)


def _centre(rect: tuple, largeur_image: int) -> tuple[int, int]:
    u0, v0, u1, v1 = rect
    return (u0 + u1) // 2, (v0 + v1) // 2


def _profondeur_zone(profondeur: np.ndarray | None, rect: tuple) -> float | None:
    """Profondeur médiane (mm) dans le rectangle, hors pixels hors-scène (0)."""
    if profondeur is None:
        return None
    u0, v0, u1, v1 = rect
    zone = profondeur[v0:v1 + 1, u0:u1 + 1]
    if zone.size == 0:
        return None
    valides = zone[zone > 0]
    if not valides.size:
        return None
    return float(np.median(valides))


def _couleur_moyenne(rgb: np.ndarray, rect: tuple) -> list[int]:
    u0, v0, u1, v1 = rect
    zone = rgb[v0:v1 + 1, u0:u1 + 1]
    if zone.size == 0:
        return [0, 0, 0]
    return [int(c) for c in zone.reshape(-1, zone.shape[-1]).mean(axis=0)[:3]]


def _hauteur_mm(prof: float | None, fond: float | None) -> float | None:
    """Hauteur au-dessus du tapis, mesurée (jamais déduite du texte du modèle)."""
    if prof is None or fond is None:
        return None
    return round(float(fond) - float(prof), 1)


# ---------- observation par le VLM ----------


def observer(
    vlm: VLM,
    top_rgb: np.ndarray,
    top_depth: np.ndarray,
    gripper_rgb: np.ndarray | None = None,
    cal: dict | None = None,
) -> dict:
    """Analyse la scène via InternVL3 sur les 3 caméras.

    Rend {"cubes": [...], "plateaux": [...], "obstacles": [...],
          "fond_profondeur": mm|None, "incertitudes": [...]} ; chaque objet
    porte id, couleur, taille, x, y en mètres (calibration), pixel, bbox_px,
    profondeur, hauteur_mm, rgb, état/mask/report du modèle.
    """
    if cal is None:
        raise RuntimeError("Calibration absente : lance `python -m agent.calibration` une fois.")
    if gripper_rgb is None:
        gripper_rgb = np.zeros_like(top_rgb)

    analyse = vlm.observer(top_rgb, top_depth, gripper_rgb)
    h_img, w_img = top_rgb.shape[:2]

    # Les rectangles du VLM sont exprimés dans l'image réduite envoyée : on les
    # ramène à la résolution d'origine de la caméra du dessus (seul espace où la
    # calibration pixel -> mètres est valide).
    echelles = (analyse.get("_echelles") or {}).get("top_rgb")
    scale_u = scale_v = 1.0
    if echelles and len(echelles) == 4:
        w0, h0, w1, h1 = echelles
        if w1 and h1:
            scale_u = float(w0) / float(w1)
            scale_v = float(h0) / float(h1)

    fond = None
    if top_depth is not None:
        valides = top_depth[top_depth > 0]
        if valides.size:
            fond = float(np.median(valides))

    familles = (("cubes", "C", "cube"), ("plateaux", "P", "plateau"), ("obstacles", "O", "obstacle"))
    sortie: dict[str, list] = {}
    for famille, prefixe, _ in familles:
        bloc = analyse.get(famille) or [] if isinstance(analyse, dict) else []
        entrees = []
        for i, o in enumerate(bloc, 1):
            if not isinstance(o, dict):
                continue
            brut = o.get("rect_px")
            if isinstance(brut, (list, tuple)) and len(brut) == 4 and (scale_u != 1.0 or scale_v != 1.0):
                try:
                    u0, v0, u1, v1 = (float(t) for t in brut)
                    brut = [u0 * scale_u, v0 * scale_v, u1 * scale_u, v1 * scale_v]
                except (TypeError, ValueError):
                    pass
            rect = _normaliser_rect(brut, w_img, h_img)
            if rect is None:
                # pas de rectangle exploitable : l'objet existe peut-être pour
                # le modèle, mais on ne fabrique pas de position.
                continue
            u, v = _centre(rect, w_img)
            x, y = pixel_vers_base(cal, u, v)
            prof = _profondeur_zone(top_depth, rect)
            rgb_moyen = _couleur_moyenne(top_rgb, rect)
            couleur = str(o.get("couleur") or "").strip().lower() or nom_couleur(rgb_moyen)
            entrees.append({
                "id": f"{prefixe}{i}",
                "couleur": couleur,
                "taille": str(o.get("taille") or "moyen").lower(),
                "nature": o.get("nature"),
                "cubes_vue": o.get("cubes_vue") or [],
                "x": round(x, 3),
                "y": round(y, 3),
                "pixel": (u, v),
                "bbox_px": [rect[0], rect[1], rect[2], rect[3]],
                "aire_px": max(1, (rect[2] - rect[0] + 1) * (rect[3] - rect[1] + 1)),
                "profondeur": prof,
                "hauteur_mm": _hauteur_mm(prof, fond),
                "rgb": rgb_moyen,
                "etat": o.get("etat"),
                "masque_partiel": bool(o.get("masque_partiel")),
                "note": str(o.get("note") or "").strip(),
            })
        sortie[famille] = entrees

    # id stables : gauche -> droite dans la caméra du dessus (u croissant)
    for famille, prefixe, _ in familles:
        sortie[famille].sort(key=lambda e: e["pixel"][0])
        for i, e in enumerate(sortie[famille], 1):
            e["id"] = f"{prefixe}{i}"

    incertitudes = None
    if isinstance(analyse, dict) and isinstance(analyse.get("incertitudes"), list):
        incertitudes = [str(i) for i in analyse["incertitudes"] if i]

    return {
        "cubes": sortie["cubes"],
        "plateaux": sortie["plateaux"],
        "obstacles": sortie["obstacles"],
        "fond_profondeur": fond,
        "incertitudes": incertitudes or [],
    }


# ---------- aide métrique locale pour l'asservissement visuel ----------


def pixel_objet_proche(rgb: np.ndarray, couleur_rgb, u0: float, v0: float, fenetre: int = 70):
    """Pixel du plus gros groupe de pixels de la couleur donnee, dans une fenetre.

    Mesure LOCALE : elle ne depend que des pixels voisins, donc elle annule
    l'erreur globale de la calibration quand on la compare a la pince, mesuree
    de la meme facon au meme endroit.
    """
    from scipy import ndimage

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
