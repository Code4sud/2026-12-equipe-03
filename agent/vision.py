"""Vision de la scène : repère les cubes et les plateaux sur la vue du dessus.

Pas de position écrite en dur : tout sort de l'image RGB et de la carte de
profondeur de la sandbox, puis d'une calibration pixel -> mètres (calibration.py).
"""

from __future__ import annotations

import colorsys

import numpy as np
from scipy import ndimage

# Seuils de la vue du dessus (1280x720)
SOL_COULEUR = 0.25        # saturation minimale d'un pixel coloré (HSV)
AIRE_CUBE_MIN = 120       # pixels
AIRE_CUBE_MAX = 2500
AIRE_PLATEAU_MIN = 2500   # un plateau est grand
ECART_SOL_MM = 8          # un cube dépasse du sol en profondeur
SEUIL_BRAS_MM = 40        # un pixel rendu à fond-40 ou plus haut est le bras
MIN_FOND_PX = 200         # un niveau du fond doit occuper au moins ce nombre de px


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
    idx = mask & (mx == g) & (mx != r)
    teinte[idx] = (b[idx] - r[idx]) / delta[idx] + 2
    idx = mask & (mx == b) & (mx != r) & (mx != g)
    teinte[idx] = (r[idx] - g[idx]) / delta[idx] + 4
    teinte = teinte / 6.0
    sat = np.divide(delta, mx, out=np.zeros_like(mx), where=mx > 1e-6)
    return teinte, sat, mx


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


def _fond_scene(profondeur: np.ndarray) -> float | None:
    """Profondeur du tapis (sol), EXCLUANT le bras.

    Le sol est toujours la chose la plus LOIN de la camera du dessus (tout ce
    qui est pose dessus est plus proche) : le fond est donc le PLUS GRAND
    niveau rendu par un groupe d'au moins MIN_FOND_PX pixels. La mediane
    glissait vers la profondeur du bras quand celui-ci couvrait plus de la
    moitie du champ ; le max des niveaux dominants tient dans ce cas.
    """
    valides = profondeur[profondeur > 0]
    if not valides.size:
        return None
    vals, counts = np.unique(valides, return_counts=True)
    dominants = vals[counts >= MIN_FOND_PX]
    if dominants.size:
        return float(dominants.max())
    return float(np.median(valides))  # sol absent du champ (cas limite)


def segmenter(rgb: np.ndarray, profondeur: np.ndarray | None = None) -> dict:
    """Repère les objets colorés de la scène.

    Retourne {"cubes": [...], "plateaux": [...]}, chaque objet avec son
    centre en pixels, sa taille en pixels et sa couleur.

    La profondeur de chaque objet est lue UNIQUEMENT sur les pixels de scene
    (pas les zeros hors-scene, pas le bras qui passe devant) : un cube moitie
    masque par la pince garde la profondeur de sa partie visible. Si plus de
    la moitie des pixels de l'objet ont du etre ecartes, le champ
    "profondeur_incertaine" vaut True.
    """
    teinte, sat, _ = _hsv(rgb)
    colore = sat > SOL_COULEUR

    # Un masque par grande famille de couleur, pour ne pas fusionner deux
    # cubes de couleurs différentes qui se toucheraient.
    familles = {
        "rouge": (teinte < 0.05) | (teinte >= 0.94),
        "orange": (teinte >= 0.05) & (teinte < 0.11),
        "jaune": (teinte >= 0.11) & (teinte < 0.20),
        "vert": (teinte >= 0.20) & (teinte < 0.45),
        "cyan": (teinte >= 0.45) & (teinte < 0.55),
        "bleu": (teinte >= 0.55) & (teinte < 0.74),
        "violet": (teinte >= 0.74) & (teinte < 0.94),
    }

    cubes, plateaux = [], []
    fond_prof = None
    if profondeur is not None:
        fond_prof = _fond_scene(profondeur)  # profondeur du tapis, hors bras

    for couleur, masque_famille in familles.items():
        masque = colore & masque_famille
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
            larg_px = int(xs.max() - xs.min() + 1)
            haut_px = int(ys.max() - ys.min() + 1)
            prof_med = None
            prof_incertaine = False
            if profondeur is not None:
                brut_region = profondeur[region]
                valides_region = brut_region[brut_region > 0]
                if fond_prof is not None:
                    scene = brut_region[(brut_region > 0)
                                        & (brut_region >= fond_prof - SEUIL_BRAS_MM)]
                else:
                    scene = valides_region
                if scene.size:
                    prof_med = float(np.median(scene))
                    if valides_region.size and scene.size < valides_region.size / 2:
                        prof_incertaine = True
                elif valides_region.size:
                    # toute la region est masquee par le bras : hauteur douteuse,
                    # on retombe sur la mediane brute (jamais sur un faux 0)
                    prof_med = float(np.median(valides_region))
                    prof_incertaine = True

            # Un cube surélevé ou petit ; un plateau posé au sol ou grand.
            surleve = (
                profondeur is not None
                and fond_prof is not None
                and prof_med is not None
                and prof_med < fond_prof - ECART_SOL_MM
            )
            est_plateau = aire >= AIRE_PLATEAU_MIN or (not surleve and aire > AIRE_CUBE_MAX)

            objet = {
                "couleur": nom_couleur(rgb_moyen),
                "pixel": {"u": float(xs.mean()), "v": float(ys.mean())},
                "bbox_px": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
                "largeur_px": larg_px,
                "hauteur_px": haut_px,
                "aire_px": aire,
                "profondeur": prof_med,
                "rgb": [int(c) for c in rgb_moyen],
            }
            if prof_incertaine:
                objet["profondeur_incertaine"] = True
            if est_plateau:
                objectif = plateaux
            elif aire <= AIRE_CUBE_MAX:
                objectif = cubes
            else:
                continue
            objectif.append(objet)

    cubes.sort(key=lambda o: (o["pixel"]["u"], o["pixel"]["v"]))
    plateaux.sort(key=lambda o: (o["pixel"]["u"], o["pixel"]["v"]))
    return {"cubes": cubes, "plateaux": plateaux, "fond_profondeur": fond_prof}


# ---------- détection visuelle dans la caméra de pince ----------


def _nom_couleur_pince(rgb_moyen) -> str:
    """Nomme la couleur vue entre les mors (teinte RGB moyenne, simple et robuste)."""
    import colorsys

    r, g, b = [float(c) / 255.0 for c in rgb_moyen]
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    if s < 0.12 or v < 0.15:
        return "gris"
    deg = h * 360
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


def cube_dans_pince(rgb, zone: float = 0.35) -> dict:
    """Détecte un cube coincé entre les branches de la pince (caméra de pince).

    La caméra de pince regarde entre les deux mors : un cube saisi apparaît au
    CENTRE de la vue, vivement coloré, alors qu'une pince vide ne montre que le
    métal des branches et le fond, en gris. Un cube posé juste en dessous ou
    derrière la pince se voit AU FOND de l'image : petit, en bord de zone. On
    durcit donc le test contre ces faux positifs :
      - zone centrale réduite ;
      - UN SEUL amas connexe dominant (pas des pixels dispersés) ;
      - teinte de l'amas homogène et non grise ;
      - l'amas doit occuper le centre (pas coller aux bords de la zone).

    Rend {"present": bool, "couleur": str|None, "pixels": int, "fraction": float,
    "erreur": str|None, "detail": str|None}.
    """
    import numpy as np

    def echec(detail, n=0, fraction=0.0):
        return {"present": False, "couleur": None, "pixels": n,
                "fraction": round(fraction, 4), "erreur": None, "detail": detail}

    a = np.asarray(rgb)
    if a.ndim != 3 or a.shape[2] < 3:
        return {"present": False, "couleur": None, "pixels": 0, "fraction": 0.0,
                "erreur": "image illisible", "detail": None}
    h_img, w_img = a.shape[:2]
    marge_u = int(w_img * (1.0 - zone) / 2.0)
    marge_v = int(h_img * (1.0 - zone) / 2.0)
    centre = a[marge_v:h_img - marge_v, marge_u:w_img - marge_u]
    if centre.size == 0:
        return echec("zone centrale vide")

    f = centre.astype(np.float32) / 255.0
    mx = f.max(axis=2)
    mn = f.min(axis=2)
    sat = np.where(mx > 1e-6, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
    vifs = (sat > 0.35) & (mx > 0.30)
    n = int(vifs.sum())
    total = float(centre.shape[0] * centre.shape[1])
    fraction = n / max(total, 1.0)
    if n < 60 or fraction < 0.03:
        return echec("trop peu de pixels satures (reflet ou bruit)", n, fraction)

    # UN SEUL amas dominant, pas des pixels dispersés au fond de la vue.
    labels, nb = ndimage.label(vifs)
    if nb == 0:
        return echec("amas illisible", n, fraction)
    tailles = ndimage.sum(vifs, labels, range(1, nb + 1))
    plus_gros = int(np.argmax(tailles)) + 1
    amas = labels == plus_gros
    n_amas = int(amas.sum())
    if n_amas < max(60, int(n * 0.6)):
        # les pixels vifs sont dispersés en plusieurs taches : pas un cube tenu
        return echec(f"{nb} taches colorees dispersees (cube lointain, pas tenu)",
                     n_amas, n_amas / total)

    # L'amas doit être au centre de la zone, pas collé aux bords (un cube posé
    # derrière la pince affleure le bord inférieur de la zone centrale).
    ys_a, xs_a = np.nonzero(amas)
    h_a, w_a = amas.shape
    u_c, v_c = float(xs_a.mean()), float(ys_a.mean())
    marge_bord = 0.12
    hors_centre = (u_c < w_a * marge_bord or u_c > w_a * (1 - marge_bord)
                   or v_c < h_a * marge_bord or v_c > h_a * (1 - marge_bord))
    if hors_centre:
        return echec(f"amas en bord de vue ({u_c:.0f},{v_c:.0f}) : cube sous ou derriere la pince",
                     n_amas, n_amas / total)

    # Teinte homogène et non grise : un cube tenu est d'une couleur franche.
    px = centre[amas].reshape(-1, centre.shape[2])[:, :3].astype(np.float32)
    rgb_moyen = px.mean(axis=0)
    import colorsys
    r, g, b = [float(c) / 255.0 for c in rgb_moyen]
    h_moy, s_moy, v_moy = colorsys.rgb_to_hsv(r, g, b)
    if s_moy < 0.25 or v_moy < 0.25:
        return echec("amas trop gris/metal : pas un cube", n_amas, n_amas / total)
    # variance de teinte : un mélange de plusieurs couleurs n'est pas un cube
    teintes = []
    for ligne in px[:: max(1, len(px) // 400)]:
        hh, ss, vv = colorsys.rgb_to_hsv(float(ligne[0]) / 255.0,
                                         float(ligne[1]) / 255.0,
                                         float(ligne[2]) / 255.0)
        if ss > 0.25 and vv > 0.25:
            teintes.append(hh * 360)
    if len(teintes) >= 20:
        ecart = float(np.std([((t + 180) % 360 - 180) for t in teintes]))
        if ecart > 25.0:
            return echec(f"teintes melangees (ecart-type {ecart:.0f} deg)", n_amas, n_amas / total)

    return {"present": True, "couleur": _nom_couleur_pince(rgb_moyen),
            "pixels": n_amas, "fraction": round(n_amas / total, 4),
            "erreur": None, "detail": f"amas centre ({u_c:.0f},{v_c:.0f}), {n_amas} px"}
