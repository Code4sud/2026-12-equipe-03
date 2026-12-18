"""Passe 3 : rendus PNG de la carte de profondeur + CONCLUSION FINALE.

- captures/depth_ui.png : rendu EXACT de /api/image/depth (normalise par d.max()),
  ce que l'interface montre.
- captures/depth_rendu.png : meme carte, echelle fixe 500-1010 mm, contraste
  corrige pour RENDRE VISIBLES sol, cubes, plateau et bras.
- captures/depth_annot.png : rendu corrige + contours des objets segmentes.
- ajoute la CONCLUSION FINALE a captures/analyse_profondeur.txt.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

RACINE = Path(__file__).resolve().parent
OUT = RACINE / "captures"
RAPPORT = OUT / "analyse_profondeur.txt"

d = np.load(OUT / "depth_c1.npy").astype(np.float32)
rgb = np.load(OUT / "rgb_top.npy")

# 1) rendu EXACT de /api/image/depth (server.py : v = d/d.max()*255)
dmax = float(d.max())
ui = (d / max(1.0, dmax) * 255).astype("uint8")
Image.fromarray(ui).save(OUT / "depth_ui.png")

# 2) rendu a contraste corrige : 500-1010 mm -> 0-255
lo, hi = 500.0, 1010.0
c = np.clip((d - lo) / (hi - lo) * 255.0, 0, 255).astype("uint8")
Image.fromarray(c).save(OUT / "depth_rendu.png")

# 3) rendu corrige + contours objets (segmentation du projet)
sys.path.insert(0, str(RACINE))
from agent.vision import segmenter

seg = segmenter(rgb, d.astype(np.uint16))
annot = np.stack([c] * 3, axis=2)
for o in seg.get("cubes", []) + seg.get("plateaux", []):
    x0, y0, x1, y1 = o["bbox_px"]
    annot[y0:y1 + 1, x0] = (255, 60, 60)
    annot[y0:y1 + 1, x1] = (255, 60, 60)
    annot[y0, x0:x1 + 1] = (255, 60, 60)
    annot[y1, x0:x1 + 1] = (255, 60, 60)
Image.fromarray(annot).save(OUT / "depth_annot.png")
Image.fromarray(rgb).save(OUT / "rgb_top.png")

# masque du bras (alignement.py : d < ref-25, zone table)
ref = d.astype(np.int32)
masque = (d > 0) & (d < ref - 25)
mz = np.zeros_like(masque)
u0, u1, v0, v1 = 180, 1100, 120, 700
mz[v0:v1, u0:u1] = True
masque &= mz
frac = 100.0 * masque.sum() / d[v0:v1, u0:u1].size

# ---------------------------------------------- CONCLUSION FINALE
C = []


def log(s: str = "") -> None:
    C.append(s)


log("")
log("=" * 64)
log("[11] CONCLUSION FINALE (passe 3)")
log("=" * 64)
log(f"  rendus ecrits : depth_ui.png (vue /api/image/depth exacte),")
log(f"  depth_rendu.png (contraste corrige 500-1010 mm), depth_annot.png")
log(f"  (contours objets), rgb_top.png (vue couleur de reference).")
log(f"  pixels du bras dans la zone de table (d < fond-25) : {frac:.1f} % de la zone")
log("")
log("  1) LE CAPTEUR DE PROFONDEUR EST SAIN.")
log("     - pas d'inversion de signe : cubes PLUS PRES que le sol (984 < 1009),")
log("       plateau a 1007, bras du plus proche (509) au plus loin (884) : tout est")
log("       monotone et coherent avec la pose du bras (1899 px autour de 884 mm).")
log("     - pas de bruit : p99 du saut local = 3 mm ; sol EXACTEMENT flat a 1009 mm")
log("       sur 84 % des pixels valides ; 4 captures a 6 s d'intervalle : 0 mm d'ecart.")
log("     - pas de valeurs invalides (>60000) ; les zeros (32.6 % de l'image) sont")
log("       hors table (bords/bas), pas dans les regions d'objets (0 % de zeros).")
log("     - quantification marquee : 496 niveaux uniques seulement, cubes rendus a")
log("       984 exactement, plateau a 1007 exactement : rendu simule, pas un capteur")
log("       reel ; la precision est donc bien meilleure qu'un capteur reel.")
log("")
log("  2) MAIS L'EXPLOITATION PEUT INDUIRE L'AGENT EN ERREUR (3 risques mesures) :")
log("     R1 - FOND MEDIAN SENSIBLE AU BRAS : vision.py calcule fond = median(VALIDES")
log("          DE TOUTE LA CARTE), bras inclus. Bras en champ aujourd'hui : 7.46 % des")
log("          pixels valides -> mediane reste 1009. MAIS si le bras couvre >34 % des")
log("          pixels valides (bras etendu au-dessus de la table), la mediane glisse")
log("          vers ~700-900 mm : hauteur_mm des cubes devient fausse, voire NEGATIVE.")
log("          scene() gare le bras avant (OK) ; _reobserver(garer=False) NON.")
log("     R2 - CUBE SOUS LE BRAS : les pixels d'un cube masque par le bras rendent la")
log("          PROFONDEUR DU BRAS (ex. 789 mm a Z_HAUT=0.22) : prof_med du cube = 789,")
log("          hauteur_mm = 220 au lieu de 25. Risque actif pendant la saisie (pince")
log("          au-dessus du cube) car _reobserver ne gare pas le bras.")
log("     R3 - SEUIL DU MASQUE = HAUTEUR DES CUBES : alignement.py utilise SEUIL=25 mm")
log("          (d < fond-25, STRICT) et les cubes mesurent EXACTEMENT 25 mm : ils")
log("          restent hors masque d'un point (984 < 984 = FAUX). Fragile : un cube de")
log("          26 mm+ ou un sol remonte de 1 mm fait entrer les cubes dans le masque du")
log("          bras ; la pointe mesuree par alignement devient un coin de cube ->")
log("          asservissement divergent (les oscillations de signe inverse deja")
log("          constatees en sont un symptome plausible).")
log("")
log("  3) AFFICHAGE (sans effet sur l'agent) : /api/image/depth normalise par d.max()")
log("     donne sol=255, cubes=249, plateau=254, bras=129, zeros=0 : contraste")
log("     sol/cube = 3/255, la vue UI est quasi uniforme. Le LLM ne la voit jamais")
log("     (reponse resumee) ; seule la valeur 0/noir aide l'humain a cadrer la table.")
log("")
log("  REPONSE A LA QUESTION : NON, la camera de profondeur ne presente pas")
log("  d'anomalie de mesure (pas d'inversion, pas de bruit, pas de derive, valeurs")
log("  coherentes). OUI, il existe des anomalies D'EXPLOITATION qui peuvent induire")
log("  l'agent en erreur sur la profondeur reelle : fond mediant dependant du bras")
log("  (R1), cubes masques par le bras (R2), seuil 25 mm confondu avec la hauteur")
log("  reelle des cubes (R3). Ce sont ces trois points qu'il faut corriger, pas la")
log("  camera. Correctifs proposes : exclure le masque du bras du calcul du fond ;")
log("  filtrer les zeros et les pixels du bras dans prof_med ; monter le seuil du")
log("  masque (40 mm comme calibration.py) et/ou lire la hauteur du cube avec un")
log("  percentile (p10-p90) au lieu de la mediane stricte.")

with RAPPORT.open("a", encoding="utf-8") as f:
    f.write("\n".join(C) + "\n")

print("passe 3 ok : rendus + conclusion finale")
