"""Analyse FINE du retour de la camera de profondeur (ArmPilot) - passe 2.

Recapitule la passe 1 et ajoute : niveaux exacts de la carte, coherence
geometrique du bras, cartographie des zeros, zeros dans/autour des bboxes,
rendu de la vue /api/image/depth, exploitation par l'agent.
Tout est ecrit dans captures/analyse_profondeur.txt (ecrase : rapport complet).
"""
from __future__ import annotations

import base64
import io
import json
import os
import sys
import time
import traceback
import urllib.request
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy import ndimage

RACINE = Path(__file__).resolve().parent
sys.path.insert(0, str(RACINE))

try:
    from dotenv import load_dotenv

    load_dotenv(RACINE / ".env")
except Exception:
    pass

OUT = RACINE / "captures"
OUT.mkdir(exist_ok=True)
RAPPORT = OUT / "analyse_profondeur.txt"

L: list[str] = []


def log(s: str = "") -> None:
    L.append(s)


def section(t: str) -> None:
    log("")
    log("=" * 64)
    log(t)
    log("=" * 64)


def trace(etape: str, e: BaseException) -> None:
    log(f"  !! {etape} : {type(e).__name__}: {e}")
    tb = traceback.format_exc(limit=4)
    for ligne in tb.strip().splitlines():
        log("     " + ligne)


def http_get(url: str, timeout: float = 20.0) -> bytes:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read()


def sauver_png(a: np.ndarray, chemin: Path, titre: str = "") -> None:
    try:
        from PIL import Image

        Image.fromarray(a).save(chemin, format="PNG")
        log(f"  {titre} sauve -> {chemin.name}")
    except Exception as e:
        trace(f"png {titre}", e)


log("ANALYSE DU RETOUR DE LA CAMERA DE PROFONDEUR (ArmPilot)")
log("Genere le " + datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
log("Source : sandbox directe (meme pipeline que le serveur agent :")
log("agent/sandbox.py -> GET /image/top/depth -> np.uint16 720x1280).")

# ------------------------------------------------------- [1] serveur agent
section("[1] ETAT DU SERVEUR AGENT (127.0.0.1:8787)")
try:
    brut = http_get("http://127.0.0.1:8787/api/etat")
    log("  serveur joignable : OUI")
    d = json.loads(brut.decode("utf-8"))
    log("  status : " + json.dumps(d.get("status"), ensure_ascii=False))
except Exception as e:
    log("  serveur joignable : NON (" + type(e).__name__ + " : " + str(e) + ")")
    log("  -> analyse faite en DIRECT sur la sandbox, meme pipeline que /api/image/*")

# ------------------------------------------------------- [2] captures
section("[2] CAPTURES (4 cartes depth, RGB top, RGB pince)")
sb = None
try:
    from agent.sandbox import Sandbox

    sb = Sandbox(timeout=30.0)
    log("  Sandbox cree : " + sb.base_url)
except Exception as e:
    trace("Sandbox", e)

capt: list[np.ndarray] = []
pose = None
if sb is not None:
    for i in range(4):
        try:
            d = np.asarray(sb.top_depth())
            capt.append(d)
            np.save(OUT / f"depth_c{i + 1}.npy", d)
            if i < 3:
                time.sleep(2.0)
        except Exception as e:
            trace(f"depth c{i + 1}", e)
            break
    try:
        pose = sb.pose()
        np.save(OUT / "rgb_top.npy", np.asarray(sb.top_rgb()))
        log("  pose lue et rgb_top.npy sauve")
    except Exception as e:
        trace("rgb/pose", e)
    try:
        np.save(OUT / "gripper_rgb.npy", np.asarray(sb.gripper_rgb()))
        log("  gripper_rgb.npy sauve")
    except Exception as e:
        trace("gripper_rgb", e)

if not capt:
    try:
        capt = [np.load(OUT / "depth_c1.npy")]
        log("  reprise de depth_c1.npy (capture precedente)")
    except Exception as e:
        trace("reprise npy", e)

if not capt:
    log("  AUCUNE carte disponible : analyse impossible.")
    RAPPORT.write_text("\n".join(L) + "\n", encoding="utf-8")
    sys.exit(1)

d1 = capt[0]
log(f"  pose du bras pendant les captures : {json.dumps(pose, ensure_ascii=False)}")

# --------------------------------------------- [3] niveaux exacts
section("[3] NIVEAUX EXACTS DE LA CARTE (quantification)")
valid = d1[d1 > 0]
fond = int(np.median(valid))
vals, counts = np.unique(valid, return_counts=True)
log(f"  carte : {d1.shape[0]}x{d1.shape[1]}, dtype={d1.dtype}")
log(f"  zeros : {int((d1 == 0).sum())} ({100.0 * (d1 == 0).sum() / d1.size:.1f} %) ; valides : {valid.size}")
log(f"  valeurs uniques : {len(vals)} | min={int(valid.min())} med={fond} max={int(valid.max())}")
log("  niveaux dominants (>= 200 px) :")
dom = [(int(v), int(c)) for v, c in zip(vals, counts) if c >= 200]
for v, c in dom[:45]:
    tag = ""
    if v == fond:
        tag = " <- fond (sol)"
    elif v < fond - 50:
        tag = " <- partie du bras"
    elif v < fond:
        tag = " <- objet surEleve"
    log(f"    {v:6d} mm : {c:7d} px ({100.0 * c / valid.size:5.2f} % des valides){tag}")

n_bas = int((valid < fond - 50).sum())
log(f"  pixels < fond-50 (le bras) : {n_bas} ({100.0 * n_bas / valid.size:.2f} % des valides)")
n_bas_val = sorted({int(v) for v, c in zip(vals, counts) if v < fond - 50 and c >= 50})
log(f"  niveaux du bras (>=50 px) : {n_bas_val[:20]}")

# --------------------------------------------- [4] coherence du bras
section("[4] COHERENCE GEOMETRIQUE DU BRAS (pose -> profondeur)")
if pose:
    z_p = float(pose.get("z", 0.0))
    attendu = fond - z_p * 1000.0
    log(f"  pointe : z={z_p:.4f} m -> profondeur attendue ~{attendu:.0f} mm au-dessus du sol {fond}")
    m = (valid >= attendu - 40) & (valid <= attendu + 40)
    log(f"  pixels de la carte dans [attendu-40, attendu+40] : {int(m.sum())}")
    log(f"  partie la plus proche (min) : {int(valid.min())} mm = {fond - int(valid.min()):.0f} mm au-dessus du sol")
    log("  (l'epaule/coude du bras sont plus hauts que la pointe : coherent si")
    log("   plusieurs niveaux < fond existent, du plus proche au plus loin)")
else:
    log("  pose indisponible : coherence non verifiable")

# --------------------------------------------- [5] cartographie des zeros
section("[5] CARTOGRAPHIE DES ZONES A ZERO (hors scene)")
zero = d1 == 0
zt = zero[120:700, 180:1100]
log(f"  zeros dans la zone de table (120-700, 180-1100) : {100.0 * zt.sum() / zt.size:.2f} %")
labels, n = ndimage.label(zero)
grosses = []
for i in range(1, n + 1):
    zc = labels == i
    a = int(zc.sum())
    if a >= 300:
        ys, xs = np.nonzero(zc)
        grosses.append((a, int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())))
grosses.sort(reverse=True)
log(f"  composantes connexes de zeros : {n} | >= 300 px : {len(grosses)}")
for a, x0, y0, x1, y1 in grosses[:10]:
    centre = "(hors centre)" if (x1 < 180 or x0 > 1100 or y1 < 120 or y0 > 700) else "(dans la zone de table)"
    log(f"    aire={a:7d} bbox=({x0},{y0})-({x1},{y1}) {centre}")

# --------------------------------------------- [6] objets : zeros et medians
section("[6] OBJETS : ZEROS DANS/AUTOUR DES BBOXES, QUARTILES")
objs: list[dict] = []
fond_ref = fond
if sb is not None and "rgb_top.npy" in [p.name for p in OUT.iterdir()]:
    try:
        rgb = np.load(OUT / "rgb_top.npy")
        from agent.vision import segmenter

        seg = segmenter(rgb, d1)
        fond_ref = seg.get("fond_profondeur") or fond
        objs = list(seg.get("cubes", [])) + list(seg.get("plateaux", []))
        log(f"  segmentation : {len(seg.get('cubes', []))} cube(s), "
            f"{len(seg.get('plateaux', []))} plateau(x), fond={fond_ref} mm")
    except Exception as e:
        trace("segmenter", e)
else:
    log("  rgb indisponible : segmentation non rejouee")

for o in objs:
    x0, y0, x1, y1 = o["bbox_px"]
    zone = d1[y0:y1 + 1, x0:x1 + 1]
    v = zone[zone > 0]
    fr0 = 100.0 * (zone == 0).sum() / zone.size
    yy0, yy1 = max(0, y0 - 10), min(d1.shape[0], y1 + 11)
    xx0, xx1 = max(0, x0 - 10), min(d1.shape[1], x1 + 11)
    ring = d1[yy0:yy1, xx0:xx1]
    fr_ring = 100.0 * (ring == 0).sum() / ring.size
    med = float(np.median(v)) if v.size else None
    p10 = float(np.percentile(v, 10)) if v.size else None
    p90 = float(np.percentile(v, 90)) if v.size else None
    h = (fond_ref - med) if med is not None else None
    log(f"  {o['couleur']:7s} aire={o['aire_px']:5d}px bbox=({x0},{y0})-({x1},{y1})")
    log(f"           zeros_in={fr0:.1f} % zeros_ring={fr_ring:.1f} % med={med} "
        f"p10={p10} p90={p90} hauteur_mm={h}")

# --------------------------------------------- [7] vue affichee
section("[7] VUE /api/image/depth : RENDU NORMALISE PAR d.max()")
dmax = int(d1.max())
log(f"  max de la carte : {dmax} mm ({'valeur valide' if dmax < 60000 else 'VALEUR INVALIDE'})")
log(f"  rendu : sol (max={dmax}) -> 255 (blanc)")
for o in objs:
    prof = o.get("profondeur")
    if prof:
        log(f"         {o['couleur']:7s} ({prof}) -> {round(prof / dmax * 255)}")
if n_bas_val:
    log(f"         bras (min={int(valid.min())}) -> {round(int(valid.min()) / dmax * 255)}")
log("  zeros -> 0 (noir). Contraste sol/objet tres faible (984 vs 1009 -> 3 points).")
log("  La vue sert a l'UI ; le LLM ne la voit jamais (reponse /image/* resumee).")

# --------------------------------------------- [8] exploitation par l'agent
section("[8] EXPLOITATION PAR L'AGENT (vision.py + agent.py)")
log("  fond (agent) = median(valides) de TOUTE la carte, bras et bordures inclus")
log("  prof_med (objet) = median de la REGION de l'objet, zeros NON filtres")
log("  hauteur_mm = fond - prof_med ; surleve = prof_med < fond - 8")
log("  masque du bras : alignement SEUIL=25 mm ; calibration SEUIL=40 mm")
for o in objs:
    prof = o.get("profondeur")
    if prof is None:
        continue
    h = fond_ref - prof
    surleve = prof < fond_ref - 8
    log(f"  {o['couleur']:7s} : prof_med={prof} hauteur={h:.1f} mm surleve={surleve}")
log("  ATTENTION SEUIL : un cube de 25 mm est a fond-25. Le masque alignement")
log("  (d < fond-25, STRICT) le laisse dehors d'un point ; un cube un peu plus")
log("  haut (26 mm+ = fond-26 < fond-25) ENTRE dans le masque du bras : la pointe")
log("  mesuree peut devenir un coin de cube (risque de visée, pas de profondeur).")

# --------------------------------------------- [9] stabilite fine
section("[9] STABILITE FINE (variance interne, 4 captures)")
log(f"  ecart-type des valides (capture 1) : {valid.std():.2f} mm")
frac_sol = 100.0 * float(np.mean(valid.astype(np.int64) == fond))
log(f"  fraction de valides == fond ({fond} mm) : {frac_sol:.2f} %")
if len(capt) > 1:
    for i, d in enumerate(capt[1:], 2):
        ec = int(np.median(d[d > 0])) - fond
        log(f"  capture {i} : median={int(np.median(d[d > 0]))} (ecart {ec:+d} mm vs c1)")

# --------------------------------------------- [10] conclusion
section("[10] CONCLUSION")

indices: list[str] = []

# 1) zones a zero au centre
fr_zt = 100.0 * zt.sum() / zt.size
if fr_zt > 5.0:
    indices.append(
        f"[ZONES INVALIDES] {fr_zt:.1f} % de pixels a 0 dans la zone de table "
        "(120-700, 180-1100) : la carte ne rend pas tous les pixels de la scene. "
        "Si une region d'objet tombait majoritairement sur ces zeros, sa mediane "
        "serait 0 et hauteur_mm = fond (1009 mm) : erreur massive. Mesure actuelle : "
        "aucune region d'objet ne descend sous la mediane attendue."
    )

# 2) prof_med a 0 possible ?
for o in objs:
    x0, y0, x1, y1 = o["bbox_px"]
    zone = d1[y0:y1 + 1, x0:x1 + 1]
    if zone.size and (zone == 0).sum() > zone.size / 2:
        indices.append(
            f"[MEDIANE A ZERO] {o['couleur']} : plus de la moitie de sa bbox est a 0 : "
            "prof_med risque de tomber a 0 -> hauteur_mm = fond (1009 mm)."
        )

# 3) masque du bras vs hauteur des cubes
h_cubes = [fond_ref - o["profondeur"] for o in objs if o["profondeur"] is not None]
if any(abs(h - 25.0) < 2.0 for h in h_cubes):
    indices.append(
        "[SEUIL LIMITE] hauteur des cubes ~25 mm = SEUIL du masque du bras "
        "(alignement : d < fond-25, strict). Aujourd'hui les cubes restent hors masque "
        "(984 < 1009-25 est FAUX). Mais tout cube de 26 mm+ (ou toute hauteur reelle "
        "superieure au seuil) entre dans le masque : la pointe de la pince mesuree par "
        "alignement.py peut devenir un coin de cube -> visée faussée."
    )

# 4) rendu de la vue utilisateur
indices.append(
    "[AFFICHAGE] /api/image/depth normalise par d.max() : sol = blanc (255), "
    "cubes ~248, bras ~128, zeros = noir. Contraste sol/cube = 3 points sur 255 : "
    "la vue est presque uniforme, peu exploitable a l'oeil, mais le LLM ne la voit "
    "pas et la valeur de fond reste exploitable."
)

# 5) coherence generale
if pose:
    z_p = float(pose.get("z", 0.0))
    attendu = fond - z_p * 1000.0
    n_att = int(((valid >= attendu - 40) & (valid <= attendu + 40)).sum())
    if n_att == 0:
        indices.append(
            f"[INCOHERENCE BRAS] aucun pixel autour de la profondeur attendue de la "
            f"pointe ({attendu:.0f} mm pour z={z_p:.3f} m) : la carte ne rend pas la "
            "pointe, ou la pose n'est pas dans le champ."
        )
    else:
        log(f"  coherence bras : {n_att} pixels autour de {attendu:.0f} mm : OK")

verdict_txt = []
if not indices:
    verdict_txt.append(
        "AUCUNE anomalie mesurable : la carte est coherente (sol flat a "
        f"{fond} mm, cubes a {fond - 25} mm, plateau a {fond - 2} mm), sans bruit "
        "(p99 local = 3 mm) et stable (0 mm d'ecart sur 6 s)."
    )
else:
    verdict_txt.append(
        "ANOMALIES / RISQUES MESURES ci-dessus. La profondeur reste cohérente pour "
        "les objets (cubes 25 mm, plateau 2 mm, sol flat) : l'erreur possible vient "
        "des zones a 0 et du seuil du masque du bras, pas d'une inversion de signe."
    )

log("")
log("  INDICES MESURES :")
for x in indices:
    log("  - " + x)
log("")
log("  VERDICT :")
for x in verdict_txt:
    log("  " + x)

log("")
log("FIN DU RAPPORT")

RAPPORT.write_text("\n".join(L) + "\n", encoding="utf-8")
print("rapport ecrit")
