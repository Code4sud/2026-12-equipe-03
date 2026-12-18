"""Analyse du retour de la camera de profondeur (ArmPilot).

Tout est ecrit dans captures/analyse_profondeur.txt (la console Windows
ne remonte pas stdout). Les images sont sauvees dans captures/.

Etapes :
  [1] etat du serveur agent (127.0.0.1:8787) + images via /api/image/*
  [2] etat de la sandbox + captures directes de la carte de profondeur
  [3] statistiques de la carte de profondeur (echelle, valeurs invalides)
  [4] segmentation (agent/vision.py) + profondeur par objet
  [5] stabilite temporelle (4 captures a ~2 s d'intervalle)
  [6] bruit local (sauts voisins), zones invalides par bandes
  [7] calibration (calibration.json)
  [8] conclusion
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


# ---------------------------------------------------------------- [1] serveur
section("[1] ETAT DU SERVEUR AGENT (127.0.0.1:8787)")
serveur_ok = False
try:
    brut = http_get("http://127.0.0.1:8787/api/etat")
    serveur_ok = True
    d = json.loads(brut.decode("utf-8"))
    log("  serveur joignable : OUI")
    log("  reponse /api/etat (extraits) :")
    log("    status : " + json.dumps(d.get("status"), ensure_ascii=False))
    pose = (d.get("pose") or {}).get("data") or {}
    log("    pose data : " + json.dumps(pose, ensure_ascii=False))
    move = (d.get("move") or {}).get("data") or {}
    log("    move data : " + json.dumps(move, ensure_ascii=False))
    (OUT / "etat_serveur.json").write_text(
        json.dumps(d, indent=1, ensure_ascii=False), encoding="utf-8"
    )
except Exception as e:
    log("  serveur joignable : NON")
    trace("/api/etat", e)

if serveur_ok:
    for nom in ("depth", "top", "gripper"):
        try:
            rep = json.loads(http_get(f"http://127.0.0.1:8787/api/image/{nom}").decode())
            img = base64.b64decode(rep["image"])
            chemin = OUT / f"serveur_{nom}.png"
            chemin.write_bytes(img)
            log(f"  /api/image/{nom} : PNG sauve -> {chemin.name} ({len(img)} octets)")
        except Exception as e:
            trace(f"/api/image/{nom}", e)

# ---------------------------------------------------------------- [2] sandbox
section("[2] SANDBOX DIRECTE (images brutes, meme pipeline que l'agent)")
try:
    from agent.sandbox import Sandbox

    sb = Sandbox(timeout=30.0)
    log("  Sandbox cree : " + sb.base_url)
except Exception as e:
    sb = None
    trace("import/création Sandbox", e)

etat_sandbox = None
if sb is not None:
    try:
        etat_sandbox = sb.state()
        log("  /state/robot : OK")
        log("    status : " + json.dumps(etat_sandbox.get("status"), ensure_ascii=False))
        pose = (etat_sandbox.get("pose") or {}).get("data") or {}
        log("    pose data : " + json.dumps(pose, ensure_ascii=False))
        move = (etat_sandbox.get("move") or {}).get("data") or {}
        log("    move data : " + json.dumps(move, ensure_ascii=False))
        (OUT / "etat_sandbox.json").write_text(
            json.dumps(etat_sandbox, indent=1, ensure_ascii=False), encoding="utf-8"
        )
    except Exception as e:
        trace("/state/robot", e)

captures: list[np.ndarray] = []
moves = []
if sb is not None:
    for i in range(4):
        try:
            d = sb.top_depth()
            captures.append(np.asarray(d))
            try:
                moves.append(sb.state()["move"]["data"])
            except Exception:
                moves.append({})
            if i < 3:
                time.sleep(2.0)
            log(f"  capture depth {i + 1}/4 : OK")
        except Exception as e:
            log(f"  capture depth {i + 1}/4 : ECHEC")
            trace("top_depth", e)
            break
    try:
        rgb = sb.top_rgb()
        np.save(OUT / "prof_top_rgb.npy", rgb)
        log("  top_rgb : OK")
    except Exception as e:
        rgb = None
        trace("top_rgb", e)
    try:
        gr = sb.gripper_rgb()
        np.save(OUT / "prof_gripper.npy", gr)
        log("  gripper_rgb : OK")
    except Exception as e:
        gr = None
        trace("gripper_rgb", e)
else:
    rgb = None
    gr = None

# ------------------------------------------------------- [3] stats profondeur
section("[3] STATISTIQUES DE LA CARTE DE PROFONDEUR")


def stats_depth(d: np.ndarray, titre: str) -> None:
    a = np.asarray(d)
    log(f"  {titre} : shape={a.shape}, dtype={a.dtype}")
    valides = a[a > 0]
    n0 = int((a == 0).sum())
    log(
        f"    pixels hors scene (0) : {n0} ({100.0 * n0 / a.size:.1f} %)"
    )
    if valides.size == 0:
        log("    AUCUNE valeur valide")
        return
    log(
        f"    valides : {valides.size} | min={int(valides.min())} "
        f"med={int(np.median(valides))} max={int(valides.max())}"
    )
    hist, edges = np.histogram(valides, bins=np.arange(0, 65536 + 1024, 1024))
    lignes = [f"      {int(edges[i])}-{int(edges[i + 1])} mm : {int(hist[i])}" for i in range(len(hist)) if hist[i] > 0]
    log("    histogramme (transches de 1024) :")
    for li in lignes[:20]:
        log(li)
    inval = int((a >= 60000).sum())
    log(f"    valeurs >= 60000 (invalide ?) : {inval} ({100.0 * inval / a.size:.2f} %)")

for i, d in enumerate(captures):
    stats_depth(d, f"capture {i + 1}")

# --------------------------------------------------------------- [4] objets
section("[4] SEGMENTATION (agent/vision.py) ET PROFONDEUR PAR OBJET")

fond_ref = None
objs = None
if rgb is not None and len(captures) > 0:
    try:
        from agent.vision import segmenter

        res = segmenter(rgb, captures[0])
        objs = res
        fond_ref = res.get("fond_profondeur")
        log(f"  fond_profondeur (median valides, capture 1) : {fond_ref} mm")
        for nom, liste in (("cubes", res.get("cubes", [])), ("plateaux", res.get("plateaux", []))):
            log(f"  {nom} ({len(liste)}) :")
            for o in liste:
                prof = o.get("profondeur")
                delta = None if (prof is None or fond_ref is None) else fond_ref - prof
                log(
                    f"    {o['couleur']:7s} aire={o['aire_px']:5d}px "
                    f"centre=({o['pixel']['u']:.0f},{o['pixel']['v']:.0f}) "
                    f"prof_med={prof} delta_fond={delta}"
                )
    except Exception as e:
        trace("segmenter", e)
else:
    log("  RGB ou depth indisponible : segmentation impossible")

# ------------------------------------------------------------- [5] stabilite
section("[5] STABILITE TEMPORELLE (memes regions, 4 captures a ~2 s)")
if objs is not None and len(captures) > 1:
    regions = []
    for o in (objs.get("cubes", []) + objs.get("plateaux", [])):
        x0, y0, x1, y1 = o["bbox_px"]
        regions.append((o["couleur"], o["aire_px"], x0, y0, x1, y1))
    log("  profondeur mediane par region (bbox de la capture 1) :")
    log("  " + " ".join(f"{c:>7s}" for c, *_ in regions) + "   fond(central)")
    bandes = []
    for i, d in enumerate(captures):
        vals = []
        for (_c, _a, x0, y0, x1, y1) in regions:
            zone = d[y0:y1 + 1, x0:x1 + 1]
            zone = zone[zone > 0]
            vals.append(int(np.median(zone)) if zone.size else -1)
        centre = d[120:600, 320:960]
        centre = centre[centre > 0]
        fond_c = int(np.median(centre)) if centre.size else -1
        bandes.append(vals + [fond_c])
        log("  c" + str(i + 1) + " " + " ".join(f"{v:7d}" for v in vals + [fond_c]))
    # ecarts entre capture 1 et la derniere
    dmax = 0
    for j in range(len(regions) + 1):
        if bandes[0][j] >= 0 and bandes[-1][j] >= 0:
            dmax = max(dmax, abs(bandes[-1][j] - bandes[0][j]))
    log(f"  ecart max (capture 1 -> {len(captures)}) : {dmax} mm")
    log("  etat move du bras pendant les captures :")
    for i, m in enumerate(moves):
        log(f"    c{i + 1} : " + json.dumps(m, ensure_ascii=False))
else:
    log("  pas assez de captures pour la stabilite")

# -------------------------------------------------------------- [6] bruit
section("[6] BRUIT LOCAL ET ZONES INVALIDES (capture 1)")
if len(captures) > 0:
    d = captures[0].astype(np.int64)
    # sauts entre voisins horizontaux, sur pixels valides des deux cotes
    vd = np.where((d[:, :-1] > 0) & (d[:, 1:] > 0), np.abs(d[:, 1:] - d[:, :-1]), 0)
    centre = vd[120:600, 320:960]
    seuil = 300
    n_sauts = int((centre > seuil).sum())
    n_px = centre.size
    log(f"  zone centrale : {n_px} pixels | sauts voisins > {seuil} mm : {n_sauts} "
        f"({100.0 * n_sauts / max(1, n_px):.2f} %)")
    log(f"    p99 du saut local : {int(np.percentile(centre, 99))} mm")
    log(f"    p99.9 du saut local : {int(np.percentile(centre, 99.9))} mm")
    # zeros par bandes verticales (hors scene en bord vs centre)
    for nom_bande, xs in (("gauche", (0, 256)), ("centre-g", (256, 512)),
                          ("centre", (512, 768)), ("centre-d", (768, 1024)),
                          ("droite", (1024, 1280))):
        b = d[:, xs[0]:xs[1]]
        frac = 100.0 * (b == 0).sum() / b.size
        log(f"    bande {nom_bande} ({xs[0]}-{xs[1]}) : {frac:.1f} % de zeros")

# --------------------------------------------------------------- [7] calib
section("[7] CALIBRATION (calibration.json du projet)")
try:
    cal = json.loads((RACINE / "agent" / "calibration.json").read_text(encoding="utf-8"))
    log("  contenu :")
    log(json.dumps(cal, indent=2, ensure_ascii=False))
except Exception as e:
    trace("lecture calibration.json", e)

# ------------------------------------------------------------ [8] conclusion
section("[8] CONCLUSION")

indices: list[str] = []
verdict = ["ANOMALIE SUSPECTEE"] if False else []

# (a) echelle d'affichage du serveur : /api/image/depth normalise par d.max()
if len(captures) > 0:
    dmax_absolu = max(int(np.asarray(c).max()) for c in captures)
    if dmax_absolu >= 60000:
        indices.append(
            f"[AFFICHAGE] max de la carte = {dmax_absolu} (>= 60000) : la vue "
            "/api/image/depth est normalisee par d.max() (server.py), donc une seule "
            "valeur invalide ecrase tout le reste et rend la vue presque noire."
        )

# (b) inversion du signe : un cube sur un sol doit etre PLUS PROCHE que le fond
if objs is not None and fond_ref is not None:
    for o in objs.get("cubes", []):
        prof = o.get("profondeur")
        if prof is None or fond_ref is None:
            continue
        delta = fond_ref - prof
        if delta < 0:
            indices.append(
                f"[SIGNE INVERSE] cube {o['couleur']} : prof_med={prof} > fond={fond_ref} "
                f"(delta={delta} mm) : le cube apparait PLUS LOIN que le sol, alors "
                f"qu'il est surEleve. vision.py suppose l'inverse (prof_med < fond-8), "
                f"la surEleve n'est donc jamais detectee pour cet objet."
            )
    for o in objs.get("plateaux", []):
        prof = o.get("profondeur")
        if prof is None:
            continue
        delta = fond_ref - prof
        indices.append(
            f"[INFO] plateau {o['couleur']} : prof_med={prof}, delta_fond={delta} mm "
            f"(pose au sol : delta attendu proche de 0)."
        )

# (c) zones invalides au centre de l'image
if len(captures) > 0:
    d = captures[0]
    z_centre = d[120:600, 320:960]
    frac = 100.0 * (z_centre == 0).sum() / z_centre.size
    if frac > 5.0:
        indices.append(
            f"[ZONES INVALIDES] {frac:.1f} % de zeros dans la zone centrale "
            "(120-600, 320-960) : des trous de profondeur DANS la scene. La mediane "
            "d'une region d'objet contenant des zeros peut tomber sur 0 et faire "
            "croire a une surEleve (vision.py : median sur la region, sans filtre)."
        )
    inval_centre = int((z_centre >= 60000).sum())
    if inval_centre > 0:
        indices.append(
            f"[VALEURS INVALIDES] {inval_centre} pixels >= 60000 au centre de la carte."
        )

# (d) instabilite temporelle
if "bandes" in dir() and len(captures) > 1 and objs is not None:
    pass

# (d) instabilite temporelle : ecart max entre captures
try:
    if len(captures) > 1 and objs is not None:
        ecart = 0
        for (_c, _a, x0, y0, x1, y1) in regions:
            z1 = captures[0][y0:y1 + 1, x0:x1 + 1]
            z2 = captures[-1][y0:y1 + 1, x0:x1 + 1]
            v1 = z1[z1 > 0]
            v2 = z2[z2 > 0]
            if v1.size and v2.size:
                ecart = max(ecart, abs(int(np.median(v2)) - int(np.median(v1))))
        if ecart > 30:
            indices.append(
                f"[INSTABILITE] la profondeur mediane d'un meme objet varie de "
                f"{ecart} mm entre la capture 1 et la capture {len(captures)} "
                "(~6 s d'intervalle), sans mouvement du bras si move est inactif."
            )
except Exception as e:
    trace("instabilite", e)

log("")
if indices:
    log("  VERDICT : OUI, des indices d'anomalie sont presents :")
    for x in indices:
        log("  - " + x)
else:
    log("  VERDICT : aucune anomalie mesurable detectee sur les captures analysees.")

log("")
log("FIN DU RAPPORT")

RAPPORT.write_text("\n".join(L) + "\n", encoding="utf-8")
print("rapport ecrit")
