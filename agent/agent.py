"""L'agent : une boucle LLM + outils qui observe, décide, agit, vérifie.

Chaque tour est journalisé (decision / commande / verification) pour que le
jury puisse suivre ce que l'agent voit, fait et pourquoi.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any

import httpx
import numpy as np

from agent import alignement, calibration, vision
from agent.sandbox import Sandbox, SandboxError

# Hauteurs de travail (mètres, repère base_link)
Z_HAUT = float(os.getenv("Z_HAUT", "0.22"))
Z_SAISIE = float(os.getenv("Z_SAISIE", "0.085"))
Z_DEPOT = float(os.getenv("Z_DEPOT", "0.105"))
# Pose de repos : le bras sort du champ de la caméra du dessus, sinon il
# masque les plateaux et fausse la vision.
POSE_REPOS = (0.106, 0.0, 0.238)
# La pince s'ouvre en degrés (0 à 94.9, cf. GripperTargetRequest)
PINCE_OUVERTE = float(os.getenv("PINCE_OUVERTE", "90.0"))
PINCE_FERMEE = float(os.getenv("PINCE_FERMEE", "0.0"))

LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://app.oreus.ai/api/v1/external/inference")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "hackathon-team-3.paiper-agent.1")

PROMPT_SYSTEME = """Tu es l'agent d'un bras robotique SO101F simulé (sandbox iQANTO).
Tu reçois des consignes en français. Tu ne devines JAMAIS une position :
tu appelles d'abord `observer_scene` pour voir les cubes et les plateaux,
puis tu agis avec les outils (saisir_cube, deposer_au_point, deplacer_pose,
pincer, arreter), puis tu rappelles `observer_scene` pour VÉRIFIER le résultat.

Règles :
- Si la consigne est ambiguë (deux cubes de la même couleur, « le dernier »
  sans référence claire...), pose une question à l'utilisateur et n'agis pas.
- Ne travaille que sur ce que l'agent voit : les identifiants de cubes et de
  plateaux viennent de `observer_scene`.
- Si une vérification échoue, explique ce que tu as constaté et corrige ton plan
  (au plus deux essais).
- Réponds toujours en français, en une ou deux phrases, en annonçant ce que tu
  as vu, fait et vérifié."""


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "observer_scene",
            "description": "Prend une photo du dessus et renvoie la liste des cubes et des plateaux visibles, avec couleur, taille et position en mètres.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "saisir_cube",
            "description": "Approche, descends, ferme la pince sur le cube désigné, remonte, puis vérifie que le cube a été saisi.",
            "parameters": {
                "type": "object",
                "properties": {"cube_id": {"type": "string", "description": "Identifiant rendu par observer_scene, ex. C1"}},
                "required": ["cube_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "deposer_au_point",
            "description": "Dépose le cube tenu au-dessus du point (x, y) en mètres, ouvre la pince et vérifie.",
            "parameters": {
                "type": "object",
                "properties": {
                    "x": {"type": "number"},
                    "y": {"type": "number"},
                    "plateau_id": {"type": "string", "description": "Optionnel : déposer sur ce plateau (prioritaire sur x, y)."},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "deplacer_pose",
            "description": "Déplace la pointe du bras à (x, y, z) en mètres. Pour un déplacement libre de la pointe.",
            "parameters": {
                "type": "object",
                "properties": {"x": {"type": "number"}, "y": {"type": "number"}, "z": {"type": "number"}},
                "required": ["x", "y", "z"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "pincer",
            "description": "Ouvre (1.0) ou ferme (0.0) la pince.",
            "parameters": {"type": "object", "properties": {"ouverture": {"type": "number"}}, "required": ["ouverture"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "arreter",
            "description": "Arrête tout mouvement du robot immédiatement.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "charger_scenario",
            "description": "Charge un scénario de la sandbox (S1 à S9) et remet la scène à son état initial.",
            "parameters": {"type": "object", "properties": {"scenario_id": {"type": "string"}}, "required": ["scenario_id"]},
        },
    },
]


class Agent:
    def __init__(self, sandbox: Sandbox | None = None, journal: list | None = None):
        self.sandbox = sandbox or Sandbox()
        self.journal: list[dict[str, Any]] = journal if journal is not None else []
        self.messages: list[dict[str, Any]] = [{"role": "system", "content": PROMPT_SYSTEME}]
        self.derniere_scene: dict[str, Any] | None = None
        self.tenu: str | None = None
        self.calibration = calibration.charger() if os.path.exists(calibration.FICHIER) else None

    # ---------- journal ----------

    def note(self, genre: str, texte: str, **extra):
        self.journal.append({"t": time.time(), "genre": genre, "texte": texte, **extra})

    # ---------- perception ----------

    def garer(self):
        """Renvoie le bras en pose de repos pour dégager la caméra du dessus."""
        try:
            self.sandbox.move_pose(*POSE_REPOS)
        except Exception:  # noqa: BLE001
            pass

    def scene(self, garer: bool = True) -> dict[str, Any]:
        if garer:
            self.garer()
            time.sleep(0.4)
        rgb = self.sandbox.top_rgb()
        prof = self.sandbox.top_depth()
        brutes = vision.segmenter(rgb, prof)
        if self.calibration is None:
            raise RuntimeError("Calibration absente : lance `python -m agent.calibration` une fois.")
        cal = self.calibration

        cubes, plateaux = [], []
        tous = brutes["cubes"]
        # taille relative : le plus petit tiers = petit, le plus grand tiers = grand
        if tous:
            aires = sorted(o["aire_px"] for o in tous)
            mediane = aires[len(aires) // 2]
        for i, o in enumerate(tous, 1):
            x, y = calibration.pixel_vers_base(cal, o["pixel"]["u"], o["pixel"]["v"])
            taille = "grand" if o["aire_px"] > mediane * 1.15 else ("petit" if o["aire_px"] < mediane * 0.85 else "moyen")
            cubes.append({
                "id": f"C{i}", "couleur": o["couleur"], "taille": taille,
                "x": round(x, 3), "y": round(y, 3),
                "pixel": (round(o["pixel"]["u"]), round(o["pixel"]["v"])),
                "aire_px": o["aire_px"], "rgb": o.get("rgb"),
            })
        for i, o in enumerate(brutes["plateaux"], 1):
            x, y = calibration.pixel_vers_base(cal, o["pixel"]["u"], o["pixel"]["v"])
            plateaux.append({
                "id": f"P{i}", "couleur": o["couleur"],
                "x": round(x, 3), "y": round(y, 3),
                "pixel": (round(o["pixel"]["u"]), round(o["pixel"]["v"])),
                "aire_px": o["aire_px"], "rgb": o.get("rgb"),
            })
        # ordre gauche -> droite (y ouest-est à l'écran : u croissant)
        cubes.sort(key=lambda c: c["pixel"][0])
        plateaux.sort(key=lambda p: p["pixel"][0])
        for i, c in enumerate(cubes, 1):
            c["id"] = f"C{i}"
        for i, p in enumerate(plateaux, 1):
            p["id"] = f"P{i}"
        scene = {"cubes": cubes, "plateaux": plateaux, "largeur_image": int(rgb.shape[1])}
        self.derniere_scene = scene
        return scene

    # ---------- actions ----------

    def _aller(self, x, y, z, essais: int = 3):
        """Déplace la pointe ; rejoue si la passerelle coupe (500) ou refuse."""
        r = {}
        for i in range(essais):
            try:
                r = self.sandbox.move_pose(x, y, z)
            except SandboxError as e:
                self.note("commande", f"move_pose x={x:.3f} y={y:.3f} z={z:.3f} -> coupure ({e})")
                time.sleep(1.0)
                continue
            if r.get("success"):
                break
            time.sleep(0.3)
        self.note("commande", f"move_pose x={x:.3f} y={y:.3f} z={z:.3f} -> {r.get('status')}", cible=[x, y, z])
        return r

    def _pincer(self, ouverture):
        r = self.sandbox.gripper(ouverture)
        self.note("commande", f"gripper {ouverture} -> {r.get('status', 'ok') if isinstance(r, dict) else 'ok'}")
        return r

    def _angle_pince(self):
        """Angle réel de l'articulation de pince (degrés).

        Sert de capteur de prise : pince fermée dans le vide elle revient à ~0,
        fermée sur un cube elle reste bloquée à quelques degrés.
        """
        try:
            return self.sandbox.joints().get("gripper")
        except SandboxError:
            return None

    def _descente_en_prise(self, x, y):
        """Descend jusqu'à ce que la pince morde : renvoie (z_atteint, pris)."""
        for z in (0.06, 0.04, 0.025, 0.015):
            try:
                r = self._aller(x, y, z)
            except SandboxError as e:
                self.note("commande", f"descente z={z:.3f} interrompue ({e})")
                continue
            if not r.get("success"):
                continue
            self._pincer(PINCE_FERMEE)
            time.sleep(0.8)
            angle = self._angle_pince()
            self.note(
                "verification",
                f"descente à z={z:.3f} : pince fermée à {angle:.1f}° " if angle is not None
                else f"descente à z={z:.3f} : pince fermée",
            )
            if angle is not None and angle > 3.0:
                self.note("verification", f"prise détectée (pince bloquée à {angle:.1f}° sur un objet)")
                return z, True
            # rien entre les mors : on rouvre et on descend plus bas
            self._pincer(PINCE_OUVERTE)
            time.sleep(0.4)
        return None, False

    def deplacer_pose(self, x, y, z):
        r = self._aller(x, y, z)
        return r

    def arreter(self):
        r = self.sandbox.stop()
        self.note("commande", "move/stop")
        return r

    def _reference(self):
        """Photographie la scène bras garé : sert de fond pour isoler la pince."""
        self.garer()
        time.sleep(0.5)
        rgb = self.sandbox.top_rgb()
        prof = self.sandbox.top_depth()
        return alignement.SceneDeReference.depuis_images(rgb, prof), rgb

    def _servo(self, reference) -> alignement.ServoVisuel:
        """Asservissement visuel : le modèle pixels -> mètres est mesuré à l'exécution."""
        if getattr(self, "_servo_courant", None) is None or getattr(self, "_servo_ref", None) is not reference:
            journal_texte = []
            self._servo_courant = alignement.ServoVisuel(self.sandbox, reference, journal=journal_texte)
            self._servo_journal = journal_texte
            self._servo_ref = reference
        return self._servo_courant

    def _viser(self, reference, cible_px, depart, z: float, tol_px: float = 9.0, iterations: int = 7):
        """Amène la pince sur la cible en pixels, en bouclant sur la mesure."""
        servo = self._servo(reference)
        avant = len(self._servo_journal)
        reussi, ecart_px, (x, y) = servo.viser(cible_px, depart, z, tol_px=tol_px, iterations=iterations)
        for ligne in self._servo_journal[avant:]:
            self.note("observation", ligne)
        return reussi, ecart_px, (x, y)

    def saisir_cube(self, cube_id: str) -> dict:
        sc = self.derniere_scene or self.scene()
        cube = next((c for c in sc["cubes"] if c["id"] == cube_id), None)
        if not cube:
            return {"ok": False, "erreur": f"cube {cube_id} inconnu"}
        x, y = cube["x"], cube["y"]

        reference, rgb_reference = self._reference()
        cible_px = vision.pixel_objet_proche(
            rgb_reference, cube.get("rgb", [200, 0, 0]), cube["pixel"][0], cube["pixel"][1]
        )
        if cible_px is None:
            cible_px = (float(cube["pixel"][0]), float(cube["pixel"][1]))
        self.note("observation", f"cible {cube_id} ({cube['couleur']}) repérée au pixel ({cible_px[0]:.0f}, {cible_px[1]:.0f})")

        self._pincer(PINCE_OUVERTE)
        z_align = float(self.calibration.get("z_calib", 0.10))
        self._aller(x, y, z_align)
        aligne, ecart, (x, y) = self._viser(reference, cible_px, (x, y), z_align)
        self.note(
            "verification",
            f"alignement sur {cube_id} : {'ok' if aligne else 'approximatif'}"
            f"{', écart %.0f px' % ecart if ecart is not None else ''}"
            f", position corrigée x={x:.3f} y={y:.3f}",
        )

        z_pris, pris = self._descente_en_prise(x, y)
        self._aller(x, y, Z_HAUT)
        # contrôle final par la vision : le cube a-t-il quitté sa place ?
        apres = self.scene()
        encore = any(
            c["couleur"] == cube["couleur"] and abs(c["x"] - cube["x"]) < 0.045 and abs(c["y"] - cube["y"]) < 0.045
            for c in apres["cubes"]
        )
        self.tenu = cube_id if (pris and not encore) else None
        self.note(
            "verification",
            f"après saisie de {cube_id} : pince {'refermée sur un objet' if pris else 'refermée dans le vide'}"
            f", cube {'encore vu sur place' if encore else 'déplacé'}",
        )
        return {"ok": self.tenu is not None, "cube": cube, "tenu": self.tenu}

    def deposer_au_point(self, x=None, y=None, plateau_id=None) -> dict:
        sc = self.derniere_scene or self.scene()
        if plateau_id:
            p = next((p for p in sc["plateaux"] if p["id"] == plateau_id), None)
            if not p:
                return {"ok": False, "erreur": f"plateau {plateau_id} inconnu"}
            x, y = p["x"], p["y"]
            cible_px = (float(p["pixel"][0]), float(p["pixel"][1]))
            couleur_p = p.get("rgb") or p.get("couleur")
        else:
            cible_px = None
            couleur_p = None
        if x is None or y is None:
            return {"ok": False, "erreur": "point de depôt manquant"}

        reference = None
        if plateau_id and cible_px is not None:
            reference, rgb_reference = self._reference()
            # affiner la cible par la couleur du plateau dans l'image de référence
            if isinstance(couleur_p, list) and len(couleur_p) == 3:
                trouve = vision.pixel_objet_proche(rgb_reference, couleur_p, cible_px[0], cible_px[1], fenetre=180)
                if trouve:
                    cible_px = trouve

        self._aller(x, y, Z_HAUT)
        if reference is not None:
            z_align = float(self.calibration.get("z_calib", 0.10))
            self._aller(x, y, z_align)
            aligne, ecart, (x, y) = self._viser(reference, cible_px, (x, y), z_align, tol_px=14.0)
            self.note(
                "verification",
                f"alignement sur le dépôt : {'ok' if aligne else 'approximatif'}"
                f"{', écart %.0f px' % ecart if ecart is not None else ''}",
            )
        self._aller(x, y, Z_DEPOT)
        self._pincer(PINCE_OUVERTE)
        self._aller(x, y, Z_HAUT)

        apres = self.scene()
        proche = [c for c in apres["cubes"] if abs(c["x"] - x) < 0.07 and abs(c["y"] - y) < 0.07]
        self.note("verification", f"après dépôt en ({x:.3f}, {y:.3f}) : {len(proche)} cube(s) à cet endroit {[c['id'] + ' ' + c['couleur'] for c in proche]}")
        self.tenu = None
        return {"ok": bool(proche), "cubes_sur_place": proche}

    def charger_scenario(self, scenario_id: str):
        r = self.sandbox.load_scenario(scenario_id)
        self.note("commande", f"chargement scénario {scenario_id}")
        time.sleep(2)
        return r

    # ---------- outil -> fonction ----------

    def executer_outil(self, nom: str, args: dict) -> Any:
        if nom == "observer_scene":
            sc = self.scene()
            self.note("observation", f"{len(sc['cubes'])} cube(s), {len(sc['plateaux'])} plateau(x)")
            return sc
        if nom == "saisir_cube":
            return self.saisir_cube(args["cube_id"])
        if nom == "deposer_au_point":
            return self.deposer_au_point(args.get("x"), args.get("y"), args.get("plateau_id"))
        if nom == "deplacer_pose":
            return self.deplacer_pose(args["x"], args["y"], args["z"])
        if nom == "pincer":
            return self._pincer(args["ouverture"])
        if nom == "arreter":
            return self.arreter()
        if nom == "charger_scenario":
            return self.charger_scenario(args["scenario_id"])
        return {"erreur": f"outil inconnu {nom}"}

    # ---------- boucle LLM ----------

    def _llm(self, messages, tools):
        if not LLM_API_KEY:
            raise RuntimeError("LLM_API_KEY manquante : copie .env.example en .env et renseigne ta clé.")
        r = httpx.post(
            LLM_BASE_URL.rstrip("/") + "/chat/completions",
            headers={"Authorization": f"Bearer {LLM_API_KEY}", "Content-Type": "application/json"},
            json={"model": LLM_MODEL, "messages": messages, "tools": tools, "tool_choice": "auto", "temperature": 0.1},
            timeout=120,
        )
        r.raise_for_status()
        return r.json()["choices"][0]["message"]

    def discuter(self, consigne: str, max_tours: int = 12) -> str:
        """Un tour de conversation : l'agent répond (ou agit puis répond)."""
        self.note("utilisateur", consigne)
        self.messages.append({"role": "user", "content": consigne})
        for _ in range(max_tours):
            msg = self._llm(self.messages, TOOLS)
            self.messages.append(msg)
            appels = msg.get("tool_calls") or []
            if not appels:
                texte = (msg.get("content") or "").strip()
                self.note("reponse", texte)
                return texte
            for appel in appels:
                nom = appel["function"]["name"]
                try:
                    args = json.loads(appel["function"].get("arguments") or "{}")
                except json.JSONDecodeError:
                    args = {}
                try:
                    res = self.executer_outil(nom, args)
                except SandboxError as e:
                    res = {"ok": False, "erreur": str(e)}
                except Exception as e:  # noqa: BLE001
                    res = {"ok": False, "erreur": f"{type(e).__name__}: {e}"}
                self.messages.append({
                    "role": "tool", "tool_call_id": appel["id"], "content": json.dumps(res, ensure_ascii=False),
                })
        texte = "Je n'ai pas réussi à conclure dans le nombre d'étapes prévu."
        self.note("reponse", texte)
        return texte
