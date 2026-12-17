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

from agent import calibration, vision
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
                "aire_px": o["aire_px"],
            })
        for i, o in enumerate(brutes["plateaux"], 1):
            x, y = calibration.pixel_vers_base(cal, o["pixel"]["u"], o["pixel"]["v"])
            plateaux.append({
                "id": f"P{i}", "couleur": o["couleur"],
                "x": round(x, 3), "y": round(y, 3),
                "pixel": (round(o["pixel"]["u"]), round(o["pixel"]["v"])),
                "aire_px": o["aire_px"],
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

    def _aller(self, x, y, z, essais: int = 2):
        """Déplace la pointe ; réessaie une fois si la planification échoue."""
        r = {}
        for i in range(essais):
            r = self.sandbox.move_pose(x, y, z)
            if r.get("success"):
                break
            time.sleep(0.3)
        self.note("commande", f"move_pose x={x:.3f} y={y:.3f} z={z:.3f} -> {r.get('status')}", cible=[x, y, z])
        return r

    def _pincer(self, ouverture):
        r = self.sandbox.gripper(ouverture)
        self.note("commande", f"gripper {ouverture} -> {r.get('status', 'ok') if isinstance(r, dict) else 'ok'}")
        return r

    def deplacer_pose(self, x, y, z):
        r = self._aller(x, y, z)
        return r

    def arreter(self):
        r = self.sandbox.stop()
        self.note("commande", "move/stop")
        return r

    def saisir_cube(self, cube_id: str) -> dict:
        sc = self.derniere_scene or self.scene()
        cube = next((c for c in sc["cubes"] if c["id"] == cube_id), None)
        if not cube:
            return {"ok": False, "erreur": f"cube {cube_id} inconnu"}
        x, y = cube["x"], cube["y"]
        self._pincer(PINCE_OUVERTE)
        self._aller(x, y, Z_HAUT)
        self._aller(x, y, Z_SAISIE)
        self._pincer(PINCE_FERMEE)
        self._aller(x, y, Z_HAUT)
        apres = self.scene()
        encore = any(c["couleur"] == cube["couleur"] and abs(c["x"] - x) < 0.03 and abs(c["y"] - y) < 0.03 for c in apres["cubes"])
        self.tenu = cube_id if not encore else None
        self.note("verification", f"après saisie de {cube_id} : {'cube encore vu sur place (échec)' if encore else 'cube déplacé (saisi)'}")
        return {"ok": not encore, "cube": cube, "tenu": self.tenu}

    def deposer_au_point(self, x=None, y=None, plateau_id=None) -> dict:
        sc = self.derniere_scene or self.scene()
        if plateau_id:
            p = next((p for p in sc["plateaux"] if p["id"] == plateau_id), None)
            if not p:
                return {"ok": False, "erreur": f"plateau {plateau_id} inconnu"}
            x, y = p["x"], p["y"]
        if x is None or y is None:
            return {"ok": False, "erreur": "point de depôt manquant"}
        self._aller(x, y, Z_HAUT)
        self._aller(x, y, Z_DEPOT)
        self._pincer(PINCE_OUVERTE)
        self._aller(x, y, Z_HAUT)
        apres = self.scene()
        proche = [c for c in apres["cubes"] if abs(c["x"] - x) < 0.05 and abs(c["y"] - y) < 0.05]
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
