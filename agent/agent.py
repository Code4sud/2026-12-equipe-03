"""L'agent PAIPER : boucle observe -> décide (agent Oreus) -> agit -> vérifie.

Le cerveau décisionnel est l'agent Oreus (PAIPER-AGENT, cf. Oreus Studio),
appelé via agent/iq/oreus_agent.py. Ce module ne décide rien : il perçoit
la scène (agent/iq/perception.py + calibration), traduit les actions JSON
de l'agent en mouvements du bras (agent/iq/client.py), et journalise chaque
tour (observation / décision / commande / vérification) pour le jury.

Lancement du chat web :  python -m agent.server  puis http://127.0.0.1:8787
"""

from __future__ import annotations

import json
import os
import time
from typing import Any

from agent.iq import calibration, perception
from agent.iq.client import Sandbox, SandboxError
from agent.iq.oreus_agent import OreusAgent, OreusAgentError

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


class Agent:
    def __init__(self, sandbox: Sandbox | None = None, oreus: OreusAgent | None = None,
                 journal: list | None = None):
        self.sandbox = sandbox or Sandbox()
        self.oreus = oreus  # None = pas d'agent Oreus configuré (mode test sans LLM)
        self.journal: list[dict[str, Any]] = journal if journal is not None else []
        self.derniere_scene: list[dict] = []
        self.tenu: str | None = None
        self.calibration = (calibration.charger()
                            if os.path.exists(calibration.FICHIER) else None)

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

    def scene(self, garer: bool = True) -> list[dict]:
        """Photo du dessus -> table d'objets {id, kind, color, size, x, y}."""
        if garer:
            self.garer()
            time.sleep(0.4)
        _, rgb = self.sandbox.top_rgb()
        _, prof = self.sandbox.top_depth()
        if self.calibration is None:
            raise RuntimeError(
                "Calibration absente : lance `python -m agent.iq.calibration` une fois.")
        objets = perception.scene_table(rgb, prof, self.calibration)
        self.derniere_scene = objets
        self.note("observation", f"{len(objets)} objet(s) vus")
        return objets

    # ---------- actions ----------

    def _aller(self, x, y, z, essais: int = 2):
        """Déplace la pointe ; réessaie une fois si la planification échoue."""
        r = {}
        for _ in range(essais):
            r = self.sandbox.move_pose(x, y, z)
            if r.get("success"):
                break
            time.sleep(0.3)
        self.note("commande", f"move_pose x={x:.3f} y={y:.3f} z={z:.3f} -> {r.get('status')}",
                  cible=[x, y, z])
        return r

    def _pincer(self, ouverture):
        r = self.sandbox.move_gripper(ouverture)
        self.note("commande", f"gripper {ouverture} -> {r.get('status', 'ok')}")
        return r

    def saisir_cube(self, cube_id: str) -> dict:
        cube = next((c for c in self.derniere_scene if c["id"] == cube_id), None)
        if not cube:
            return {"ok": False, "erreur": f"cube {cube_id} inconnu"}
        x, y = cube["x"], cube["y"]
        self._pincer(PINCE_OUVERTE)
        self._aller(x, y, Z_HAUT)
        self._aller(x, y, Z_SAISIE)
        self._pincer(PINCE_FERMEE)
        self._aller(x, y, Z_HAUT)
        apres = self.scene()
        encore = any(c["color"] == cube["color"]
                     and abs(c["x"] - x) < 0.03 and abs(c["y"] - y) < 0.03 for c in apres)
        self.tenu = cube_id if not encore else None
        self.note("verification",
                  f"après saisie de {cube_id} : "
                  f"{'cube encore vu sur place (échec)' if encore else 'cube saisi'}")
        return {"ok": not encore, "cube": cube, "tenu": self.tenu}

    def deposer_au_point(self, x=None, y=None, plateau_id=None) -> dict:
        if plateau_id:
            p = next((o for o in self.derniere_scene
                      if o["id"] == plateau_id and o["kind"] == "tray"), None)
            if not p:
                return {"ok": False, "erreur": f"plateau {plateau_id} inconnu"}
            x, y = p["x"], p["y"]
        if x is None or y is None:
            return {"ok": False, "erreur": "point de dépôt manquant"}
        self._aller(x, y, Z_HAUT)
        self._aller(x, y, Z_DEPOT)
        self._pincer(PINCE_OUVERTE)
        self._aller(x, y, Z_HAUT)
        apres = self.scene()
        proche = [c for c in apres if abs(c["x"] - x) < 0.05 and abs(c["y"] - y) < 0.05]
        self.note("verification",
                  f"après dépôt en ({x:.3f}, {y:.3f}) : {len(proche)} cube(s) à cet endroit "
                  f"{[c['id'] + ' ' + c['color'] for c in proche]}")
        self.tenu = None
        return {"ok": bool(proche), "cubes_sur_place": proche}

    def deplacer_pose(self, x, y, z):
        return self._aller(x, y, z)

    def arreter(self):
        r = self.sandbox.stop()
        self.note("commande", "move/stop")
        return r

    def charger_scenario(self, scenario_id: str):
        r = self.sandbox.load_scenario(scenario_id)
        self.note("commande", f"chargement scénario {scenario_id}")
        time.sleep(2)
        return r

    # ---------- action JSON de l'agent Oreus -> exécution ----------

    def executer_action(self, action: dict) -> dict:
        nom = action.get("action")
        self.note("decision", json.dumps(action, ensure_ascii=False))
        try:
            if nom == "grasp":
                return self.saisir_cube(action["object"])
            if nom == "place":
                return self.deposer_au_point(plateau_id=action["destination"])
            if nom == "verify":
                return {"ok": True, "observation": self.scene()}
            if nom == "ask":
                return {"ok": True, "question": action.get("question", "")}
            if nom == "done":
                return {"ok": True, "explication": action.get("explanation", "")}
            if nom == "impossible":
                return {"ok": False, "explication": action.get("explanation", "")}
            return {"ok": False, "erreur": f"action inconnue {nom}"}
        except SandboxError as e:
            return {"ok": False, "erreur": str(e)}
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "erreur": f"{type(e).__name__}: {e}"}

    # ---------- boucle principale ----------

    def discuter(self, consigne: str, max_tours: int = 12) -> str:
        """Boucle complète pilotée par l'agent Oreus : un tour = une action."""
        if self.oreus is None:
            raise RuntimeError(
                "Agent Oreus non configuré : renseigne OREUS_API_KEY et OREUS_AGENT_ID "
                "dans agent/iq/.env (cf. agent/iq/oreus_agent.py).")
        self.note("utilisateur", consigne)
        echec = None
        for _ in range(max_tours):
            action = self.oreus.decide(consigne, self.scene(), held=self.tenu, failure=echec)
            if action["action"] in ("done", "ask", "impossible"):
                texte = action.get("explanation") or action.get("question", "")
                self.note("reponse", texte)
                return texte
            resultat = self.executer_action(action)
            ok = bool(resultat.get("ok"))
            self.oreus.record_result(ok, json.dumps(resultat, ensure_ascii=False)[:500])
            echec = None if ok else resultat.get("erreur", "échec")
        texte = "Je n'ai pas réussi à conclure dans le nombre d'étapes prévu."
        self.note("reponse", texte)
        return texte
