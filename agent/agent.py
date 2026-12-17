"""L'agent PAIPER : boucle observe -> decide (agent Oreus) -> agit -> verifie.

Le cerveau decisionnaire est l'agent Oreus (PAIPER-AGENT, cf. Oreus Studio),
appele via agent/iq/oreus_agent.py. Ce module ne decide rien : il percoit
la scene (agent/iq/perception.py + calibration), traduit les actions JSON
de l'agent en mouvements du bras (agent/iq/client.py), et journalise chaque
tour (observation / decision / commande / verification) pour le jury.

Precision de la pince : par defaut, asservissement visuel en boucle fermee
(agent/iq/alignement.py, porte depuis origin/yannis) : la pince est amenee
sur sa cible pixel en mesurant le jacobien a l'execution, puis la prise se
fait en descendant jusqu'a ce que la pince morde (angle de pince bloque).
Passer servo=False retombe sur le mouvement a position calculee (calibration).

Lancement du chat web :  python -m agent.server  puis http://127.0.0.1:8787
"""

from __future__ import annotations

import json
import os
import time
from typing import Any

from agent.iq import alignement, calibration, perception
from agent.iq.client import Sandbox, SandboxError
from agent.iq.oreus_agent import OreusAgent, OreusAgentError

# Hauteurs de travail (metres, repere base_link)
Z_HAUT = float(os.getenv("Z_HAUT", "0.22"))
Z_SAISIE = float(os.getenv("Z_SAISIE", "0.085"))
Z_DEPOT = float(os.getenv("Z_DEPOT", "0.105"))
# Pose de repos : le bras sort du champ de la camera du dessus, sinon il
# masque les plateaux et fausse la vision.
POSE_REPOS = (0.106, 0.0, 0.238)
# La pince s'ouvre en degres (0 a 94.9, cf. GripperTargetRequest)
PINCE_OUVERTE = float(os.getenv("PINCE_OUVERTE", "90.0"))
PINCE_FERMEE = float(os.getenv("PINCE_FERMEE", "0.0"))
# Descente en prise : paliers de z testes, de haut en bas
Z_DESCENTE = (0.06, 0.04, 0.025, 0.015)
ANGLE_PRISE = 3.0  # degres : pince bloquee sur un objet si gripper > ce seuil apres fermeture


class Agent:
    def __init__(self, sandbox: Sandbox | None = None, oreus: OreusAgent | None = None,
                 journal: list | None = None, servo: bool = True):
        self.sandbox = sandbox or Sandbox()
        self.oreus = oreus  # None = pas d'agent Oreus configure (mode test sans LLM)
        self.journal: list[dict[str, Any]] = journal if journal is not None else []
        self.derniere_scene: list[dict] = []
        self.tenu: str | None = None
        self.servo = servo
        self.calibration = (calibration.charger()
                            if os.path.exists(calibration.FICHIER) else None)
        self._servo_courant = None
        self._servo_ref = None
        self._servo_journal: list | None = None

    # ---------- journal ----------

    def note(self, genre: str, texte: str, **extra):
        self.journal.append({"t": time.time(), "genre": genre, "texte": texte, **extra})

    # ---------- perception ----------

    def garer(self):
        """Renvoie le bras en pose de repos pour degager la camera du dessus."""
        try:
            self.sandbox.move_pose(*POSE_REPOS)
        except Exception:  # noqa: BLE001
            pass

    def scene(self, garer: bool = True) -> list[dict]:
        """Photo du dessus -> table d'objets {id, kind, color, size, x, y, pixel, rgb}."""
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

    def _aller(self, x, y, z, essais: int = 3):
        """Deplace la pointe ; rejoue si la passerelle coupe (500) ou refuse."""
        r = {}
        for _ in range(essais):
            try:
                r = self.sandbox.move_pose(x, y, z)
            except SandboxError as e:
                self.note("commande", f"move_pose x={x:.3f} y={y:.3f} z={z:.3f} -> coupure ({e})")
                time.sleep(1.0)
                continue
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

    def _angle_pince(self):
        """Angle reel de l'articulation de pince (degres).

        Sert de capteur de prise : pince fermee dans le vide elle revient a ~0,
        fermee sur un cube elle reste bloquee a quelques degres.
        """
        try:
            return self.sandbox.joints().get("gripper")
        except SandboxError:
            return None

    def _descente_en_prise(self, x, y):
        """Descend jusqu'a ce que la pince morde : renvoie (z_atteint, pris)."""
        for z in Z_DESCENTE:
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
                f"descente a z={z:.3f} : pince fermee a {angle:.1f} deg" if angle is not None
                else f"descente a z={z:.3f} : pince fermee",
            )
            if angle is not None and angle > ANGLE_PRISE:
                self.note("verification", f"prise detectee (pince bloquee a {angle:.1f} deg sur un objet)")
                return z, True
            # rien entre les mors : on rouvre et on descend plus bas
            self._pincer(PINCE_OUVERTE)
            time.sleep(0.4)
        return None, False

    # ---------- asservissement visuel (servo) ----------

    def _reference(self):
        """Photographie la scene bras gare : sert de fond pour isoler la pince."""
        self.garer()
        time.sleep(0.5)
        _, rgb = self.sandbox.top_rgb()
        _, prof = self.sandbox.top_depth()
        return alignement.SceneDeReference.depuis_images(rgb, prof), rgb

    def _servo(self, reference) -> alignement.ServoVisuel:
        """Asservissement visuel : le modele pixels -> metres est mesure a l'execution."""
        if self._servo_courant is None or self._servo_ref is not reference:
            journal_texte: list = []
            self._servo_courant = alignement.ServoVisuel(self.sandbox, reference, journal=journal_texte)
            self._servo_journal = journal_texte
            self._servo_ref = reference
        return self._servo_courant

    def _viser(self, reference, cible_px, depart, z: float, tol_px: float = 9.0, iterations: int = 7):
        """Amene la pince sur la cible en pixels, en bouclant sur la mesure."""
        servo = self._servo(reference)
        avant = len(self._servo_journal)
        reussi, ecart_px, (x, y) = servo.viser(cible_px, depart, z, tol_px=tol_px, iterations=iterations)
        for ligne in self._servo_journal[avant:]:
            self.note("observation", ligne)
        return reussi, ecart_px, (x, y)

    def _z_alignement(self) -> float:
        return float(self.calibration.get("z_calib", 0.10)) if self.calibration else 0.10

    # ---------- actions haut niveau ----------

    def saisir_cube(self, cube_id: str) -> dict:
        cube = next((c for c in self.derniere_scene if c["id"] == cube_id), None)
        if not cube:
            return {"ok": False, "erreur": f"cube {cube_id} inconnu"}
        x, y = cube["x"], cube["y"]
        self._pincer(PINCE_OUVERTE)
        pris = False
        if self.servo:
            reference, rgb_reference = self._reference()
            cible_px = None
            if cube.get("rgb") and cube.get("pixel"):
                cible_px = perception.pixel_objet_proche(
                    rgb_reference, cube["rgb"], cube["pixel"][0], cube["pixel"][1])
            if cible_px is None and cube.get("pixel"):
                cible_px = (float(cube["pixel"][0]), float(cube["pixel"][1]))
            if cible_px is None:
                self.note("observation", f"cible {cube_id} sans pixel connu, on vise la position calibree")
            else:
                self.note("observation", f"cible {cube_id} ({cube['color']}) reperee au pixel ({cible_px[0]:.0f}, {cible_px[1]:.0f})")
            z_align = self._z_alignement()
            self._aller(x, y, z_align)
            if cible_px is not None:
                aligne, ecart, (x, y) = self._viser(reference, cible_px, (x, y), z_align)
                self.note(
                    "verification",
                    f"alignement sur {cube_id} : {'ok' if aligne else 'approximatif'}"
                    + (f", ecart {ecart:.0f} px" if ecart is not None else "")
                    + f", position corrigee x={x:.3f} y={y:.3f}",
                )
            _, pris = self._descente_en_prise(x, y)
            self._aller(x, y, Z_HAUT)
        else:
            self._aller(x, y, Z_HAUT)
            self._aller(x, y, Z_SAISIE)
            self._pincer(PINCE_FERMEE)
            pris = True
            self._aller(x, y, Z_HAUT)
        # controle final par la vision : le cube a-t-il quitte sa place ?
        apres = self.scene()
        encore = any(
            c["color"] == cube["color"]
            and abs(c["x"] - cube["x"]) < 0.045 and abs(c["y"] - cube["y"]) < 0.045
            for c in apres
        )
        self.tenu = cube_id if (pris and not encore) else None
        self.note(
            "verification",
            f"apres saisie de {cube_id} : pince {'refermee sur un objet' if pris else 'refermee dans le vide'}"
            f", cube {'encore vu sur place' if encore else 'deplace'}",
        )
        return {"ok": self.tenu is not None, "cube": cube, "tenu": self.tenu}

    def deposer_au_point(self, x=None, y=None, plateau_id=None) -> dict:
        cible_px = None
        if plateau_id:
            p = next((o for o in self.derniere_scene
                      if o["id"] == plateau_id and o["kind"] == "tray"), None)
            if not p:
                return {"ok": False, "erreur": f"plateau {plateau_id} inconnu"}
            x, y = p["x"], p["y"]
            if p.get("pixel"):
                cible_px = (float(p["pixel"][0]), float(p["pixel"][1]))
        if x is None or y is None:
            return {"ok": False, "erreur": "point de depot manquant"}

        if self.servo and plateau_id and cible_px is not None:
            reference, rgb_reference = self._reference()
            # affiner la cible par la couleur du plateau dans l'image de reference
            rgb_p = next(
                (o.get("rgb") for o in self.derniere_scene
                 if o["id"] == plateau_id and isinstance(o.get("rgb"), list)), None)
            if rgb_p and len(rgb_p) == 3:
                trouve = perception.pixel_objet_proche(
                    rgb_reference, rgb_p, cible_px[0], cible_px[1], fenetre=180)
                if trouve:
                    cible_px = trouve
            self._aller(x, y, Z_HAUT)
            z_align = self._z_alignement()
            self._aller(x, y, z_align)
            aligne, ecart, (x, y) = self._viser(reference, cible_px, (x, y), z_align, tol_px=14.0)
            self.note(
                "verification",
                f"alignement sur le depot : {'ok' if aligne else 'approximatif'}"
                + (f", ecart {ecart:.0f} px" if ecart is not None else ""),
            )
        else:
            self._aller(x, y, Z_HAUT)
        self._aller(x, y, Z_DEPOT)
        self._pincer(PINCE_OUVERTE)
        self._aller(x, y, Z_HAUT)
        apres = self.scene()
        proche = [c for c in apres if abs(c["x"] - x) < 0.07 and abs(c["y"] - y) < 0.07]
        self.note("verification",
                  f"apres depot en ({x:.3f}, {y:.3f}) : {len(proche)} cube(s) a cet endroit "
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
        self.note("commande", f"chargement scenario {scenario_id}")
        time.sleep(2)
        return r

    # ---------- action JSON de l'agent Oreus -> execution ----------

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
        """Boucle complete pilotee par l'agent Oreus : un tour = une action."""
        if self.oreus is None:
            raise RuntimeError(
                "Agent Oreus non configure : renseigne OREUS_API_KEY et OREUS_AGENT_ID "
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
            echec = None if ok else resultat.get("erreur", "echec")
        texte = "Je n'ai pas reussi a conclure dans le nombre d'etapes prevu."
        self.note("reponse", texte)
        return texte
