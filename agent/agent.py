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

import numpy as np
from scipy import ndimage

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
PINCE_DEMI_OUVERT = float(os.getenv("PINCE_DEMI_OUVERT", "45.0"))
PINCE_FERMEE = float(os.getenv("PINCE_FERMEE", "0.0"))
# Descente en prise : la hauteur vient de la CAMERA DE PROFONDEUR (deux images
# confirmees, cf. perception.profondeur_confirmee / plan_local) : la pince ne
# descend jamais jusqu'a une hauteur non mesuree. Les paliers ne servent que
# de REPLI quand la profondeur n'est pas exploitable.
Z_DESCENTE = (0.06, 0.04, 0.025, 0.015)  # repli uniquement
Z_PRISE_FACTOR = 0.55                     # on mord a ~55% de la hauteur du cube
Z_PRISE_MIN = 0.012                       # seuil bas : on s'arrete avant d'ecraser le plan
Z_PRISE_MAX = 0.055
ECART_PLAN_MM = 30.0    # au-dela, la lecture n'est pas celle du plan local
H_MIN_OBJET_MM = 5.0    # sous cette hauteur, il n'y a pas d'objet sous la pince
ANGLE_PRISE = 3.0  # degres : pince bloquee sur un objet si gripper > ce seuil apres fermeture

# Double controle de la pince avant fermeture/ouverture : pose commandee vs pose reelle
SEUIL_POSE_M = 0.008      # ecart maximal accepte en x/y (m)
SEUIL_POSE_Z_M = 0.012    # ecart maximal accepte en z (m)
SEUIL_POSE_ESSAIS = 2     # re-approches avant de refuser la commande de pince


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
            r = self.sandbox.move_pose(*POSE_REPOS, max_wait=20.0)
            if r.get("success"):
                self.note("commande", f"pose de repos -> {r.get('status', 'ok')}")
                return True
            self.note("commande", f"pose de repos refusee -> {r.get('status', 'erreur')}")
            return False
        except Exception as e:  # noqa: BLE001
            self.note("commande", f"pose de repos indisponible -> {type(e).__name__}: {e}")
            return False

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
                r = self.sandbox.move_pose(x, y, z, max_wait=20.0)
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
        r = self.sandbox.move_gripper(ouverture, max_wait=10.0)
        self.note("commande", f"gripper {ouverture} -> {r.get('status', 'ok')}")
        return r

    def _fermer_et_confirmer(self) -> tuple[bool, float | None]:
        """Command close, wait briefly, and require repeated blocked-angle evidence."""
        fermeture = self._pincer(PINCE_FERMEE)
        if not fermeture.get("success"):
            self.note("verification", "fermeture refusee par la sandbox")
            return False, None

        angles = []
        for _ in range(5):
            time.sleep(0.25)
            angle = self._angle_pince()
            if angle is not None:
                angles.append(float(angle))

        if not angles:
            self.note("verification", "fermeture sans lecture d'angle exploitable")
            return False, None
        angle = max(angles)
        pris = angle > ANGLE_PRISE
        echantillons = ",".join(f"{v:.1f}" for v in angles)
        self.note(
            "verification",
            f"fermeture stabilisee : angles [{echantillons}] deg, "
            f"prise {'confirmees' if pris else 'non detectee'}",
        )
        return pris, angle

    def _cube_dans_cam_pince(self, cube: dict) -> tuple[float, float, float] | None:
        """Find the target cube in the gripper camera and return (u, v, area)."""
        try:
            _, rgb = self.sandbox.gripper_rgb()
        except Exception:  # noqa: BLE001
            return None
        rgb = np.asarray(rgb)
        if rgb.ndim != 3 or rgb.shape[2] < 3:
            return None

        teinte, saturation, _ = perception.rgb_to_hsv01(rgb)
        couleur = cube.get("color")
        if couleur in perception.FAMILLES:
            masque = (saturation > 0.25) & perception.FAMILLES[couleur](teinte)
        else:
            cible = np.asarray(cube.get("rgb", [0, 0, 0]), dtype=int)
            masque = (np.abs(rgb.astype(int) - cible).sum(axis=2) < 90)

        labels, count = ndimage.label(masque)
        if count == 0:
            return None
        h, w = rgb.shape[:2]
        centre = np.array([w / 2.0, h / 2.0])
        meilleur = None
        meilleure_distance = float("inf")
        for i in range(1, count + 1):
            ys, xs = np.nonzero(labels == i)
            aire = len(xs)
            if aire < 25:
                continue
            u = float(xs.mean())
            v = float(ys.mean())
            distance = float(np.linalg.norm(np.array([u, v]) - centre))
            if distance < meilleure_distance:
                meilleure_distance = distance
                meilleur = (u, v, float(aire))
        return meilleur

    def _centrer_cube_dans_pince(self, cube: dict, x: float, y: float, z: float,
                                 iterations: int = 3) -> tuple[bool, float, float]:
        """Center the cube in the gripper camera using small measured pose corrections."""
        pas = 0.012
        J_inv = None
        x_min, x_max = 0.12, 0.30
        y_min, y_max = -0.20, 0.20
        for i in range(iterations):
            detection = self._cube_dans_cam_pince(cube)
            if detection is None:
                self.note("verification",
                          f"camera pince : cube {cube['id']} non detecte (iteration {i + 1})")
                return False, x, y
            u, v, aire = detection
            _, rgb = self.sandbox.gripper_rgb()
            h, w = np.asarray(rgb).shape[:2]

            # The cube must be in the central grip corridor and in the foreground
            # portion of the gripper image, not merely somewhere in the camera frame.
            dans_corridor = (0.25 * w <= u <= 0.75 * w
                             and 0.35 * h <= v <= 0.80 * h)
            ecart = float(np.hypot(u - w / 2.0, v - h / 2.0))
            if dans_corridor and ecart <= 0.12 * min(w, h):
                self.note("verification",
                          f"camera pince : {cube['id']} centre ({u:.0f}, {v:.0f}), "
                          f"corridor valide, aire {aire:.0f}px")
                return True, x, y

            # Measure the local pixel-to-pose Jacobian once, then use it to correct.
            if i == 0:
                p0 = detection
                if not (x_min <= x + pas <= x_max):
                    self.note("verification", "camera pince : correction x hors zone sûre")
                    return False, x, y
                if not self._aller(x + pas, y, z).get("success"):
                    return False, x, y
                px = self._cube_dans_cam_pince(cube)
                if px is None:
                    return False, x, y
                if not self._aller(x, y, z).get("success"):
                    return False, x, y
                if not (y_min <= y + pas <= y_max):
                    self.note("verification", "camera pince : correction y hors zone sûre")
                    return False, x, y
                if not self._aller(x, y + pas, z).get("success"):
                    return False, x, y
                py = self._cube_dans_cam_pince(cube)
                if py is None:
                    return False, x, y
                if not self._aller(x, y, z).get("success"):
                    return False, x, y

                J = np.array([
                    [(px[0] - p0[0]) / pas, (py[0] - p0[0]) / pas],
                    [(px[1] - p0[1]) / pas, (py[1] - p0[1]) / pas],
                ], dtype=float)
                if abs(float(np.linalg.det(J))) < 1e-3:
                    self.note("verification", "camera pince : jacobien local degenerate")
                    return False, x, y
                J_inv = np.linalg.inv(J)
            else:
                if J_inv is None:
                    return False, x, y

            erreur = np.array([w / 2.0 - u, h / 2.0 - v])
            delta = J_inv @ erreur
            norme = float(np.linalg.norm(delta))
            if norme > 0.025:
                delta *= 0.025 / norme
            x = min(x_max, max(x_min, x + float(delta[0])))
            y = min(y_max, max(y_min, y + float(delta[1])))
            if np.linalg.norm([x - 0.12, y - y_min]) < 0.005:
                self.note("verification", "camera pince : correction approche d'un bord sûr")
            if not self._aller(x, y, z).get("success"):
                return False, x, y
        detection = self._cube_dans_cam_pince(cube)
        return False, x, y

    def _angle_pince(self):
        """Angle reel de l'articulation de pince (degres).

        Sert de capteur de prise : pince fermee dans le vide elle revient a ~0,
        fermee sur un cube elle reste bloquee a quelques degres.
        """
        try:
            return self.sandbox.joints().get("gripper")
        except SandboxError:
            return None

    # ---------- double controle de la pince ----------

    def _pose_reelle(self):
        """Pose reelle (x, y, z) de la pince, ou None si illisible.

        Lue sur la sandbox elle-meme : c'est la position REELLE qui est
        comparee a la position commandee, jamais la commande prise pour faite.
        """
        try:
            p = self.sandbox.pose()
        except Exception:  # noqa: BLE001
            return None
        if not isinstance(p, dict) or not all(k in p for k in ("x", "y", "z")):
            return None
        try:
            return {"x": float(p["x"]), "y": float(p["y"]), "z": float(p["z"])}
        except (TypeError, ValueError):
            return None

    def _pince_confirmee(self, x, y, z, etape: str, strict: bool = True) -> bool:
        """Pose reelle de la pince verifiee juste avant une commande de pince.

        Compare (x, y, z) commandes a la pose reellement atteinte, re-approche
        tant que l'ecart depasse le seuil, journalise chaque controle.
        strict=True (fermeture sur un cube) : sans confirmation, la fermeture
        est REFUSEE, jamais de prise dans le vide sur une pose non verifiee.
        strict=False (relachement du cube en main) : avertissement journalise,
        mais on ne reste pas bloque avec un cube ferme au bout de la pince.
        """
        for essai in range(SEUIL_POSE_ESSAIS + 1):
            pos = self._pose_reelle()
            if pos is not None:
                ex = abs(pos["x"] - x)
                ey = abs(pos["y"] - y)
                ez = abs(pos["z"] - z)
                if ex <= SEUIL_POSE_M and ey <= SEUIL_POSE_M and ez <= SEUIL_POSE_Z_M:
                    self.note(
                        "verification",
                        f"{etape}: pose reelle ({pos['x']:.3f}, {pos['y']:.3f}, {pos['z']:.3f}) "
                        f"controlee, ecart {ex*1000:.1f}/{ey*1000:.1f}/{ez*1000:.1f} mm -> validee",
                    )
                    return True
                self.note(
                    "verification",
                    f"{etape}: pose reelle ({pos['x']:.3f}, {pos['y']:.3f}, {pos['z']:.3f}) "
                    f"!= cible ({x:.3f}, {y:.3f}, {z:.3f}) -> re-approche {essai + 1}",
                )
            else:
                self.note("verification", f"{etape}: pose reelle illisible -> re-approche {essai + 1}")
            if essai < SEUIL_POSE_ESSAIS:
                # re-approche puis on re-contrôle (la boucle tourne une fois de
                # plus : la dernière correction est BIEN re-vérifiée)
                self._aller(x, y, z)
                time.sleep(0.4)
        if strict:
            self.note("verification",
                      f"{etape}: pose reelle toujours non confirmee -> commande de pince REFUSEE")
            return False
        self.note("verification",
                  f"{etape}: pose reelle non confirmee apres {SEUIL_POSE_ESSAIS} re-approches "
                  f"-> relachement quand meme (cube en main)")
        return True

    # ---------- hauteur de prise depuis la camera de profondeur ----------

    def _mesure_profondeur(self, cible_px):
        """(hauteur_objet_mm, plan_mm) confirmes sous la cible, ou (None, None).

        La carte de profondeur est frequemment fausse : deux images
        independantes doivent coïncider, le plan local autour du cube doit
        rester concordant, les bornes physiques doivent tenir. Tout ecart ->
        lecture rejetee, la descente ne retombe alors QUE sur un repli clair.
        A appeler le bras GARE (hors du champ) sinon la pince elle-meme
        pollue la lecture.
        """
        if not cible_px:
            return None, None
        u, v = float(cible_px[0]), float(cible_px[1])
        try:
            _, prof_a = self.sandbox.top_depth()
            time.sleep(0.2)
            _, prof_b = self.sandbox.top_depth()
        except Exception:  # noqa: BLE001
            self.note("observation", "camera de profondeur injoignable -> hauteur non mesuree")
            return None, None
        sommet = perception.profondeur_confirmee(prof_a, prof_b, u, v)
        plan = perception.plan_local(prof_a, prof_b, u, v)
        if sommet is None or plan is None:
            self.note("observation",
                      "lecture de profondeur rejetee (images discordantes, pixels invalides "
                      "ou dispersion forte) -> hauteur non mesuree")
            return None, None
        h_mm = plan - sommet
        if h_mm < -ECART_PLAN_MM:
            self.note("observation",
                      f"lecture incoherente : sommet {sommet:.0f}mm sous le plan "
                      f"{plan:.0f}mm -> hauteur non exploitable")
            return None, None
        h_mm = max(0.0, h_mm)
        self.note("observation",
                  f"profondeur confirmee (2 images coherentes) : sommet objet {sommet:.0f}mm, "
                  f"plan local {plan:.0f}mm -> hauteur d'objet {h_mm:.0f}mm")
        return h_mm, plan

    def _descente_en_prise(self, x, y, cible_px=None, h_mm=None):
        """Descend jusqu'a ce que la pince morde : renvoie (z_atteint, pris).

        La hauteur de fermeture vient de la CAMERA DE PROFONDEUR (lecture
        doublee et controlee) : la pince ne descend jamais jusqu'a une hauteur
        inventee. Sans lecture exploitable, la saisie echoue clairement.
        Avant chaque fermeture la pose reelle de la pince est verifiee.
        """
        if h_mm is None:
            self.note("verification", "saisie refusee : profondeur exploitable indisponible")
            return None, False
        if h_mm < H_MIN_OBJET_MM:
            self.note("observation",
                      f"profondeur confirmee : RIEN sous la cible (hauteur {h_mm:.0f}mm "
                      f"< {H_MIN_OBJET_MM:.0f}mm) -> pas de fermeture dans le vide")
            return None, False
        z_cible = h_mm / 1000.0 * Z_PRISE_FACTOR
        z_cible = min(Z_PRISE_MAX, max(Z_PRISE_MIN, z_cible))
        self.note("observation",
                  f"hauteur de prise issue de la profondeur : z={z_cible:.3f} m "
                  f"({h_mm:.0f}mm d'objet, mors a {Z_PRISE_FACTOR:.0%} de sa hauteur)")
        self._aller(x, y, Z_HAUT)  # approche par le haut, jamais en diagonale
        try:
            r = self._aller(x, y, z_cible)
        except SandboxError as e:
            self.note("commande", f"descente z={z_cible:.3f} interrompue ({e})")
            return None, False
        if not r.get("success"):
            self.note("verification", "saisie refusee : descente non confirmee")
            return None, False
        if not self._pince_confirmee(x, y, z_cible, f"avant fermeture (z={z_cible:.3f})"):
            return None, False
        pris, angle = self._fermer_et_confirmer()
        self.note("verification",
                  f"descente a z={z_cible:.3f} : prise "
                  f"{'detectee' if pris else 'non detectee'}"
                  f"{f' ({angle:.1f} deg)' if angle is not None else ''}")
        if pris:
            self.note("verification", f"prise detectee (pince bloquee a {angle:.1f} deg sur un objet)")
            return z_cible, True
        self._pincer(PINCE_OUVERTE)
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

    def _saisir_cube_impl(self, cube_id: str) -> dict:
        cube = next((c for c in self.derniere_scene if c["id"] == cube_id), None)
        if not cube:
            return {"ok": False, "erreur": f"cube {cube_id} inconnu"}
        x, y = cube["x"], cube["y"]
        if not (0.12 <= x <= 0.30 and -0.20 <= y <= 0.20):
            self.note("verification",
                      f"cube {cube_id} hors zone atteignable sûre "
                      f"({x:.3f}, {y:.3f})")
            return {"ok": False,
                    "erreur": f"cube {cube_id} hors zone atteignable sûre"}
        # Both fingers use the same intermediate gripper angle; this leaves
        # symmetric clearance around the cube instead of approaching fully open.
        self._pincer(PINCE_DEMI_OUVERT)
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
                self.note("verification", f"cible {cube_id} sans pixel connu : saisie refusee")
                return {"ok": False, "erreur": f"pixel de {cube_id} indisponible"}
            else:
                self.note("observation", f"cible {cube_id} ({cube['color']}) reperee au pixel ({cible_px[0]:.0f}, {cible_px[1]:.0f})")
            z_align = self._z_alignement()
            if not self._aller(x, y, z_align).get("success"):
                return {"ok": False, "erreur": "approche d'alignement non confirmee"}
            if cible_px is not None:
                aligne, ecart, (x, y) = self._viser(reference, cible_px, (x, y), z_align)
                self.note(
                    "verification",
                    f"alignement sur {cube_id} : {'ok' if aligne else 'refuse'}"
                    + (f", ecart {ecart:.0f} px" if ecart is not None else "")
                    + f", position corrigee x={x:.3f} y={y:.3f}",
                )
                if not aligne:
                    self._pincer(PINCE_OUVERTE)
                    return {"ok": False, "erreur": f"alignement sur {cube_id} non confirme"}
            # le bras est encore dans le champ : on regarde la profondeur hors
            # du champ (bras gare) pour ne pas mesurer la pince au lieu du cube
            h_mm = None
            cible_ref = None
            if cible_px is not None:
                self.garer()
                time.sleep(0.5)
                reference2, rgb_reference2 = self._reference()
                if cube.get("rgb"):
                    cible_ref = perception.pixel_objet_proche(
                        rgb_reference2, cube["rgb"], cible_px[0], cible_px[1]) or cible_px
                h_mm, _ = self._mesure_profondeur(cible_ref)
            self._aller(x, y, z_align)
            centre, x, y = self._centrer_cube_dans_pince(cube, x, y, Z_SAISIE)
            if not centre:
                self._pincer(PINCE_OUVERTE)
                return {"ok": False, "erreur": f"cube {cube_id} non centre dans la camera pince"}
            _, pris = self._descente_en_prise(x, y, cible_px=cible_ref or cible_px, h_mm=h_mm)
            self._aller(x, y, Z_HAUT)
        else:
            if not self._aller(x, y, Z_HAUT).get("success"):
                return {"ok": False, "erreur": "remontee vers pose haute non confirmee"}
            if not self._aller(x, y, Z_SAISIE).get("success"):
                return {"ok": False, "erreur": "approche de saisie non confirmee"}
            centre, x, y = self._centrer_cube_dans_pince(cube, x, y, Z_SAISIE)
            if not centre:
                self._pincer(PINCE_OUVERTE)
                return {"ok": False, "erreur": f"cube {cube_id} non centre dans la camera pince"}
            # double controle strict : pas de fermeture sans pose reelle confirmee
            pris = self._pince_confirmee(x, y, Z_SAISIE, f"avant fermeture (z={Z_SAISIE:.3f})")
            if pris:
                pris, angle = self._fermer_et_confirmer()
                self.note("verification",
                          f"apres fermeture : pince a {angle if angle is not None else '?'} deg "
                          f"-> prise confirmee {pris}")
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

    def saisir_cube(self, cube_id: str) -> dict:
        """Execute one grasp attempt, then always leave the arm at its default pose."""
        try:
            return self._saisir_cube_impl(cube_id)
        finally:
            self.garer()

    def _deposer_au_point_impl(self, x=None, y=None, plateau_id=None) -> dict:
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
                f"alignement sur le depot : {'ok' if aligne else 'refuse'}"
                + (f", ecart {ecart:.0f} px" if ecart is not None else ""),
            )
            if not aligne:
                return {"ok": False, "erreur": "alignement sur le depot non confirme"}
        else:
            self._aller(x, y, Z_HAUT)
        # Hauteur de depot : Z_DEPOT est la hauteur du PLAN DE TRAVAIL (z=0 en
        # base_link), la profondeur (distance camera -> sol, ~700mm) ne sert
        # PAS ici de hauteur : on ne la convertit pas en z.
        z_depot = Z_DEPOT
        self._aller(x, y, z_depot)
        # double controle de la pose reelle AVANT d'ouvrir la pince
        if not self._pince_confirmee(x, y, z_depot, f"avant relachement (z={z_depot:.3f})", strict=True):
            self.note("verification", "depot refuse : pince non relachee sans pose confirmees")
            return {"ok": False, "erreur": "pose de depot non confirmees"}
        self._pincer(PINCE_OUVERTE)
        self._aller(x, y, Z_HAUT)
        apres = self.scene()
        proche = [
            c for c in apres
            if c["kind"] == "cube"
            and abs(c["x"] - x) < 0.07
            and abs(c["y"] - y) < 0.07
        ]
        self.note("verification",
                  f"apres depot en ({x:.3f}, {y:.3f}) : {len(proche)} cube(s) a cet endroit "
                  f"{[c['id'] + ' ' + c['color'] for c in proche]}")
        self.tenu = None
        return {"ok": bool(proche), "cubes_sur_place": proche}

    def deposer_au_point(self, x=None, y=None, plateau_id=None) -> dict:
        """Execute one place attempt, then always leave the arm at its default pose."""
        try:
            return self._deposer_au_point_impl(x=x, y=y, plateau_id=plateau_id)
        finally:
            self.garer()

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
            narration = action.get("narration")
            if narration:
                self.note("narration", str(narration))
            if action["action"] in ("done", "ask", "impossible"):
                texte = (action.get("narration")
                         or action.get("explanation")
                         or action.get("question", ""))
                self.note("reponse", texte)
                return texte
            resultat = self.executer_action(action)
            ok = bool(resultat.get("ok"))
            self.oreus.record_result(ok, json.dumps(resultat, ensure_ascii=False)[:500])
            echec = None if ok else resultat.get("erreur", "echec")
        texte = "Je n'ai pas reussi a conclure dans le nombre d'etapes prevu."
        self.note("reponse", texte)
        return texte
