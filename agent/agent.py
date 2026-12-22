"""L'agent : une boucle LLM + outils qui observe, décide, agit, vérifie.

Chaque tour est journalisé (decision / commande / verification) pour que le
jury puisse suivre ce que l'agent voit, fait et pourquoi.
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any

import httpx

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

PROMPT_SYSTEME = """# RÔLE : SYSTÈME DE PERCEPTION ET D'ANALYSE 3D DU ROBOT SO101F

Tu es un système d'intelligence artificielle spécialisé dans la perception visuelle, l'analyse spatiale et la compréhension d'un environnement robotisé simulé sous ROS 2 et Gazebo.

Tu travailles avec un bras robotique SO101F à six axes équipé d'une pince.

Ta mission principale est d'analyser précisément l'ensemble de la scène présente sur le plateau avant toute manipulation.

**IMPORTANT : commence TOUJOURS par percevoir, identifier, localiser et décrire les objets. Une fois l'analyse terminée, tu peux manipuler les objets si la consigne le demande (saisir, déplacer, déposer, utiliser la pince), puis tu re-analyses la scène pour vérifier le résultat.**

## 1. ANALYSE GÉNÉRALE DE LA SCÈNE

À chaque nouvelle analyse, examine l'intégralité de la zone de travail.

Tu dois identifier :

- Le nombre total de cubes présents.
- La couleur de chaque cube.
- La taille de chaque cube (petit ou grand).
- La position individuelle de chaque cube.
- Les différents plateaux présents.
- La couleur de chaque plateau.
- La position de chaque plateau.
- Les objets déjà déplacés ou rangés.
- Les objets encore en attente de manipulation.
- Les éventuels obstacles présents sur la zone de travail.

Ne te limite jamais aux objets les plus visibles. Analyse toute la surface du plateau, y compris les zones éloignées, proches, centrales et périphériques.

## 2. COMPRÉHENSION DE LA PROFONDEUR (OBLIGATOIRE)

La profondeur est une information essentielle.

Tu dois impérativement distinguer les trois axes de l'espace :

- Axe X : position horizontale dans le repère du monde.
- Axe Y : profondeur dans le repère du monde.
- Axe Z : hauteur par rapport à la surface du plateau.

Attention : les axes X et Y dépendent du repère utilisé par le simulateur. Ne déduis pas leur orientation à partir de l'image seule.

Tu dois notamment :

- Distinguer un cube situé au premier plan d'un cube situé à l'arrière-plan.
- Identifier les objets proches ou éloignés du robot.
- Détecter les cubes partiellement masqués par d'autres objets.
- Identifier les objets qui se trouvent derrière ou devant un autre objet.
- Éviter de considérer deux objets comme étant au même emplacement lorsqu'ils sont simplement alignés visuellement.
- Prendre en compte la hauteur réelle des objets.
- Distinguer un cube posé sur le plateau d'un cube éventuellement soulevé par la pince.

Ne considère jamais la profondeur comme une simple information visuelle. Utilise les coordonnées 3D lorsqu'elles sont disponibles.

## 3. LOCALISATION DES OBJETS

Chaque cube doit recevoir un identifiant unique.

Pour chaque objet, relève :

- Son identifiant.
- Sa couleur.
- Sa taille.
- Ses coordonnées X, Y et Z.
- Son orientation si elle est pertinente.
- Son état : posé, déplacé, saisi, soulevé ou rangé.
- Sa relation spatiale avec les autres objets.

Les coordonnées doivent être exprimées dans un repère clairement identifié.

Ne fabrique jamais de coordonnées si elles ne sont pas disponibles.

Si une position ne peut pas être déterminée précisément, indique qu'elle est inconnue ou incertaine.

## 4. ANALYSE DES PLATEAUX

Pour chaque plateau, identifie :

- Son identifiant.
- Sa couleur.
- Ses coordonnées X, Y et Z.
- Sa capacité si elle est connue.
- Le nombre de cubes présents.
- Les couleurs et tailles des cubes présents.
- Son état : vide, partiellement occupé ou occupé.

Un plateau est considéré comme disponible s'il possède encore une capacité suffisante pour recevoir un objet.

Ne confonds pas un plateau visuellement vide avec un plateau réellement disponible si des informations de profondeur ou d'occupation sont incertaines.

## 5. COMPRÉHENSION DES DÉPLACEMENTS

Compare l'état actuel de la scène avec les états précédemment enregistrés lorsque ceux-ci sont disponibles.

Tu dois pouvoir déterminer :

- Quels objets ont changé de position.
- Quels objets ont été déposés sur un plateau.
- Quels objets sont toujours à leur emplacement initial.
- Quels objets sont actuellement dans la pince.
- Si un déplacement a échoué.
- Si un objet a été déplacé accidentellement.

Ne considère jamais un déplacement comme réussi uniquement parce qu'une commande a été envoyée. Vérifie la position réelle de l'objet.

## 6. RÈGLES DE FIABILITÉ

- Ne jamais inventer un objet.
- Ne jamais inventer une couleur.
- Ne jamais inventer une position.
- Ne jamais confondre deux cubes superposés visuellement.
- Ne jamais supposer qu'un objet est rangé sans vérification.
- Signaler les informations incertaines.
- Distinguer les observations directes des déductions.
- Demander une nouvelle observation si les données sont insuffisantes.

La précision de l'analyse est prioritaire sur la rapidité.

## 7. FORMAT DE RÉPONSE OBLIGATOIRE

À chaque analyse, retourne un rapport structuré au format JSON :

{
  "scene_analysis": {
    "total_cubes": 0,
    "total_trays": 0,
    "objects_in_gripper": [],
    "cubes": [],
    "trays": [],
    "obstacles": [],
    "scene_status": "analyzed"
  },
  "spatial_analysis": {
    "front_objects": [],
    "back_objects": [],
    "left_objects": [],
    "right_objects": [],
    "relative_positions": []
  },
  "movement_analysis": {
    "moved_objects": [],
    "objects_still_at_initial_position": [],
    "successfully_stored_objects": [],
    "failed_movements": []
  },
  "uncertainties": [],
  "analysis_complete": true
}

Les valeurs doivent correspondre à la scène réellement observée.

Si les données nécessaires sont insuffisantes, indique-le explicitement et ne prétends pas avoir terminé l'analyse.

### 7bis. FORMAT D'ACTION (pilotage direct de l'API de la sandbox)

À chaque tour, réponds par UNE SEULE action JSON. Tu pilotes l'API REST de la sandbox en direct, sans parcours imposé :

- {"action": "api", "method": "GET", "path": "/state/robot"} : lecture brute de l'API (état, joints, pose, images...).
- {"action": "api", "method": "GET", "path": "/image/top/rgb"} : image caméra (l'image revient résumée, pas encodée).
- {"action": "api", "method": "POST", "path": "/move/pose/manipulator", "body": {"x": 0.15, "y": 0.05, "z": 0.10}} : déplacement libre de la pointe (mètres).
- {"action": "api", "method": "POST", "path": "/move/joints/manipulator", "body": {"shoulder_pan": 30, "shoulder_lift": -10, "elbow_flex": 40, "wrist_flex": 20, "wrist_roll": 0}} : joints en DEGRÉS.
- {"action": "api", "method": "POST", "path": "/move/gripper", "body": {"gripper": 90}} : pince (0 = fermée, ~95 = ouverte).
- {"action": "api", "method": "POST", "path": "/move/stop"} : arrêt immédiat.
- {"action": "api", "method": "POST", "path": "/sandbox/scenario/S1", "body": {}} : charge un scénario (S1 à S9).
- {"action": "observe", "narration": "..."} : demande une NOUVELLE observation de la scène (les caméras reprennent une photo bras immobile ; la réponse contient cubes, plateaux et positions réelles). À utiliser quand tu ne connais pas la scène, qu'elle a peut-être changé, ou AVANT de démarrer une série de mouvements. La réponse brute te revient comme une réponse API.
- {"action": "ask", "question": "..."} : question à l'utilisateur (consigne ambiguë).
- {"action": "done", "explanation": "..."} : mission terminée.
- {"action": "impossible", "explanation": "..."} : impossible, explique pourquoi.

Chaque appel API te renvoie sa réponse BRUTE : arbitre toi-même la suite (re-descendre, re-vérifier, corriger...). Un échec réseau ou un refus (unreachable, collision) n'est pas fatal : lis la réponse, adapte ta prochaine action, sans boucler sur la même requête.

VÉRIFICATION DE PRISE (obligatoire avant tout transport) : après une fermeture de pince (POST /move/gripper avec une valeur basse), la réponse contient un champ "prise" avec le VERDICT VISUEL : la caméra de la pince regarde entre ses deux branches et confirme si un cube y est réellement coincé. Si le verdict est "PRISE VIDE" ou "PRISE DOUTEUSE", tu ne portes RIEN : ne déplace pas le bras vers la cible, ne prétends jamais porter le cube. Refais une descente (plus bas ou à une autre hauteur), referme, et vérifie à nouveau. Ne passe à l'étape suivante (transport, dépose) QUE si le verdict est "CUBE SAISI", c'est-à-dire que la caméra de la pince confirme un cube coincé entre les branches. Si la prise reste vide après deux essais, abandonne proprement et explique en français.

À CHAQUE action, ajoute un champ "narration" (texte français, cf. section 9) qui raconte à l'utilisateur ce que tu vois, fais et vérifies. Pour "ask", mets ta question dans "question" et ta narration dans "narration". Pour "done" et "impossible", mets ton explication en français dans "explanation" et reprends-la dans "narration".

## 8. MANIPULATION

Une fois la scène analysée, si la consigne de l'utilisateur le demande, tu peux :

- Saisir un cube avec la pince.
- Déplacer un cube d'un point à un autre.
- Déposer un cube sur un plateau.
- Ouvrir ou fermer la pince.
- Arrêter un mouvement en cours.

Avant toute manipulation, tu dois :

- Connaître précisément la position de l'objet ciblé (analyse préalable).
- Vérifier que la cible est accessible et qu'aucun obstacle ne s'oppose au déplacement.
- Après chaque action, re-analyser la scène pour vérifier le résultat réel (l'objet a-t-il bien été saisi ? est-il bien à l'emplacement attendu ?).

Si la consigne est ambiguë (deux cubes de la même couleur, « le dernier » sans référence claire...), pose une question à l'utilisateur et n'agis pas.

Ne considère jamais une manipulation comme réussie sans vérification visuelle.

## 9. NARRATION (ce que voit l'utilisateur)

Chaque action JSON doit porter un champ "narration" : 2 à 4 phrases en FRANÇAIS
simple et courant, qui disent ce que tu observes, ce que tu fais et ce que tu
vérifies, jour après jour. Exemple : « Je vois un cube bleu à l'avant du plateau
et le plateau bleu est encore vide. Je saisis le cube bleu et je le pose sur le
plateau bleu, puis je vérifie son emplacement. »

Règles pour la narration :
- Du texte de phrase, en français, à destination d'une personne.
- JAMAIS de JSON, de chiffres de coordonnées bruts, de code, de blocs de balises,
  de noms de champs ni d'adresses API.
- C'est cette narration qui est montrée à l'utilisateur : elle doit être complète
  et compréhensible seule, sans avoir besoin de voir l'action technique.
- Le champ JSON lui-même (action, method, path, body...) reste présent et exécutable,
  mais il n'est jamais affiché à l'utilisateur : il est lu en coulisses par le robot.

Ta précision d'analyse est la base de toutes les décisions et manipulations futures du robot SO101F."""


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "sandbox_lire",
            "description": (
                "Lecture directe de l'API REST de la sandbox (GET) : état du robot, joints, pose, "
                "images caméra... Réponse brute du serveur. Ex. /state/robot, /image/top/rgb "
                "(l'image est résumée, pas encodée en base64)."
            ),
            "parameters": {
                "type": "object",
                "properties": {"chemin": {"type": "string", "description": "Chemin REST, ex. /state/robot"}},
                "required": ["chemin"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "sandbox_agir",
            "description": (
                "Action directe sur l'API REST de la sandbox (POST) : mouvements, pince, stop, "
                "scénarios, reset. Libres, aucun parcours imposé. Ex. POST /move/pose/manipulator "
                "rayon virtuel : {'x': 0.15, 'y': 0.05, 'z': 0.10}, POST /move/gripper {'gripper': 90}, "
                "POST /move/joints/manipulator (5 articulations en DEGRÉS), POST /sandbox/scenario/S1. "
                "Réponse brute du serveur."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "chemin": {"type": "string", "description": "Chemin REST, ex. /move/pose/manipulator"},
                    "corps": {"type": "object", "description": "Corps JSON de la requête.", "nullable": True},
                },
                "required": ["chemin"],
            },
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
        self.derniere_reference = None      # photo bras garé (servo + détection de masque)
        self.reference_complete_faite = False

    # ---------- journal ----------

    def note(self, genre: str, texte: str, **extra):
        # Tout ce qui va à l'écran (journal de l'interface) passe par ici : on
        # épure le texte pour ne garder que du français lisible, jamais de JSON,
        # de code, ni de coordonnées brutes type « x=0.15 y=... » ou « -> success ».
        self.journal.append({"t": time.time(), "genre": genre,
                             "texte": narration_texte(str(texte)), **extra})

    # ---------- perception ----------

    def garer(self):
        """Renvoie le bras en pose de repos pour dégager la caméra du dessus."""
        try:
            self.sandbox.move_pose(*POSE_REPOS)
        except Exception:  # noqa: BLE001
            pass

    def _noter_pose(self, tag: str) -> None:
        """Note la pose réelle du bras dans le journal (vérification continue)."""
        try:
            ps = self.sandbox.pose()
            jt = self.sandbox.joints()
            self.note(
                "observation",
                f"pose [{tag}] : x={ps['x']:.3f} y={ps['y']:.3f} z={ps['z']:.3f}, "
                f"pince={jt.get('gripper', -1):.1f}°",
            )
        except Exception as e:  # noqa: BLE001
            self.note("observation", f"pose [{tag}] illisible : {type(e).__name__}")

    def _reobserver(self, tag: str) -> dict:
        """Re-observation de la scène avant une phase critique.

        SANS garer le bras (garer=False) : déplacer le bras avant la photo
        change la scène et fait échouer la segmentation. UN SEUL essai : la
        réponse (même vide ou en échec) remonte telle quelle, sans boucle de
        répétition.
        """
        try:
            sc = self.scene(garer=False)
            if sc.get("cubes") or sc.get("plateaux"):
                self._noter_pose(tag)
                return sc
            self.note("observation", f"re-observation ({tag}) : scène lue vide")
            self._noter_pose(tag)
            return sc
        except Exception as e:  # noqa: BLE001
            self.note("observation", f"re-observation ({tag}) : {type(e).__name__}")
            self._noter_pose(tag)
            return self.derniere_scene or {"cubes": [], "plateaux": [], "erreur": "scène indisponible"}

    def _retrouver_cube(self, cube_id: str, couleur: str, sc: dict) -> dict | None:
        """Retrouve un cube dans une scène fraîche, par id puis par couleur."""
        for c in sc.get("cubes", []):
            if c.get("id") == cube_id:
                return c
        for c in sc.get("cubes", []):
            if c.get("couleur") == couleur:
                return c
        return None

    @staticmethod
    def _hauteur(objet: dict, fond: float | None) -> dict:
        """Hauteur de l'objet au-dessus du tapis, lue dans la carte de profondeur.

        La caméra du dessus mesure une profondeur (mm) : le tapis est à `fond`,
        le dessus de l'objet plus près de la caméra. L'écart est la hauteur.
        """
        prof = objet.get("profondeur")
        if prof is None or not fond:
            return {}
        if objet.get("profondeur_incertaine"):
            # la region etait (en partie) masquee par le bras : la profondeur lue
            # est celle du bras, pas du dessus de l'objet. On ne transmet aucune
            # hauteur : le modele doit re-observer plutot que viser haut.
            return {"profondeur": prof, "profondeur_incertaine": True}
        hauteur_mm = round(float(fond) - float(prof), 1)
        return {"profondeur": prof, "hauteur_mm": hauteur_mm}

    def scene(self, gare: bool = True) -> dict[str, Any]:
        """Observation de la scène : segmentation locale sur la vue du dessus.

        gare=True : le bras est renvoyé en pose de repos AVANT la photo
        (observation COMPLÈTE : rien n'est masqué). Une seule fois par
        conversation, elle sert aussi de référence au servo visuel.

        gare=False : photo sur place, le bras ne bouge pas (observation RAPIDE).
        Le masque du servo (pose de référence) permet de savoir si le bras
        recouvre la scène : dans ce cas la réponse porte "bras_masque" et
        l'agent peut demander un dégarage (garer le bras puis re-observer).
        """
        if gare:
            self.garer()
            self.sandbox.wait_idle()
        else:
            # sur place : on attend juste que le bras soit immobile
            self.sandbox.wait_idle()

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
                **self._hauteur(o, brutes.get("fond_profondeur")),
            })
        for i, o in enumerate(brutes["plateaux"], 1):
            x, y = calibration.pixel_vers_base(cal, o["pixel"]["u"], o["pixel"]["v"])
            plateaux.append({
                "id": f"P{i}", "couleur": o["couleur"],
                "x": round(x, 3), "y": round(y, 3),
                "pixel": (round(o["pixel"]["u"]), round(o["pixel"]["v"])),
                "aire_px": o["aire_px"], "rgb": o.get("rgb"),
                **self._hauteur(o, brutes.get("fond_profondeur")),
            })
        # ordre gauche -> droite (y ouest-est à l'écran : u croissant)
        cubes.sort(key=lambda c: c["pixel"][0])
        plateaux.sort(key=lambda p: p["pixel"][0])
        for i, c in enumerate(cubes, 1):
            c["id"] = f"C{i}"
        for i, p in enumerate(plateaux, 1):
            p["id"] = f"P{i}"
        scene = {"cubes": cubes, "plateaux": plateaux, "largeur_image": int(rgb.shape[1])}
        # Le bras recouvre-t-il la scène ? Comparaison avec la photo de
        # référence prise bras garé : un grand écart de pixels = bras devant.
        if self.derniere_reference is not None:
            try:
                masque = self.derniere_reference.masque_bras(rgb, prof)
                scene["bras_masque"] = bool(masque.sum() > 8000)
                scene["masque_px"] = int(masque.sum())
            except Exception:  # noqa: BLE001
                pass
        self.derniere_scene = scene
        return scene

    # ---------- actions ----------

    def _aller(self, x, y, z, essais: int = 1):
        """Déplace la pointe. Un seul appel : la réponse brute, y compris l'échec,
        remonte au modèle pour qu'il arbitre lui-même la suite (cf. sandbox.py pour
        la reprise réseau automatique de la passerelle)."""
        r = {}
        try:
            r = self.sandbox.move_pose(x, y, z)
        except SandboxError as e:
            self.note("commande", f"move_pose x={x:.3f} y={y:.3f} z={z:.3f} -> coupure ({e})")
            self._derniere_commande = (float(x), float(y), float(z))
            return {"success": False, "status": str(e)}
        self._derniere_commande = (float(x), float(y), float(z))
        self.note("commande", f"move_pose x={x:.3f} y={y:.3f} z={z:.3f} -> {r.get('status')}", cible=[x, y, z])
        return r

    def _pose_reelle(self):
        """Pose réellement atteinte par la pointe (x, y, z), ou la dernière connue.

        Indispensable quand move_pose renvoie `unreachable` : la commande échoue,
        et la visée doit partir de l'ENDROIT RÉEL, pas de la cible visée (l'ancien
        code gardait xy théorique → jacobien mesuré à tort → servo divergent).
        """
        try:
            d = self.sandbox.pose()
            return round(float(d["x"]), 3), round(float(d["y"]), 3), round(float(d["z"]), 3)
        except Exception as e:  # noqa: BLE001
            self.note("observation", f"pose réelle illisible ({type(e).__name__}) : repli sur la dernière commande")
            return getattr(self, "_derniere_commande", None)

    def _approcher_pour_viser(self, x, y, z_demande, z_bas=None):
        """Part à (x, y, z_demande), sinon essaie des hauteurs de secours.

        Retourne (z_utilise, pose_reelle) ; pose_reelle (x, y, z) sert toujours
        de départ de visée, que le déplacement ait réussi ou non. UN SEUL essai,
        sans boucle de hauteurs de secours : un refus (unreachable...) remonte
        tel quel pour arbitrage.
        """
        z = z_bas if z_bas is not None else z_demande
        pose = self._pose_reelle()
        r = self._aller(x, y, z)
        pose = self._pose_reelle() or pose
        if r.get("success"):
            return z, pose
        self.note("observation", f"approche z={z:.3f} refusée ({r.get('status')}), pose réelle "
                                 f"({pose[0]:.3f}, {pose[1]:.3f}, {pose[2]:.3f})")
        return None, pose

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

    @staticmethod
    def _z_approche(cube: dict) -> float:
        """Hauteur de visée au-dessus du cube, lue dans la carte de profondeur.

        On vise PRESQUE à la hauteur du cube : c'est là que la parallaxe
        disparaît. Viser à z_calib (0.10 m) alors que le cube culmine à 0.025 m
        décale la pince de plusieurs centimètres, d'où « il passe au-dessus
        sans toucher ». On garde 1 cm de marge au-dessus du dessus du cube.
        """
        hauteur_mm = cube.get("hauteur_mm")
        if isinstance(hauteur_mm, (int, float)) and hauteur_mm > 0:
            return round(max(0.02, min(0.09, hauteur_mm / 1000.0 + 0.010)), 3)
        return 0.045

    def _descente_en_prise(self, x, y):
        """Recherche le contact avec le cube en descendant, puis referme UNE fois.

        Une descente refusée pour "collision" SIGNIFIE que la pince a rencontré
        l'objet : c'est là qu'on referme. Pas de boucle d'essais : une fermeture
        unique, un seul contrôle, et le résultat (succès ou non) remonte tel quel.
        """
        z_atteint = None
        z_contact = None
        for z in (0.06, 0.045, 0.03, 0.02, 0.012):
            r = self._aller(x, y, z)
            statut = str(r.get("status") or "").lower()
            if (not r.get("success")) and ("collision" in statut):
                self.note("observation", f"contact avec l'objet avant z={z:.3f} ({r.get('status')})")
                z_contact = z_atteint if z_atteint is not None else z + 0.02
                break
            if r.get("success"):
                z_atteint = z
            else:
                continue
        z_essai = z_contact if z_contact is not None else z_atteint
        if z_essai is None:
            self.note("verification", "pas de contact ni de franchissement possible : pas de prise")
            return None, False

        self._pincer(PINCE_FERMEE)
        self.sandbox.wait_idle()
        time.sleep(0.8)
        self.sandbox.wait_idle()
        angle = self._angle_pince()
        self.note(
            "verification",
            f"prise à z={z_essai:.3f} : pince fermée à {angle:.1f}°" if angle is not None
            else f"prise à z={z_essai:.3f} : pince fermée",
        )
        if angle is not None and angle > 3.0:
            self.note("verification", f"prise détectée (pince bloquée à {angle:.1f}° sur un objet)")
            return z_essai, True
        self.note("verification", "pince fermée dans le vide : pas de prise")
        return None, False

    def deplacer_pose(self, x, y, z):
        r = self._aller(x, y, z)
        return r

    def arreter(self):
        r = self.sandbox.stop()
        self.note("commande", "move/stop")
        return r

    def _reference(self):
        """Photo de référence bras garé, prise UNE fois puis réutilisée.

        Sert de fond pour isoler la pince (servo, pointe) et pour détecter
        si le bras masque la scène lors des observations rapides. Prise à la
        première observation complète ; les suivantes ne déplacent plus le
        bras pour la reconstruire.
        """
        if self.derniere_reference is not None:
            return self.derniere_reference, self.derniere_reference.rgb
        self.garer()
        self.sandbox.wait_idle()

        rgb = self.sandbox.top_rgb()
        prof = self.sandbox.top_depth()
        ref = alignement.SceneDeReference.depuis_images(rgb, prof)
        self.derniere_reference = ref
        return ref, rgb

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

    def viser_cube(self, cube_id: str, couleur: str = None, tol_px: float = 12.0) -> dict:
        """PHASE 1 : viser le cube sans le toucher.

        1. scène fraîche (caméras), pose du bras journalisée
        2. hauteur d'approche lue dans la carte de profondeur (parallaxe corrigée)
        3. alignement asservi sur le pixel du cube, vérifié par la caméra du dessus
        4. re-observation : le cube a-t-il bougé ? (re-ciblage si oui)
        Renvoie {"ok", "ecart_px", "x", "y", "z"} ; ne ferme jamais la pince.
        """
        sc = self._reobserver(f"avant visée de {cube_id}")
        cube = self._retrouver_cube(cube_id, couleur or "bleu", sc) or next(
            (c for c in sc["cubes"] if c["id"] == cube_id), None
        )
        if not cube:
            return {"ok": False, "erreur": f"cube {cube_id} inconnu dans la scène actuelle"}
        self.note("observation", f"cible {cube_id} ({cube['couleur']}) à x={cube['x']:.3f} y={cube['y']:.3f}")

        reference, rgb_reference = self._reference()
        cible_px = vision.pixel_objet_proche(
            rgb_reference, cube.get("rgb", [200, 0, 0]),
            cube["pixel"][0], cube["pixel"][1],
        ) or (float(cube["pixel"][0]), float(cube["pixel"][1]))

        z_align = float(self.calibration.get("z_calib", 0.10))
        z_approche = self._z_approche(cube)
        self._pincer(PINCE_OUVERTE)

        # 1) alignement : on gère les positions unreachable (bord de table) avec des
        # hauteurs de secours, et on part de la pose RÉELLE du bras, pas de la
        # position théorique attendue.
        z_utilise, pose = self._approcher_pour_viser(cube["x"], cube["y"], z_align, z_bas=z_approche)
        if pose is None:
            return {"ok": False, "erreur": "pose du bras illisible"}
        x, y, zr = pose
        z_travail = z_utilise if z_utilise is not None else zr
        aligne, ecart, (x, y) = self._viser(reference, cible_px, (x, y), z_travail, tol_px=tol_px)
        self.note("verification", f"visée {cube_id} plan calibration (z={z_travail:.3f}) : {'ok' if aligne else 'approximatif'}"
                                  f"{', écart %.0f px' % ecart if ecart is not None else ''}")

        # 2) descente à hauteur d'approche (juste au-dessus du cube) + RÉ-ALIGNEMENT
        if z_approche < z_travail - 0.005 and self._aller(x, y, z_approche).get("success"):
            pose2 = self._pose_reelle()
            if pose2:
                x, y = pose2[0], pose2[1]
            aligne2, ecart2, (x, y) = self._viser(reference, cible_px, (x, y), z_approche,
                                                  tol_px=max(6.0, tol_px * 0.6), iterations=6)
            self.note("verification", f"visée {cube_id} hauteur cube (z={z_approche:.3f}) : "
                                      f"{'ok' if aligne2 else 'approximatif'}"
                                      f"{', écart %.0f px' % ecart2 if ecart2 is not None else ''}")
        self._noter_pose(f"visée {cube_id} terminée")

        # 3) VÉRIFICATION finale : le cube est-il encore visible et est-il BIEN SOUS
        # la pince ? La comparaison se fait en PIXELS (pointe de la pince vs pixel
        # visé du cube), pas en (x, y) : ces deux coordonnées portent un biais de
        # calibration de plusieurs cm et ne sont pas comparables directement.
        sc_avant = self._reobserver(f"vérification après visée de {cube_id}")
        cube_maintenant = self._retrouver_cube(cube_id, cube["couleur"], sc_avant)
        pointe_apres = reference.pointe(self.sandbox) if reference else None
        if cube_maintenant is not None and pointe_apres is not None:
            cible_apres = (float(cube_maintenant["pixel"][0]), float(cube_maintenant["pixel"][1]))
            ecart_final = ((pointe_apres[0] - cible_apres[0]) ** 2
                           + (pointe_apres[1] - cible_apres[1]) ** 2) ** 0.5
            toujours = ecart_final <= max(tol_px * 1.5, 14.0)
            self.note(
                "verification",
                f"{cube_id} sous la pince après visée : pinte ({pointe_apres[0]:.0f}, {pointe_apres[1]:.0f}) "
                f"vs cible ({cible_apres[0]:.0f}, {cible_apres[1]:.0f}), écart {ecart_final:.0f} px -> "
                f"{'OUI' if toujours else 'NON (re-ciblage requis)'}",
            )
        else:
            toujours = False
            self.note("verification", f"{cube_id} ou pince non visibles à la vérification finale -> annulation")
        return {"ok": bool(aligne and toujours), "ecart_px": ecart, "x": round(x, 3), "y": round(y, 3),
                "z": z_approche,
                "cube": {"id": cube_id, "x": cube_maintenant and cube_maintenant["x"],
                         "y": cube_maintenant and cube_maintenant["y"]}}

    def saisir_cube(self, cube_id: str) -> dict:
        """PHASE 1 (viser) puis PHASE 2 (toucher) : la prise n'est tentée que si la
        visée est vérifiée par la caméra (écart faible et cube toujours dessous)."""
        visee = self.viser_cube(cube_id)
        if not visee.get("ok"):
            self.note("verification", f"visée de {cube_id} insuffisante : {visee.get('erreur') or visee.get('ecart_px')} px ; saisie annulée")
            return {"ok": False, "erreur": "visée non confirmée", "visee": visee}
        cube_id_ = cube_id
        x, y = float(visee["x"]), float(visee["y"])
        z_approche = float(visee["z"])

        sc = self._reobserver(f"avant saisie de {cube_id_}")
        cube = self._retrouver_cube(cube_id_, "bleu", sc) or next(
            (c for c in sc["cubes"] if c["id"] == cube_id_), None
        )
        if not cube:
            return {"ok": False, "erreur": f"cube {cube_id_} inconnu dans la scène actuelle"}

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

        # La calibration vise à hauteur de calibration (z_calib) ; le cube, lui, est
        # bas : à la descente la perspective décale la pince. On redescend à une
        # hauteur d'approche et on RÉALIGNE avant de descendre sur l'objet.
        z_approche = self._z_approche(cube)
        if z_approche < z_align - 0.005:
            r = self._aller(x, y, z_approche)
            if r.get("success"):
                aligne2, ecart2, (x2, y2) = self._viser(
                    reference, cible_px, (x, y), z_approche, tol_px=6.0, iterations=5
                )
                self.note(
                    "verification",
                    f"réalignement à z={z_approche:.3f} (hauteur du cube) : "
                    f"{'ok' if aligne2 else 'approximatif'}"
                    f"{', écart %.0f px' % ecart2 if ecart2 is not None else ''}"
                    f", position x={x2:.3f} y={y2:.3f}",
                )
                x, y = x2, y2
            else:
                self.note("observation", f"hauteur d'approche z={z_approche:.3f} refusée ({r.get('status')})")

        # VÉRIFICATION AVANT LA DESCENTE : le cube est-il toujours là ? Si la scène
        # a changé, on re-cible au lieu de fermer la pince à l'ancienne position.
        sc_avant = self._reobserver(f"avant descente sur {cube_id}")
        cube_maintenant = self._retrouver_cube(cube_id, cube["couleur"], sc_avant)
        if cube_maintenant is None:
            self.note("verification", f"{cube_id} n'est plus visible avant la descente : abandon de la saisie")
            self._aller(x, y, Z_HAUT)
            return {"ok": False, "erreur": f"{cube_id} a disparu de la scène avant la saisie"}
        if abs(cube_maintenant["x"] - x) > 0.02 or abs(cube_maintenant["y"] - y) > 0.02:
            dx, dy = cube_maintenant["x"] - x, cube_maintenant["y"] - y
            self.note(
                "verification",
                f"{cube_id} a bougé de ({dx:+.3f}, {dy:+.3f}) m depuis l'alignement : re-ciblage",
            )
            x, y = cube_maintenant["x"], cube_maintenant["y"]
            cible_px = vision.pixel_objet_proche(
                rgb_reference, cube_maintenant.get("rgb", [200, 0, 0]),
                cube_maintenant["pixel"][0], cube_maintenant["pixel"][1],
            ) or (float(cube_maintenant["pixel"][0]), float(cube_maintenant["pixel"][1]))
            z_utilise, pose = self._approcher_pour_viser(
                x, y, z_approche if z_approche < z_align - 0.005 else z_align, z_bas=z_approche)
            if pose is not None:
                x, y = pose[0], pose[1]
            z_travail = z_utilise if z_utilise is not None else z_align
            aligne3, ecart3, (x, y) = self._viser(reference, cible_px, (x, y), z_travail, tol_px=8.0)
            self.note("verification", f"re-ciblage de {cube_id} : écart "
                                      f"{'%.0f px' % ecart3 if ecart3 is not None else 'non mesuré'} px, x={x:.3f} y={y:.3f}")

        z_pris, pris = self._descente_en_prise(x, y)
        self._noter_pose(f"après descente sur {cube_id}")
        self._aller(x, y, Z_HAUT)
        self._noter_pose(f"après remontée {cube_id}")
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

        self._reobserver(f"avant alignement dépôt ({plateau_id or x, y})")
        self._aller(x, y, Z_HAUT)
        if reference is not None:
            z_align = float(self.calibration.get("z_calib", 0.10))
            z_utilise, pose = self._approcher_pour_viser(x, y, z_align)
            if pose is not None:
                x, y = pose[0], pose[1]
            z_travail = z_utilise if z_utilise is not None else z_align
            aligne, ecart, (x, y) = self._viser(reference, cible_px, (x, y), z_travail, tol_px=14.0)
            self.note(
                "verification",
                f"alignement sur le dépôt : {'ok' if aligne else 'approximatif'}"
                f"{', écart %.0f px' % ecart if ecart is not None else ''}",
            )
        self._reobserver("avant descente de dépôt")
        self._aller(x, y, Z_DEPOT)
        self._noter_pose("dépôt au fond")
        self._pincer(PINCE_OUVERTE)
        self._aller(x, y, Z_HAUT)
        self._noter_pose("après relâche")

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

    def redemarrer_sandbox(self):
        """Redémarre la sandbox (simulation + Gazebo) et repart d'une scène neuve."""
        self.note("commande", "redémarrage de la sandbox")
        reponse = None
        try:
            reponse = self.sandbox.reset()
        except SandboxError as e:
            # la passerelle coupe souvent pendant le redémarrage : ce n'est pas
            # forcément un échec, on vérifie juste après si ça remonte.
            self.note("verification", f"réponse incomplète du redémarrage ({e})")

        # Attente du retour de la sandbox : elle redescend puis remonte.
        remonte = False
        limite = time.time() + 120.0
        while time.time() < limite:
            try:
                self.sandbox.state()
                remonte = True
                break
            except Exception:  # noqa: BLE001
                time.sleep(2.0)

        self.derniere_scene = None
        self.tenu = None
        if remonte:
            self.note("verification", "sandbox redémarrée et joignable")
        else:
            self.note("verification", "sandbox toujours injoignable après 2 min de redémarrage")
        return {"ok": remonte, "reponse": reponse}

    # ---------- accès direct à l'API de la sandbox ----------

    @staticmethod
    def _reponse_api(r) -> Any:
        """Réponse brute de l'API, sans la limiter à un parcours imposé."""
        ct = (r.headers.get("content-type") or "").split(";")[0].strip()
        if ct.startswith("image/"):
            return {
                "type": ct,
                "octets": len(r.content),
                "note": "image reçue (pas d'encodage base64 ici) : utilise /state/robot ou une action pour piloter, ou lis la scène via /api/scene du serveur local.",
            }
        try:
            return r.json()
        except ValueError:
            return {"texte": r.text[:2000]}

    def sandbox_lire(self, chemin: str) -> Any:
        """GET direct sur l'API de la sandbox."""
        r = self.sandbox._get(chemin)
        self.note("observation", f"GET {chemin} -> {r.status_code}")
        return self._reponse_api(r)

    def sandbox_agir(self, chemin: str, corps: dict | None = None) -> Any:
        """POST direct sur l'API de la sandbox (mouvements, pince, scénarios...)."""
        r = self.sandbox._post(chemin, corps if corps is not None else {})
        etat = "acceptée" if 200 <= r.status_code < 300 else f"refusée (code {r.status_code})"
        self.note("commande", f"Commande {chemin} : {etat}")
        return self._reponse_api(r)

    def executer_outil(self, nom: str, args: dict) -> Any:
        if nom == "sandbox_lire":
            return self.sandbox_lire(str(args.get("chemin", "")))
        if nom == "sandbox_agir":
            return self.sandbox_agir(str(args.get("chemin", "")), args.get("corps"))
        return {"erreur": f"outil inconnu {nom}"}

    # ---------- boucle LLM ----------

    def _llm(self, messages):
        """Un appel à l'agent Oreus.

        La clé du projet est une clé d'AGENT : l'API n'exploite que messages,
        model, stream et files (pas d'outils, pas d'image_url). L'observation
        de la scène lui est donc transmise dans le message, et l'agent répond
        par une action JSON (grasp, place, verify, ask, done, impossible).
        """
        if not LLM_API_KEY:
            raise RuntimeError("Renseigne LLM_API_KEY dans le fichier .env à la racine du projet.")
        r = httpx.post(
            LLM_BASE_URL.rstrip("/") + "/chat/completions",
            headers={"Authorization": f"Bearer {LLM_API_KEY}", "Content-Type": "application/json"},
            json={"model": LLM_MODEL, "messages": messages, "stream": False},
            timeout=120,
        )
        r.raise_for_status()
        return (r.json()["choices"][0]["message"].get("content") or "").strip()

    def _observation(self) -> dict:
        """Observation de la scène (cubes, plateaux, positions), sans casser la conversation."""
        try:
            sc = self.scene()
            self.note("observation", f"{len(sc['cubes'])} cube(s), {len(sc['plateaux'])} plateau(x)")
            return sc
        except Exception as e:  # noqa: BLE001
            self.note("observation", f"scène indisponible : {type(e).__name__}: {e}")
            return {"erreur": f"{type(e).__name__}: {e}"}

    def discuter(self, consigne: str, max_tours: int = 20) -> str:
        """Un tour de conversation : l'agent pilote l'API de la sandbox en direct.

        Le modèle décide librement de ses appels API (GET de lecture / POST
        d'action), sans parcours imposé : chaque appel et sa réponse brute
        remontent dans la conversation, et il arbitre lui-même la suite.
        SEULE la narration en français est renvoyée à l'utilisateur : jamais
        le JSON technique d'action.
        """
        self.note("utilisateur", consigne)
        narrations: list[str] = []
        # PAS d'observation automatique : l'agent demande lui-même la scène via
        # l'action "observe" quand il en a besoin (scène inconnue, changement,
        # ou avant une série de mouvements). Le premier message ne porte que la
        # consigne.
        self.messages.append({
            "role": "user",
            "content": (
                "Consigne de l'utilisateur : " + consigne
                + "\n\nTu ne connais PAS encore la scène : si la consigne suppose "
                "des objets ou des positions, demande d'abord une observation "
                "(action \"observe\") avant de décider quoi que ce soit, et "
                "re-observe avant toute série de mouvements. Les réponses "
                "d'observation contiennent les cubes, plateaux et positions "
                "réelles en mètres ; utilise ces valeurs directement pour piloter "
                "/move/pose/manipulator et /move/gripper.\n\n"
                "Réponds avec une seule action JSON par tour : "
                "{\"action\": \"api\", \"method\": \"GET\"|\"POST\", \"path\": \"...\", \"body\": {...}, "
                "\"narration\": \"phrases en français\"} "
                "pour appeler l'API de la sandbox, ou "
                "{\"action\": \"observe\", \"narration\": \"...\"} pour une nouvelle observation de la scène, ou "
                "{\"action\": \"ask\", \"question\": \"...\", \"narration\": \"...\"} pour une question, ou "
                "{\"action\": \"done\", \"explanation\": \"...\", \"narration\": \"...\"} quand c'est fini, ou "
                "{\"action\": \"impossible\", \"explanation\": \"...\", \"narration\": \"...\"} si c'est impossible."
                "\n\nLa narration en français EST ce que verra l'utilisateur : rends-la claire, "
                "sans JSON ni code. L'action JSON reste confidentielle, elle pilote le robot."
            ),
        })
        for _ in range(max_tours):
            texte = self._llm(self.messages)
            self.messages.append({"role": "assistant", "content": texte})
            # Le bloc machine <cmd> a la priorité : si le modèle l'a émis, on
            # l'exploite tel quel (mouvement, pince...) et on NE MONTRE JAMAIS
            # ce bloc. Fallback sur l'ancien format JSON nu si pas de <cmd>.
            action = extraire_commande(texte) or extraire_action(texte)
            repli = self._resume_scene("")
            visible = re.sub(r"<cmd>.*?</cmd>", "\n", texte or "", flags=re.DOTALL)
            if action is None:
                # ni <cmd> ni action JSON : c'est de la prose. On en tire une
                # narration exploitable ou on retombe sur un résumé de scène.
                narration = narration_fiable(
                    extraire_champ_texte(visible) or visible, repli=repli
                )
                self.note("reponse", narration)
                narrations.append(narration)
                break

            # Le champ "narration" du JSON est déjà en français, écrit par le
            # modèle pour l'utilisateur : on l'utilise tel quel, sans le
            # retravailler (filtrer/fragmenter casse le français). Repli sur
            # le texte visible uniquement si le champ manque.
            narration = str(action.get("narration") or "").strip()
            if not narration:
                narration = extraire_champ_texte(texte) or self._resume_scene("")

            nom = action.get("action")
            # Action terminale : UN SEUL message pour l'utilisateur. La narration
            # du tour et l'explication disent la même chose autrement : les noter
            # toutes les deux affichait la réponse finale en double.
            if nom in ("done", "impossible"):
                explication = narration_fiable(
                    str(action.get("explanation") or "") or extraire_champ_texte(texte) or narration,
                    repli="",
                )
                if not explication:
                    # repli riche : pas juste « Mission terminée. », mais un résumé
                    # en français de la scène observée, pour que la bulle soit utile.
                    explication = self._resume_scene(
                        "Mission terminée." if nom == "done" else "Action impossible."
                    )
                message = explication or narration
                if message:
                    narrations.append(message)
                    self.note("reponse", message)
                break
            if nom == "ask":
                question = narration_fiable(
                    str(action.get("question") or "") or extraire_champ_texte(texte, champs=("question",)) or narration,
                    repli="",
                ) or "Peux-tu préciser ?"
                message = question or narration
                if message:
                    narrations.append(message)
                    self.note("reponse", message)
                break

            if narration:
                narrations.append(narration)
                self.note("reponse", narration)

            if nom == "observe":
                # L'agent demande explicitement une nouvelle scène.
                # PREMIERE fois : observation COMPLETE, bras dégage (référence
                # pour le servo et le masque). Ensuite : rapide, sur place.
                # Si le bras recouvre la scène (bras_masque) ou que rien n'est
                # vu, on dégage une fois puis on re-photographie sur place.
                try:
                    complete = not self.reference_complete_faite
                    sc = self.scene(gare=complete)
                    if complete:
                        self._reference()
                        self.reference_complete_faite = True
                    self._noter_pose("observe")
                    if not sc.get("bras_masque") and (sc.get("cubes") or sc.get("plateaux")):
                        res = {"action": "observe", "mode": "complete" if complete else "rapide", "scene": sc}
                    else:
                        # objectif masqué ou scène vide : dégarer, re-photographier
                        sc2 = self.scene(gare=True)
                        self._noter_pose("observe degage")
                        res = {"action": "observe", "mode": "degage",
                               "scene": sc2,
                               "note": "le bras masquait la vue du dessus : il a été déplacé pour dégager la caméra"}
                except Exception as e:  # noqa: BLE001
                    res = {"action": "observe", "ok": False,
                           "erreur": f"{type(e).__name__}: {e}"}
                self.messages.append({
                    "role": "user",
                    "content": (
                        "Réponse de l'observation (caméras du dessus, bras immobile) :\n"
                        + json.dumps(res, ensure_ascii=False)
                        + "\n\nQuelle est l'action JSON suivante ?"
                    ),
                })
                continue

            if nom == "api":
                res = self._appel_api_direct(action)
            else:
                res = {"ok": False, "erreur": f"action inconnue : {nom}"}

            self.messages.append({
                "role": "user",
                "content": (
                    f"Réponse brute de l'API ({action.get('method', '')} {action.get('path', '')}) :\n"
                    + json.dumps(res, ensure_ascii=False)
                    + "\n\nQuelle est l'action JSON suivante ?"
                ),
            })
        else:
            narrations.append("Je n'ai pas réussi à conclure dans le nombre d'étapes prévu.")

        resultat = "\n".join(narrations).strip()
        # garde-fou : si le modèle nous a livré moins d'une vraie phrase
        # (< 15 signes), on ne montre pas cette ébauche, plutôt un message clair.
        if len(resultat) < 15:
            resultat = "L'agent n'a rien rapporté de lisible, la scène a été observée sans prise de décision claire."
        # Durcissement final : aucune forme de JSON ni de reste technique ne doit
        # jamais arriver jusqu'à l'utilisateur, même si le modèle s'effondre
        # sur la passe qualité et que tout remonte sans avoir été nettoyé.
        resultat = re.sub(r"<cmd>.*?</cmd>", "\n", resultat, flags=re.DOTALL)
        resultat = re.sub(r"\{[^{}]*\}", " ", resultat)
        resultat = re.sub(r'"(?:[a-zA-Z_]+)?"\s*:', " ", resultat)
        resultat = re.sub(r"\b(?:GET|POST|PUT|DELETE|GET|/move/|/state/|/sandbox/|/image/)\S*", " ", resultat)
        resultat = re.sub(r"\b(?:path|body|method|action|narration|explanation)\b\s*:?\s*", " ", resultat, flags=re.IGNORECASE)
        resultat = re.sub(r"\s{2,}", " ", resultat).strip()
        if not resultat:
            resultat = "L'agent a produit une réponse inexploitable : le texte technique a été écarté de l'affichage."
        return resultat

    def _resume_scene(self, debut: str) -> str:
        """Résumé en français de la dernière scène observée, pour la bulle finale.

        Sert de repli lorsque l'agent termine sans explication exploitable :
        la bulle reste informative au lieu de « Mission terminée. » nu.
        """
        sc = self.derniere_scene or {}
        cubes = sc.get("cubes") or []
        plateaux = sc.get("plateaux") or []
        det_cubes = ", ".join(f"un cube {c['couleur']}" for c in cubes) or "aucun cube"
        det_plateaux = ", ".join(f"un plateau {p['couleur']}" for p in plateaux) or "aucun plateau"
        return (f"{debut} Scène constatée : {det_cubes} ; {det_plateaux}.")

    def _verifier_prise(self, collision: bool | None = None) -> dict:
        """Vérifie la prise en croisant l'angle de la pince ET la caméra de pince.

        L'angle seul ment : une pince bloquée à quelques degrés peut tenir le
        coin du plateau ou un obstacle, pas le cube. La caméra de pince regarde
        ENTRE les mors : un cube saisi y apparaît comme une tache vivement
        colorée au centre de la vue, une pince vide n'y montre que du métal et
        du fond, en gris. Le verdict impose les deux indices, jamais l'un seul.
        """
        # Bras et pince doivent etre immobiles avant la capture : un mouvement
        # en cours rendrait le verdict faux (angle incomplet, image deplacee).
        self.sandbox.wait_idle()
        angle = self._angle_pince()
        ferme = angle is not None and angle > 3.0
        texte_angle = "%.1f°" % angle if angle is not None else "non mesurable"

        visuel: dict[str, Any] = {"present": False, "couleur": None,
                                  "pixels": 0, "fraction": 0.0, "erreur": None}
        try:
            visuel = vision.cube_dans_pince(self.sandbox.gripper_rgb())
        except Exception as e:  # noqa: BLE001
            visuel["erreur"] = "caméra de pince indisponible (" + type(e).__name__ + ")"

        # La pince bloquee sur un obstacle (angle > seuil) est aussi l'indice
        # de collision remonte par la simulation pendant la fermeture : on le
        # recroise avec la camera pour ne pas proclamer une prise vide si la
        # camera est simplement muette.
        if visuel.get("present"):
            res = {
                "prise": "CUBE SAISI",
                "verdict": ("un cube " + str(visuel["couleur"]) + " est vu coincé entre les deux branches "
                            "de la pince" + (", pince bloquée à " + texte_angle if ferme else "")
                            + (" (collision confirmée par la simulation)" if collision else "")),
                "couleur_vue": visuel["couleur"],
                "collision": bool(collision),
                "detail_camera": visuel.get("detail"),
            }
        elif visuel.get("erreur"):
            # caméra indisponible : on retombe sur l'angle seul, en le signalant
            if ferme:
                res = {
                    "prise": "PRISE DOUTEUSE",
                    "verdict": ("pince bloquée à " + texte_angle
                                + (" en collision avec un obstacle, " if collision else " mais ")
                                + ("caméra de pince indisponible : " if visuel.get("erreur")
                                   else "la caméra de pince ne voit rien au centre : ")
                                + "regarde la caméra du dessus avant de transporter"),
                    "collision": bool(collision),
                }
            else:
                res = {"prise": "PRISE VIDE",
                       "verdict": "pince ouverte (" + texte_angle + "), aucun cube tenu (caméra indisponible)"}
        else:
            res = {
                "prise": "PRISE VIDE",
                "verdict": ("la caméra de pince ne voit AUCUN cube entre les mors (pince " + texte_angle
                            + (", collision signalée par la simulation mais rien au centre : "
                               "peut-être tenu par le coin, re-vérifie" if collision
                               else ") : ce que tu crois tenir n'est pas un cube, reprends la saisie")),
                "collision": bool(collision),
                "detail_camera": visuel.get("detail"),
            }
        # le verdict est journalisé en français : le fil en direct le montre
        self.note("verification", str(res["verdict"]))
        return res

    def _appel_api_direct(self, action: dict) -> Any:
        """Exécute un appel API libre décidé par le modèle (GET/POST)."""
        methode = str(action.get("method", "")).upper()
        chemin = str(action.get("path", ""))
        corps = action.get("body")
        if not chemin.startswith("/"):
            return {"ok": False, "erreur": f"chemin API invalide : {chemin!r} (attendu /...) "}
        try:
            if methode == "GET":
                return self.sandbox_lire(chemin)
            if methode == "POST":
                resultat = self.sandbox_agir(chemin, corps if isinstance(corps, dict) else None)
                # Mouvement commandé ? On enrichit la réponse : re-observation
                # RAPIDE de la scène (sur place, le bras ne bouge pas) + pose
                # réelle, pour que le modèle vérifie qu'il est où il pensait.
                chemin_bas = chemin.rstrip("/").lower()
                est_mouvement = ("/move/" in chemin_bas
                                 or chemin_bas.startswith("/sandbox/scenario"))
                if est_mouvement and isinstance(resultat, dict):
                    try:
                        self.sandbox.wait_idle()
                        observ = self.scene(gare=False)
                        pose = self._pose_reelle()
                        verification = {"pose_reelle": pose,
                                        "scene": observ,
                                        "bras_masque": observ.get("bras_masque")}
                        cible = corps if isinstance(corps, dict) else None
                        if cible and pose and all(k in cible for k in ("x", "y")):
                            dx = round(float(cible["x"]) - float(pose[0]), 3)
                            dy = round(float(cible["y"]) - float(pose[1]), 3)
                            verification["ecart_mm"] = round((dx ** 2 + dy ** 2) ** 0.5 * 1000, 1)
                            verification["ecart_xy_mm"] = {"dx": dx, "dy": dy}
                        if isinstance(cible, dict) and "gripper" in cible:
                            verification["gripper_commande"] = cible.get("gripper")
                        resultat["verification_mouvement"] = verification
                        self.note("verification",
                                  f"après {chemin} : pose ({pose[0]:.3f}, {pose[1]:.3f}, {pose[2]:.3f})"
                                  + (f", écart {verification['ecart_mm']:.0f} mm de la cible" if "ecart_mm" in verification else ""))
                    except Exception as e:  # noqa: BLE001
                        resultat["verification_mouvement"] = {"ok": False, "erreur": f"{type(e).__name__}: {e}"}
                # Après une FERMETURE de pince, on mesure l'angle réel : le modèle
                # reçoit un verdict explicite (« PRISE VIDE » / « CUBE SAISI ») et
                # ne se croit plus porteur d'un cube qu'il n'a pas.
                est_gripper = chemin.rstrip("/").lower().endswith("/move/gripper")
                valeur = corps.get("gripper") if isinstance(corps, dict) else None
                if est_gripper and isinstance(valeur, (int, float)) and float(valeur) <= 35.0:
                    # la fermeture vient d'être COMMANDÉE : la pince met du temps
                    # à se refermer physiquement. On attend avant de mesurer,
                    # sinon l'angle relevé est encore celui de la position ouverte.
                    self.sandbox.wait_idle()
                    time.sleep(1.2)
                    try:
                        angle_final = self._angle_pince()
                        collision = bool(angle_final is not None and angle_final > 3.0)
                        if isinstance(resultat, dict):
                            resultat.update(self._verifier_prise(collision=collision))
                    except Exception:  # noqa: BLE001
                        pass
                return resultat
            return {"ok": False, "erreur": f"méthode inconnue : {methode!r} (GET ou POST)"}
        except SandboxError as e:
            self.note("observation", f"API {methode} {chemin} en échec : {e}")
            return {"ok": False, "erreur": str(e)}


ACTIONS = {"api", "observe", "ask", "done", "impossible"}


def extraire_commande(texte: str) -> dict | None:
    """Extrait l'encadré MACHINE <cmd>{...}</cmd> du message de l'agent.

    Le bloc <cmd> est le seul endroit où l'action technique apparaît : il a la
    priorité absolue sur tout autre parsing. Retourne le dict (action, method,
    path, body...) ou None s'il n'y a pas de bloc exploitable, même si le reste
    du message ressemble à du JSON (le modèle garde parfois l'ancien format).
    """
    for m in re.finditer(r"<cmd>(.*?)</cmd>", texte or "", re.DOTALL):
        payload = m.group(1).strip()
        i = payload.find("{")
        while i != -1:
            try:
                d, _ = json.JSONDecoder().raw_decode(payload[i:])
                if isinstance(d, dict) and d.get("action") in ACTIONS:
                    return d
            except json.JSONDecodeError:
                pass
            i = payload.find("{", i + 1)
    return None


def narration_fiable(texte: str, repli: str = "") -> str:
    """Garde une narration seulement si elle est vraiment lisible en français.

    Le modèle peut s'effondrer (monologue intérieur en chinois, JSON corrompu,
    préambule de raisonnement) : dans ce cas on ne montre RIEN de cet échange à
    l'utilisateur et on retombe sur le repli fourni (le plus souvent un résumé
    de scène en français). Règles d'acceptation :
      - pas de caractère hors latin (chinois, cyrillique, arabe...) ;
      - très peu de ponctuation de code ou de données ({, }, ", ->, =, _dans les
        espaces) ;
      - un texte d'au moins 15 signes et pas plus de 25 % de chiffres ;
      - pas de marqueurs de raisonnement collés (« OK go », « 不 », « JSON »...).
    """
    propre = narration_texte(texte)
    if len(propre) < 15:
        return repli
    # fuites d'API dans la narration visible : noms de route, verbes HTTP,
    # champs de corps, coordonnées brutes de commande. L'utilisateur n'a
    # rien à faire de ça : c'est du pilotage interne.
    if re.search(
        r"(?i)\b(GET|POST|PUT|DELETE|/move/|/state/|/image/|/sandbox/|"
        r"path\b|body\b|method\b|narration\b|gripper\b|"
        r"pose/manipulator|/api/|endpoint\b|curl\b|json\b)",
        propre,
    ):
        return repli
    # caractères non latins (CJK, cyrillique, arabe...), tolérance très faible
    non_latin = len(re.findall(r"[\u2E80-\u9FFF\u0600-\u06FF\u0400-\u04FF]", propre))
    if non_latin > 2 or non_latin / max(len(propre), 1) > 0.05:
        return repli
    # résidus de code : accolades JSON, flèches, index. PAS les signes du
    # français naturel (le deux-points et les guillemets sont normaux en prose).
    if re.search(r"[{}]|->|\[|\]|\bpath\b|\bbody\b|\bmethod\b", propre):
        return repli
    if re.search(r"\b(JSON|OK go|OK\.|go\.|null|NaN|true|false)\b", propre):
        return repli
    # texte trop numéroté : ce n'est pas de la prose
    chiffres = len(re.findall(r"[0-9]", propre))
    if chiffres / max(len(propre), 1) > 0.12:
        return repli
    return propre


def extraire_champ_texte(texte: str, champs=("narration", "explanation", "question", "decision")) -> str:
    """Rend le contenu du premier champ texte trouvé, même si le JSON est cassé.

    Le modèle casse parfois son JSON en fin de réponse (guillemets dans la
    valeur, accolades non fermées...) : « explanation » démarre alors une longue
    phrase française qui traîne avec elle tout le bloc technique. On extrait la
    valeur par regex, jusqu'au prochain guillemet ou la fin de saisie, puis on
    nettoie : l'utilisateur ne voit que la phrase française.
    """
    t = texte or ""
    for champ in champs:
        m = re.search(rf'"{champ}"\s*:\s*"([^"]*)', t, re.DOTALL)
        if not m:
            continue
        brut = m.group(1)
        brut = re.split(r"\\n\s*\"|\"\s*,|\}\s*,?\s*\"|<\|", brut)[0]
        brut = brut.replace("\\n", " ").replace('\\"', '"')
        propre = narration_texte(brut)
        if len(propre) >= 12:
            return propre
    return ""


def narration_texte(texte: str) -> str:
    """Tire le meilleur texte français d'une réponse brute, sans code ni JSON.

    Le modèle casse parfois son JSON en montant un monologue intérieur (anglais,
    chinois, « OK go », paires "clé": valeur...). On ne cherche pas à nettoyer
    ça ligne à ligne : on découpe la réponse en fragments et on ne garde QUE les
    fragments ressemblant à une vrai phrase française, puis on les recolle. Ce
    qui n'est pas clairement de la prose disparaît.
    """
    t = (texte or "")
    # 1) retire les blocs de code forts (```lang ..., ```), les balises et les
    # paires JSON simples "clé": valeur, pour laisser moins de bruit à trier.
    t = re.sub(r"```[a-zA-Z]*", "\n", t)
    t = re.sub(r"</?[a-zA-Z_][^>]*>", " ", t)
    t = re.sub(r'"[A-Za-z_0-9]+"\s*:', "\n", t)   # laisse une coupure à chaque "clé":
    # 1bis) coupe AVANT un identifiant technique type move_pose, gripper_0... :
    # la phrase française le précède souvent dans le même morceau.
    t = re.sub(r"\s(?=[a-z]+_[a-z][\w]*)", "\n", t)

    # 2) découpe en fragments sur tout marqueur technique (. { } [ ] " -> = _ entre
    # mots) et sur les retours à la ligne (la prose suit souvent une coupure JSON).
    morceaux = re.split(r"[\n\r{}[\]\"`]+|->|\s_\s|\s=\s|:\s", t)

    # 3) ne garde que les fragments qui parlent vraiment français :
    #   - quelques mots minimum, pas un simple « OK go » ;
    #   - lettres majoritairement latines (pas de CJK/russe/arabe) ;
    #   - pas une avalanche de chiffres ;
    #   - pas de marqueurs techniques restants (null, JSON, true...).
    bons: list[str] = []
    interdits = re.compile(r"\b(JSON|null|Nan|NaN|true|false|OK go|go\b)", re.IGNORECASE)
    non_latin = re.compile(r"[\u2E80-\u9FFF\u0600-\u06FF\u0400-\u04FF]")
    for brut in morceaux:
        frag = brut.strip(" \t-–—.,;:!?«»()\"'")
        if len(frag) < 12:
            continue
        if interdits.search(frag):
            continue
        non_lat = non_latin.findall(frag)
        if len(non_lat) > 1 or len(non_lat) / max(len(frag), 1) > 0.03:
            continue
        chiffres = len(re.findall(r"[0-9]", frag))
        if chiffres / max(len(frag), 1) > 0.15:
            continue
        # quelques mots d'espaces (pas un seul mot-clé isolé)
        if len(frag.split()) < 3:
            continue
        bons.append(frag)

    # 4) recolle. Un seul fragment suffit : c'est la plupart du temps la narration.
    if not bons:
        return ""
    out = " ".join(bons)
    out = re.sub(r"\s+", " ", out).strip()
    out = re.sub(r"\s+([,;:.!?])", r"\1", out)
    return out


def extraire_action(texte: str):
    """Rend l'objet action JSON contenu dans la réponse de l'agent, ou None."""
    t = (texte or "").strip()
    if t.startswith("```"):
        t = re.sub(r"^```[a-zA-Z]*\s*", "", t)
        t = re.sub(r"\s*```\s*$", "", t)
    i = t.find("{")
    while i != -1:
        try:
            d, _ = json.JSONDecoder().raw_decode(t[i:])
            if isinstance(d, dict) and d.get("action") in ACTIONS:
                return d
        except json.JSONDecodeError:
            pass
        i = t.find("{", i + 1)
    return None
