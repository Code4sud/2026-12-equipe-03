"""Alignement de la pince sur un objet : asservissement visuel en boucle fermée.

Pourquoi pas une simple conversion pixel -> mètre : la caméra du dessus a une
parallaxe et la calibration garde quelques centimètres d'erreur, plus qu'un
cube. On ne vise donc jamais à l'aveugle. On regarde :

  1. où est la pince dans l'image (masque du bras = ce qui a changé depuis la
     scène de référence prise bras garé) ;
  2. où est l'objet dans l'image (vision, couleur) ;
  3. l'écart en pixels, converti en correction du bras par le JACOBIEN local,
     mesuré en direct par deux petites touches (on bouge de 3 cm, on regarde
     de combien la pince se déplace dans l'image) ;
  4. on recommence jusqu'à ce que la pince soit au-dessus de l'objet.

Ainsi aucune position n'est écrite en dur : le modèle se mesure à l'exécution.
"""

from __future__ import annotations

import time

import numpy as np

SEUIL_PROFONDEUR = 25      # le bras est plus près de la caméra que la scène
SEUIL_RGB = 55             # ou bien sa couleur a changé nettement
ZONE = (180, 1100, 120, 700)   # u_min, u_max, v_min, v_max de la table dans l'image


class SceneDeReference:
    """Scène photographiée bras garé : tout ce qui apparaît ensuite est le bras."""

    def __init__(self, sandbox, pose_repos=(0.106, 0.0, 0.238), pause=0.6):
        sandbox.move_pose(*pose_repos)
        time.sleep(pause)
        self.rgb = sandbox.top_rgb().astype(np.int16)
        self.profondeur = sandbox.top_depth().astype(np.int32)

    @classmethod
    def depuis_images(cls, rgb, profondeur) -> "SceneDeReference":
        ref = cls.__new__(cls)
        ref.rgb = np.asarray(rgb).astype(np.int16)
        ref.profondeur = np.asarray(profondeur).astype(np.int32)
        return ref

    def masque_bras(self, rgb: np.ndarray, profondeur: np.ndarray) -> np.ndarray:
        """Pixels où le bras est devant la scène de référence."""
        rgb = rgb.astype(np.int16)
        d = profondeur.astype(np.int32)
        plus_pres = (d > 0) & (self.profondeur > 0) & (d < self.profondeur - SEUIL_PROFONDEUR)
        change = np.abs(rgb - self.rgb).sum(axis=2) > SEUIL_RGB
        m = plus_pres | change
        u0, u1, v0, v1 = ZONE
        m[:, :u0] = False
        m[:, u1:] = False
        m[:v0, :] = False
        m[v1:, :] = False
        return m

    def pointe(self, sandbox):
        """Pixel (u, v) de l'extrémité de la pince, ou None si le bras n'est pas vu."""
        m = self.masque_bras(sandbox.top_rgb(), sandbox.top_depth())
        if m.sum() < 60:
            return None
        ys, xs = np.nonzero(m)
        # La base du bras est en bas de l'image ; la pince est le point le plus
        # éloigné de la base (le plus haut dans l'image).
        d2 = np.hypot(xs - 640.0, ys - 720.0)
        loin = d2 >= d2.max() - 10
        if loin.sum() < 5:
            loin = d2 >= d2.max() - 25
        return float(xs[loin].mean()), float(ys[loin].mean())


class ServoVisuel:
    """Amène la pince sur un pixel visé, en mesurant le jacobien à l'exécution."""

    def __init__(self, sandbox, reference: SceneDeReference, journal=None):
        self.sandbox = sandbox
        self.reference = reference
        self.journal = journal if journal is not None else []
        self.jacobien_inverse = None      # d(x, y) = J^-1 . d(u, v)
        self.pose_etalonnage = None

    def note(self, texte: str):
        self.journal.append(texte)

    # ---------- mesure du lien pixels <-> mètres ----------

    def _deplacer(self, x, y, z, essais: int = 4):
        """Déplacement avec reprise : la passerelle coupe parfois (HTTP 500)."""
        from agent.sandbox import SandboxError

        derniere = None
        for i in range(essais):
            try:
                r = self.sandbox.move_pose(x, y, z)
                if r.get("success"):
                    return True
                derniere = r.get("status")
            except SandboxError as e:
                derniere = str(e)
            time.sleep(0.8 * (i + 1))
        self.note(f"déplacement vers ({x:.3f}, {y:.3f}, {z:.3f}) abandonné après {essais} essais ({derniere})")
        return False

    def etalonner(self, x0: float = 0.20, y0: float = 0.0, z: float = 0.10, pas: float = 0.035):
        """Mesure le jacobien local : de combien la pince bouge dans l'image quand le bras bouge de `pas`.

        Un pas vers +x (ou +y) peut être injoignable près d'un bord de table : on
        essaie alors le pas inverse avant d'abandonner, et le signe est gardé
        dans le calcul.
        """
        self._deplacer(x0, y0, z)
        time.sleep(0.35)
        p0 = self.reference.pointe(self.sandbox)
        if p0 is None:
            raise RuntimeError("pince non visible pour étalonner le jacobien")

        def pas_mesure(dx, dy):
            if not self._deplacer(x0 + dx, y0 + dy, z, essais=2):
                return None
            time.sleep(0.35)
            p = self.reference.pointe(self.sandbox)
            self._deplacer(x0, y0, z, essais=2)
            time.sleep(0.3)
            return p

        p1 = pas_mesure(pas, 0.0)
        sx = 1.0
        if p1 is None:
            p1 = pas_mesure(-pas, 0.0)
            sx = -1.0
        p2 = pas_mesure(0.0, pas)
        sy = 1.0
        if p2 is None:
            p2 = pas_mesure(0.0, -pas)
            sy = -1.0

        if p1 is None or p2 is None:
            raise RuntimeError("pince perdue pendant l'étalonnage du jacobien")

        J = np.array([
            [(p1[0] - p0[0]) / (pas * sx), (p2[0] - p0[0]) / (pas * sy)],
            [(p1[1] - p0[1]) / (pas * sx), (p2[1] - p0[1]) / (pas * sy)],
        ], dtype=float)
        determinant = float(np.linalg.det(J))
        if abs(determinant) < 1e-3:
            raise RuntimeError(f"jacobien dégénéré (déterminant {determinant:.4f})")
        self.jacobien_inverse = np.linalg.inv(J)
        self.pose_etalonnage = (x0, y0, z)
        self.note(
            "jacobien mesuré : 1 cm de bras = "
            f"{np.linalg.norm(J[:, 0]) * 0.01:.1f} px en x, {np.linalg.norm(J[:, 1]) * 0.01:.1f} px en y"
        )
        return self.jacobien_inverse

    # ---------- asservissement ----------

    def viser(self, cible_px, depart, z: float, tol_px: float = 9.0,
              iterations: int = 8, pas_max: float = 0.03):
        """Amène la pince sur cible_px (u, v). Retourne (reussi, ecart_px, (x, y)).

        Le jacobien est mesuré SUR PLACE, autour du point de départ : il change
        beaucoup d'un bout à l'autre de la table et un jacobien pris au centre
        envoyait la pince hors de portée près des bords. Un pas refusé ne laisse
        jamais x, y sur une position injoignable.
        """
        x, y = float(depart[0]), float(depart[1])
        # Le jacobien ne dépend que de la zone et de la hauteur : on le réutilise
        # s'il a été mesuré assez près, pour ne pas refaire 5 déplacements à
        # chaque recentrage (et risquer une collision à basse hauteur).
        proche = (
            self.jacobien_inverse is not None
            and self.pose_etalonnage is not None
            and abs(x - self.pose_etalonnage[0]) < 0.06
            and abs(y - self.pose_etalonnage[1]) < 0.06
            and abs(z - self.pose_etalonnage[2]) < 0.08
        )
        if not proche:
            try:
                self.etalonner(x, y, z, pas=0.02 if z < 0.06 else 0.035)
            except RuntimeError as e:
                self.note(f"jacobien local non mesuré ({e}) : on garde le précédent")
                if self.jacobien_inverse is None:
                    return False, None, (x, y)
        self._deplacer(x, y, z)
        time.sleep(0.3)

        dernier = None
        for i in range(iterations):
            pince = self.reference.pointe(self.sandbox)
            if pince is None:
                self.note(f"visée pas {i + 1} : pince non visible")
                break
            err = np.array([cible_px[0] - pince[0], cible_px[1] - pince[1]])
            ecart_px = float(np.linalg.norm(err))
            dernier = ecart_px
            self.note(
                f"visée pas {i + 1} : pince ({pince[0]:.0f}, {pince[1]:.0f}), "
                f"cible ({cible_px[0]:.0f}, {cible_px[1]:.0f}), écart {ecart_px:.0f} px"
            )
            if ecart_px <= tol_px:
                return True, ecart_px, (x, y)
            delta = self.jacobien_inverse @ err
            norme = float(np.linalg.norm(delta))
            if norme > pas_max:
                delta = delta * (pas_max / norme)
            x2, y2 = x + float(delta[0]), y + float(delta[1])
            if not self._deplacer(x2, y2, z, essais=1):
                # pas refusé (hors de portée) : demi-pas, sinon on RESTE sur la
                # dernière position valide (jamais sur la position refusée)
                x2, y2 = x + float(delta[0]) / 2, y + float(delta[1]) / 2
                if not self._deplacer(x2, y2, z, essais=1):
                    self.note(f"visée pas {i + 1} : déplacement refusé, on reste à ({x:.3f}, {y:.3f})")
                    break
            x, y = x2, y2
            time.sleep(0.25)
        return False, dernier, (x, y)

    def corriger_en_place(self, cible_px, z: float, tol_px: float = 7.0, iterations: int = 2, pas_max: float = 0.02):
        """Petites retouches à hauteur basse, quand la pince approche l'objet."""
        if self.jacobien_inverse is None:
            return False, None
        etat = self.sandbox.state()
        x = etat["pose"]["data"]["x"]
        y = etat["pose"]["data"]["y"]
        for i in range(iterations):
            pince = self.reference.pointe(self.sandbox)
            if pince is None:
                break
            err = np.array([cible_px[0] - pince[0], cible_px[1] - pince[1]])
            ecart = float(np.linalg.norm(err))
            if ecart <= tol_px:
                return True, ecart
            delta = self.jacobien_inverse @ err
            norme = float(np.linalg.norm(delta))
            if norme > pas_max:
                delta = delta * (pas_max / norme)
            x, y = x + float(delta[0]), y + float(delta[1])
            self.sandbox.move_pose(x, y, z)
            time.sleep(0.25)
        pince = self.reference.pointe(self.sandbox)
        if pince is None:
            return False, None
        return False, float(np.hypot(cible_px[0] - pince[0], cible_px[1] - pince[1]))
