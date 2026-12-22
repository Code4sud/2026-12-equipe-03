"""Client HTTP de la sandbox iQANTO (IQ.Robotics.Sandbox).

Tous les appels a la sandbox passent ici : un seul endroit a connaitre,
lisible par le jury. L'URL vient de la variable d'environnement SANDBOX_URL.

La passerelle est capricieuse (coupures de connexion, 500 intermittents sur
/state/robot et /move/gripper) : chaque appel est donc rejoue quelques fois.
"""

from __future__ import annotations

import io
import os
import time

import httpx
import numpy as np
from PIL import Image

SANDBOX_URL = os.getenv("SANDBOX_URL", "http://paiper-sandox.tail21cccc.ts.net:3011")

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]


class SandboxError(RuntimeError):
    pass


def _reprise(fonction, essais: int = 4, pause: float = 1.0):
    """Rejoue un appel reseau coupe ou rejet en 500 par la passerelle."""
    derniere = None
    for i in range(essais):
        try:
            return fonction()
        except (httpx.TransportError, httpx.HTTPStatusError, SandboxError) as e:
            derniere = e
            time.sleep(pause * (i + 1))
    raise SandboxError(f"andbox injoignable : {derniere}")


class Sandbox:
    """Un bras SO101F simule, joignable en REST."""

    def __init__(self, base_url: str = SANDBOX_URL, timeout: float = 60.0):
        self.base_url = base_url.rstrip("/")
        self.http = httpx.Client(base_url=self.base_url, timeout=timeout)

    def _get(self, path: str):
        def faire():
            r = self.http.get(path)
            if r.status_code >= 500:
                raise SandboxError(f"{path} -> HTTP {r.status_code}")
            r.raise_for_status()
            return r
        return _reprise(faire)

    def _post(self, path: str, json=None):
        def faire():
            r = self.http.post(path, json=json)
            if r.status_code >= 500:
                raise SandboxError(f"{path} -> HTTP {r.status_code}")
            r.raise_for_status()
            return r
        return _reprise(faire)

    # ---------- etat ----------

    def state(self) -> dict:
        """Etat complet : status, joints, pose, move (voir RobotStateResponse)."""
        return self._get("/state/robot").json()["so101f"]

    def pose(self) -> dict:
        """Position de l'effecteur en metres + orientation en degres."""
        return self.state()["pose"]["data"]

    def joints(self) -> dict:
        return self.state()["joints"]["data"]

    def is_moving(self) -> bool:
        return bool(self.state()["move"]["data"].get("moving"))

    # ---------- mouvement ----------

    def move_pose(self, x: float, y: float, z: float) -> dict:
        """Deplace la pointe de la pince en (x, y, z) metres (repere base_link)."""
        return self._post("/move/pose/manipulator", {"x": x, "y": y, "z": z}).json()

    def move_joints(self, joints_deg: dict) -> dict:
        """Deplace les articulations en degres (5 articulations nommees)."""
        body = {k: float(v) for k, v in joints_deg.items() if k in JOINTS}
        return self._post("/move/joints/manipulator", body).json()

    def gripper(self, opening: float) -> dict:
        """Ouvre ou ferme la pince. Valeur en degres (0 = fermee, ~95 = ouverte).

        La passerelle repond parfois 500 alors que le mouvement part bien :
        on confirme par la position reelle de l'articulation.
        """
        cible = float(opening)
        try:
            avant = self.joints().get("gripper")
        except SandboxError:
            avant = None
        try:
            return self._post("/move/gripper", {"gripper": cible}).json()
        except SandboxError:
            # 500 : la commande a pu etre acceptee quand meme, on attend la cible
            t0 = time.time()
            while time.time() - t0 < 20:
                try:
                    g = self.joints().get("gripper")
                except SandboxError:
                    time.sleep(0.5)
                    continue
                if g is not None and abs(g - cible) < 2.0 and avant is not None and abs(g - avant) > 0.5:
                    return {"success": True, "status": "success_par_position"}
                time.sleep(0.5)
            return {"success": False, "status": "echec_pince"}

    def stop(self) -> dict:
        try:
            return self._post("/move/stop").json()
        except SandboxError as e:
            return {"success": False, "status": str(e)}

    def forward_kinematics(self, joints_deg: dict) -> dict:
        """Position de l'effecteur pour des angles donnes, sans bouger le bras."""
        return self._post("/kinematics/forward", joints_deg).json()

    # ---------- images ----------

    def _image(self, path: str) -> np.ndarray:
        contenu = self._get(path).content
        return np.array(Image.open(io.BytesIO(contenu)))

    def top_rgb(self) -> np.ndarray:
        """Camera couleur au-dessus de la scene, 1280x720 RGB."""
        return self._image("/image/top/rgb")

    def top_depth(self) -> np.ndarray:
        """Carte de profondeur vue de dessus, 1280x720 uint16 (0 = hors scene)."""
        return self._image("/image/top/depth")

    def gripper_rgb(self) -> np.ndarray:
        """Camera sur la pince, 800x600 RGB."""
        return self._image("/image/gripper/rgb")

    # ---------- scenarios ----------

    def load_scenario(self, scenario_id: str, seed: int | None = None) -> dict:
        corps = {"seed": seed} if seed is not None else {}
        return self._post(f"/sandbox/scenario/{scenario_id}", corps).json()

    def reset(self) -> dict:
        return self._post("/sandbox/reset").json()

    # ---------- attente ----------

    def wait_idle(self, max_seconds: float = 25.0, poll: float = 0.3,
                  attendre_pince: bool = True) -> dict:
        """Attend que le bras ET la pince ne bougent plus, rend l'état 'move' final.

        attendre_pince : surveille aussi gripper_executing et la stabilité de
        l'angle de la pince (elle se referme plus lentement que le bras ; une
        capture prise pendant sa fermeture donnerait un verdict faux).
        """
        t0 = time.time()
        while time.time() - t0 < max_seconds:
            try:
                st = self.state()
            except SandboxError:
                time.sleep(poll)
                continue
            move = st["move"]["data"]
            immobile = not (move.get("moving") or move.get("planning")
                            or move.get("executing")
                            or move.get("manipulator_executing")
                            or move.get("gripper_executing"))
            if immobile:
                if not attendre_pince:
                    return move
                try:
                    g1 = st["joints"]["data"].get("gripper")
                except Exception:  # noqa: BLE001
                    g1 = None
                if g1 is None:
                    return move
                time.sleep(poll)
                try:
                    g2 = self.joints().get("gripper")
                except SandboxError:
                    g2 = None
                if g2 is not None and abs(g2 - g1) < 0.5:
                    return move
                continue
            time.sleep(poll)
        return self.state()["move"]["data"]
