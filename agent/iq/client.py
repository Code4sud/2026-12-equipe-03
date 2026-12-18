"""Client REST unique pour la sandbox iQANTO PAIPER (IQ.Robotics.Sandbox, SO-101F).

Tous les appels au simulateur passent par ce module : aucun autre endroit
ne touche au HTTP. L'URL vient de IQ_SANDBOX_URL (ou SANDBOX_URL), sinon de
la convention PAIPER_HOST + PAIPER_INDEX :
    http://paiper-sandox.tail21cccc.ts.net:3011

La passerelle est capricieuse (coupures, 500 intermittents) : chaque appel
est rejoué, et la pince est confirmée par la position réelle de l'articulation.
"""
import io
import os
import time
import threading
from typing import Optional, Tuple

import numpy as np
import requests
from PIL import Image


class SandboxError(RuntimeError):
    pass


class Sandbox:
    """REST client for one team sandbox (SO-101F in Gazebo)."""

    DEFAULT_HOST = "paiper-sandox.tail21cccc.ts.net"

    def __init__(self, base_url: Optional[str] = None, host: Optional[str] = None,
                 index: int = 1, timeout: float = 15.0):
        base_url = (base_url
                    or os.environ.get("IQ_SANDBOX_URL")
                    or os.environ.get("SANDBOX_URL"))
        if not base_url:
            host = host or os.environ.get("IQ_SANDBOX_HOST", self.DEFAULT_HOST)
            index = int(os.environ.get("IQ_SANDBOX_INDEX", index))
            base_url = f"http://{host}:{3010 + index}"
        self.base = base_url.rstrip("/")
        self.sim_url = os.environ.get("IQ_SIM_URL", self.base.replace(":3", ":6", 1))
        self.session = requests.Session()
        self.timeout = timeout
        self._req_lock = threading.Lock()
        self._last_request_at = 0.0
        self._min_request_interval = float(os.environ.get("IQ_MIN_REQUEST_INTERVAL", "0.25"))

    # ------------------------- low level -------------------------

    def _req(self, method: str, path: str, **kw):
        url = self.base + path
        last = None
        with self._req_lock:
            for attempt in range(5):
                elapsed = time.monotonic() - self._last_request_at
                if elapsed < self._min_request_interval:
                    time.sleep(self._min_request_interval - elapsed)
                try:
                    self._last_request_at = time.monotonic()
                    r = self.session.request(method, url, timeout=self.timeout, **kw)
                    if r.status_code >= 500:
                        last = SandboxError(f"{method} {path} -> HTTP {r.status_code}")
                        time.sleep(min(3.0, 0.5 + attempt))
                        continue
                    r.raise_for_status()
                    return r
                except (requests.ConnectionError, requests.Timeout) as e:
                    last = e
                    time.sleep(min(3.0, 0.5 + attempt))
        raise SandboxError(f"{method} {url} failed after retries: {last}")

    def get_json(self, path: str) -> dict:
        return self._req("GET", path).json()

    def post_json(self, path: str, payload: Optional[dict] = None) -> dict:
        return self._req("POST", path, json=payload or {}).json()

    # ------------------------- state -------------------------

    def state(self) -> dict:
        """Etat complet : status, joints (deg), pose (m, deg), move."""
        return self.get_json("/state/robot")["so101f"]

    def joints(self) -> dict:
        return self.state()["joints"]["data"]

    def pose(self) -> dict:
        return self.state()["pose"]["data"]

    def motion(self) -> dict:
        return self.state()["move"]["data"]

    def is_busy(self) -> bool:
        m = self.motion()
        return bool(m["planning"] or m["executing"] or m["manipulator_executing"]
                    or m["gripper_executing"] or m.get("moving"))

    # ------------------------- mouvement -------------------------

    def move_joints(self, shoulder_pan: float, shoulder_lift: float, elbow_flex: float,
                    wrist_flex: float, wrist_roll: float, wait: bool = True, poll: float = 0.25,
                    max_wait: float = 60.0) -> dict:
        """Déplace les articulations, en DEGRÉS."""
        payload = {"shoulder_pan": shoulder_pan, "shoulder_lift": shoulder_lift,
                   "elbow_flex": elbow_flex, "wrist_flex": wrist_flex, "wrist_roll": wrist_roll}
        out = self.post_json("/move/joints/manipulator", payload)
        if wait:
            out["final"] = self.wait_motion(poll, max_wait)
        return out

    def move_pose(self, x: float, y: float, z: float, wait: bool = True, poll: float = 0.25,
                  max_wait: float = 60.0) -> dict:
        """Déplace la pointe de la pince en (x, y, z) mètres (repère base_link)."""
        out = self.post_json("/move/pose/manipulator", {"x": x, "y": y, "z": z})
        if wait:
            out["final"] = self.wait_motion(max(poll, 0.5), max_wait)
        return out

    def move_gripper(self, target: float, wait: bool = True, poll: float = 0.25,
                     max_wait: float = 20.0) -> dict:
        """Ouvre/ferme la pince, en degrés (0 = fermée, ~94.9 = ouverte).

        La passerelle répond parfois 500 alors que la commande part bien :
        on confirme alors par la position réelle de l'articulation.
        """
        try:
            out = self.post_json("/move/gripper", {"gripper": float(target)})
        except SandboxError as e:
            out = {"success": False, "status": f"post_failed: {e}"}
        if wait:
            try:
                out["final"] = self.wait_motion(poll, max_wait)
            except SandboxError as e:
                out["final_error"] = str(e)
            g = self.joints().get("gripper")
            out["gripper_deg"] = g
            if g is not None and abs(g - float(target)) < 2.0:
                out["success"] = True
                out["status"] = "confirmed_by_joint"
        return out

    def stop(self) -> dict:
        try:
            return self.post_json("/move/stop")
        except SandboxError as e:
            return {"success": False, "status": str(e)}

    def wait_motion(self, poll: float = 0.25, max_wait: float = 60.0) -> dict:
        """Bloque jusqu'à la fin du mouvement courant ; rend le dernier état."""
        t0 = time.time()
        poll = max(poll, 0.5)
        last = self.motion()
        while (last.get("planning") or last.get("executing")
               or last.get("manipulator_executing")
               or last.get("gripper_executing") or last.get("moving")):
            if time.time() - t0 > max_wait:
                raise SandboxError("motion timeout after %.0fs" % (time.time() - t0))
            time.sleep(poll)
            last = self.motion()
        if last.get("has_result") and not last.get("success", False):
            raise SandboxError("motion failed: %s" % last.get("error_message"))
        return last

    # ------------------------- images -------------------------

    def _image(self, path: str) -> Tuple[Image.Image, np.ndarray]:
        r = self._req("GET", path)
        im = Image.open(io.BytesIO(r.content))
        return im, np.array(im)

    def top_rgb(self) -> Tuple[Image.Image, np.ndarray]:
        """(PIL.Image, np.uint8 HxWx3) caméra couleur au-dessus de la scène."""
        return self._image("/image/top/rgb")

    def top_depth(self) -> Tuple[Image.Image, np.ndarray]:
        """(PIL.Image, np.uint16 HxW) carte de profondeur du dessus (mm)."""
        return self._image("/image/top/depth")

    def gripper_rgb(self) -> Tuple[Image.Image, np.ndarray]:
        """(PIL.Image, np.uint8 HxWx3) caméra sur la pince."""
        return self._image("/image/gripper/rgb")

    # ------------------------- simulation -------------------------

    def load_scenario(self, scenario: str, seed: Optional[int] = None) -> dict:
        """Charge une scène S1..S9, seed optionnel pour le placement."""
        payload = {} if seed is None else {"seed": seed}
        return self.post_json(f"/sandbox/scenario/{scenario}", payload)

    def reset(self) -> dict:
        return self.post_json("/sandbox/reset")

    def kinematics_forward(self, joints_deg: dict) -> dict:
        """Cinématique directe : angles (deg) -> pose effecteur, sans bouger."""
        return self.post_json("/kinematics/forward", joints_deg)

    # ------------------------- helpers -------------------------

    def save_view(self, folder: str = "agent/iq/samples"):
        """Dump les trois vues caméra avec horodatage, pour le debug."""
        os.makedirs(folder, exist_ok=True)
        stamp = time.strftime("%H%M%S")
        im, _ = self.top_rgb(); im.save(f"{folder}/top_rgb_{stamp}.png")
        im, _ = self.top_depth(); im.save(f"{folder}/top_depth_{stamp}.png")
        im, _ = self.gripper_rgb(); im.save(f"{folder}/gripper_rgb_{stamp}.png")
        return folder


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Probe the sandbox")
    p.add_argument("--base-url", default=None)
    p.add_argument("--scenario", default=None, help="e.g. S1")
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args()

    sb = Sandbox(base_url=args.base_url)
    if args.scenario:
        print("load:", sb.load_scenario(args.scenario, args.seed))
        time.sleep(2.0)
    st = sb.state()
    print("status :", st["status"])
    print("joints :", {k: round(v, 2) for k, v in st["joints"]["data"].items()})
    print("pose   :", {k: round(v, 3) for k, v in st["pose"]["data"].items()})
    print("move   :", st["move"]["data"])
    print("views saved in", sb.save_view())
