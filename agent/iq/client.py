"""Thin client for the iQANTO PAIPER sandbox REST API.

Every agent interaction goes through this module so the rest of the code
never touches raw HTTP. Base URL comes from IQ_SANDBOX_URL or the
PAIPER_HOST + PAIPER_INDEX convention:
    http://paiper-sandox.tail21cccc.ts.net:3011
"""
import io
import json
import os
import time

import numpy as np
import requests
from typing import Optional, Tuple

from PIL import Image


class SandboxError(RuntimeError):
    pass


class Sandbox:
    """REST client for one team sandbox (SO-101F in Gazebo)."""

    DEFAULT_HOST = "paiper-sandox.tail21cccc.ts.net"

    def __init__(self, host: Optional[str] = None, index: int = 1, timeout: float = 15.0):
        host = host or os.environ.get("IQ_SANDBOX_HOST", self.DEFAULT_HOST)
        index = int(os.environ.get("IQ_SANDBOX_INDEX", index))
        self.base = f"http://{host}:{3010 + index}"
        self.sim_url = f"http://{host}:{6080 + index}"
        self.session = requests.Session()
        self.timeout = timeout

    # ------------------------- low level -------------------------

    def _req(self, method: str, path: str, **kw):
        url = self.base + path
        for attempt in range(3):
            try:
                r = self.session.request(method, url, timeout=self.timeout, **kw)
                if r.status_code >= 500:
                    time.sleep(1.0 + attempt)
                    continue
                r.raise_for_status()
                return r
            except requests.ConnectionError:
                time.sleep(1.0 + attempt)
        raise SandboxError(f"{method} {url} failed after retries")

    def get_json(self, path: str) -> dict:
        return self._req("GET", path).json()

    def post_json(self, path: str, payload: Optional[dict] = None) -> dict:
        return self._req("POST", path, json=payload or {}).json()

    # ------------------------- state -------------------------

    def state(self) -> dict:
        """Full robot state: status, joints (deg), pose (m, deg), move."""
        return self.get_json("/state/robot")["so101f"]

    def joints(self) -> dict:
        return self.state()["joints"]["data"]

    def pose(self) -> dict:
        return self.state()["pose"]["data"]

    def motion(self) -> dict:
        return self.state()["move"]["data"]

    def is_busy(self) -> bool:
        m = self.motion()
        return bool(m["planning"] or m["executing"] or m["manipulator_executing"] or m["gripper_executing"])

    # ------------------------- move -------------------------

    def move_joints(self, shoulder_pan: float, shoulder_lift: float, elbow_flex: float,
                    wrist_flex: float, wrist_roll: float, wait: bool = True, poll: float = 0.25,
                    max_wait: float = 60.0) -> dict:
        """Move to joint angles in DEGREES (MoveIt plans each joint)."""
        payload = {"shoulder_pan": shoulder_pan, "shoulder_lift": shoulder_lift,
                   "elbow_flex": elbow_flex, "wrist_flex": wrist_flex, "wrist_roll": wrist_roll}
        out = self.post_json("/move/joints/manipulator", payload)
        if wait:
            out["final"] = self.wait_motion(poll, max_wait)
        return out

    def move_pose(self, x: float, y: float, z: float, wait: bool = True, poll: float = 0.25,
                  max_wait: float = 60.0) -> dict:
        """Move end effector to cartesian position in METERS (robot base frame,
        origin 2 cm above table surface, per Annex C)."""
        out = self.post_json("/move/pose/manipulator", {"x": x, "y": y, "z": z})
        if wait:
            out["final"] = self.wait_motion(poll, max_wait)
        return out

    def move_gripper(self, target: float, wait: bool = True, poll: float = 0.25,
                     max_wait: float = 20.0) -> dict:
        """Gripper command; semantics (deg/percent) checked against /docs."""
        out = self.post_json("/move/gripper", {"gripper": target})
        if wait:
            out["final"] = self.wait_motion(poll, max_wait)
        return out

    def stop(self) -> dict:
        return self.post_json("/move/stop")

    def wait_motion(self, poll: float = 0.25, max_wait: float = 60.0) -> dict:
        """Block until the current motion finishes; returns last motion state."""
        t0 = time.time()
        last = self.motion()
        while self.is_busy():
            if time.time() - t0 > max_wait:
                raise SandboxError("motion timeout after %.0fs" % (time.time() - t0))
            time.sleep(poll)
            last = self.motion()
        if last.get("has_result") and not last.get("success", False):
            raise SandboxError("motion failed: %s" % last.get("error_message"))
        return last

    # ------------------------- images -------------------------

    def _image(self, path: str, depth: bool = False) -> Tuple[Image.Image, np.ndarray]:
        r = self._req("GET", path)
        im = Image.open(io.BytesIO(r.content))
        arr = np.array(im)
        return im, arr

    def top_rgb(self):
        """(PIL.Image, np.uint8 HxWx3) top camera colour view."""
        return self._image("/image/top/rgb")

    def top_depth(self):
        """(PIL.Image, np.uint16 HxW) top camera depth map (16-bit PNG)."""
        return self._image("/image/top/depth", depth=True)

    def gripper_rgb(self):
        """(PIL.Image, np.uint8 HxWx3) camera mounted on the gripper."""
        return self._image("/image/gripper/rgb")

    # ------------------------- simulation -------------------------

    def load_scenario(self, scenario: str, seed: Optional[int] = None) -> dict:
        """Load a scene: scenario in {'S1'..'S9'}, optional seed for layout."""
        payload = {} if seed is None else {"seed": seed}
        return self.post_json(f"/sandbox/scenario/{scenario}", payload)

    def reset(self) -> dict:
        return self.post_json("/sandbox/reset")

    def kinematics_forward(self, joints_deg: dict) -> dict:
        """Forward kinematics: joint angles (deg) -> end-effector pose."""
        return self.post_json("/kinematics/forward", joints_deg)

    # ------------------------- helpers -------------------------

    def save_view(self, folder: str = "agent/iq/samples"):
        """Dump the three camera views with timestamps, for debugging."""
        os.makedirs(folder, exist_ok=True)
        stamp = time.strftime("%H%M%S")
        im, _ = self.top_rgb(); im.save(f"{folder}/top_rgb_{stamp}.png")
        im, _ = self.top_depth(); im.save(f"{folder}/top_depth_{stamp}.png")
        im, _ = self.gripper_rgb(); im.save(f"{folder}/gripper_rgb_{stamp}.png")
        return folder


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Probe the sandbox")
    p.add_argument("--host", default=None)
    p.add_argument("--index", type=int, default=1)
    p.add_argument("--scenario", default=None, help="e.g. S1")
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args()

    sb = Sandbox(args.host, args.index)
    if args.scenario:
        print("load:", sb.load_scenario(args.scenario, args.seed))
        time.sleep(2.0)
    st = sb.state()
    print("status :", st["status"])
    print("joints :", {k: round(v, 2) for k, v in st["joints"]["data"].items()})
    print("pose   :", {k: round(v, 3) for k, v in st["pose"]["data"].items()})
    print("move   :", st["move"]["data"])
    folder = sb.save_view()
    print("views saved in", folder)
