"""Offline mock test of the Oreus-driven agent loop. No keys, no network, no simulator.

Fakes both external dependencies of agent/agent.py:
- FakeSandbox: answers canned robot state / images, records every move.
- FakeOreus: replays a scripted sequence of JSON actions (grasp -> place -> verify -> done).

Validates that Agent.discuter() drives the loop correctly: scene table -> decide ->
execute -> verify -> done, and that the journal tells the whole story for the jury.

    python3 scripts/test_agent_mock.py        (or: agent/iq/.venv/bin/python ...)
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from agent.agent import Agent  # noqa: E402


class FakeSandbox:
    """Mimics agent.iq.client.Sandbox without any HTTP call."""

    def __init__(self):
        self.moves = []
        self.grippers = []
        self.scenarios = []
        self._cube_present = True  # C1 visible until "grasped"
        self._held = False
        self._dropped = False
        self._gripper = 90.0
        self._pose = {"x": 0.106, "y": 0.0, "z": 0.238}

    # images: a 1280x720 RGB with one blue square, depth map flat
    def top_rgb(self):
        from PIL import Image
        rgb = np.zeros((720, 1280, 3), dtype=np.uint8)
        rgb[250:310, 780:840] = (30, 60, 220)  # blue tray blob ~ P1
        if self._cube_present:
            if self._dropped:
                rgb[260:300, 720:760] = (30, 60, 220)
            else:
                rgb[300:340, 480:520] = (30, 60, 220)  # blue cube blob ~ C1
        return Image.fromarray(rgb), rgb

    def top_depth(self):
        from PIL import Image
        depth = np.full((720, 1280), 1000, dtype=np.uint16)  # table at 1000 mm
        depth[300:340, 480:520] = 975  # cube top 25 mm above table
        return Image.fromarray(depth), depth

    def gripper_rgb(self):
        from PIL import Image
        rgb = np.zeros((600, 800, 3), dtype=np.uint8)
        if self._cube_present:
            rgb[230:370, 330:470] = (30, 60, 220)
        return Image.fromarray(rgb), rgb

    # motion
    def move_pose(self, x, y, z, **kw):
        self.moves.append((round(x, 3), round(y, 3), round(z, 3)))
        self._pose = {"x": float(x), "y": float(y), "z": float(z)}
        return {"success": True, "status": "ok"}

    def move_gripper(self, target, **kw):
        self.grippers.append(target)
        if target < 10:  # closing the gripper "picks up" C1
            self._cube_present = False
            self._held = True
            self._gripper = 5.0  # blocked joint angle: object between the fingers
        else:
            if self._held:
                self._dropped = True
            self._held = False
            self._cube_present = True
            self._gripper = float(target)
        return {"success": True, "status": "ok", "gripper_deg": target}

    def stop(self):
        return {"success": True}

    def load_scenario(self, scenario, seed=None):
        self.scenarios.append(scenario)
        self._cube_present = True
        self._held = False
        self._dropped = False
        return {"sucess": True}

    def state(self):
        return {"status": {"connected": True, "mode": "mock"},
                "joints": {"data": {"gripper": self._gripper}},
                "pose": {"data": dict(self._pose)},
                "move": {"data": {"planning": False, "executing": False,
                                  "manipulator_executing": False,
                                  "gripper_executing": False, "moving": False,
                                  "has_result": True, "success": True}}}

    def joints(self):
        return self.state()["joints"]["data"]

    def pose(self):
        return self.state()["pose"]["data"]


class FakeOreus:
    """Replays a scripted action sequence, like a well-behaved PAIPER-AGENT."""

    SCRIPT = [
        {"action": "grasp", "object": "C1"},
        {"action": "place", "destination": "P1"},
        {"action": "verify", "expectation": "cube bleu sur le plateau bleu"},
        {"action": "done", "explanation": "Mission accomplie : cube bleu déposé sur le plateau bleu."},
    ]

    def __init__(self):
        self.calls = []
        self._i = 0

    def decide(self, instruction, scene, held=None, failure=None):
        self.calls.append({"instruction": instruction, "scene": scene, "held": held, "failure": failure})
        action = self.SCRIPT[min(self._i, len(self.SCRIPT) - 1)]
        self._i += 1
        return action

    def record_result(self, ok, detail=""):
        pass


def main() -> int:
    # Calibration locale au faux repère image : évite de dépendre de la
    # calibration matérielle committée pour ce test hors ligne.
    H = np.array([[0.0001, 0.0, 0.166],
                  [0.0, 0.0001, -0.03],
                  [0.0, 0.0, 1.0]])
    cal = {"H": H.tolist()}

    fake_sb = FakeSandbox()
    fake_oreus = FakeOreus()
    a = Agent(sandbox=fake_sb, oreus=fake_oreus, servo=False)  # pas de vraie caméra en mock
    a.calibration = cal

    reponse = a.discuter("Dépose le cube bleu sur le plateau bleu.")
    print("réponse finale :", reponse)

    # --- assertions ---
    erreurs = []

    # the Oreus agent was called with a proper scene table (ids C/P, kind, color, x, y)
    scene0 = fake_oreus.calls[0]["scene"]
    if not any(o.get("id") == "C1" and o.get("kind") == "cube" for o in scene0):
        erreurs.append(f"C1 absent de la scène envoyée à Oreus: {scene0}")
    if not all({"id", "kind", "color", "x", "y"} <= set(o) for o in scene0):
        erreurs.append(f"champs manquants dans la scène: {scene0}")

    # grasp executed: gripper opened then closed, several pose moves
    if fake_sb.grippers != [45.0, 0.0, 90.0]:
        erreurs.append(f"séquence pince attendue [45, 0, 90], vue {fake_sb.grippers}")
    if any("0 cube(s) a cet endroit" in e["texte"] for e in a.journal):
        erreurs.append("le dépôt n'a pas été confirmé par une cube visible")
    if len(fake_sb.moves) < 6:
        erreurs.append(f"trop peu de move_pose: {fake_sb.moves}")

    # journal tells the story: observation, decision, commande, verification, reponse
    genres = [e["genre"] for e in a.journal]
    for attendu in ("observation", "decision", "commande", "verification", "reponse"):
        if attendu not in genres:
            erreurs.append(f"genre '{attendu}' absent du journal: {genres}")
    if "Mission accomplie" not in reponse:
        erreurs.append(f"réponse finale inattendue: {reponse!r}")

    print("\njournal :")
    for e in a.journal:
        print(f"  {e['genre']:12} | {e['texte'][:90]}")
    print(f"\nmoves : {fake_sb.moves}")
    print(f"pinces: {fake_sb.grippers}")

    if erreurs:
        print("\nÉCHEC :")
        for e in erreurs:
            print(" -", e)
        return 1
    print("\nRÉUSSI : boucle observe -> decide -> grasp -> place -> verify -> done OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
