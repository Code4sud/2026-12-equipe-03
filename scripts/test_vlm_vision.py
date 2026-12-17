"""Test hors sandbox du pipeline d'observation VLM : réponse du modèle simulée."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import agent.vision as vision  # noqa: E402


class VLMFaux:
    def observer(self, top_rgb, top_depth, gripper_rgb):
        return {
            "cubes": [
                {"couleur": "bleu", "taille": "petit", "rect_px": [400, 300, 460, 360], "etat": "pose", "masque_partiel": False},
                {"couleur": "rouge", "taille": "grand", "rect_px": [700, 500, 760, 560], "etat": "pose", "masque_partiel": True,
                 "note": "partiellement derriere le plateau"},
            ],
            "plateaux": [
                {"couleur": "vert", "rect_px": [50, 50, 250, 250], "etat": "vide"},
            ],
            "obstacles": [
                {"couleur": "gris", "rect_px": [900, 100, 1200, 200], "nature": "bras"},
            ],
            "incertitudes": ["zone de droite peu lumineuse"],
        }


def main():
    cal = {"H": [[0.001, 0, 0], [0, 0.001, 0], [0, 0, 1]], "z_calib": 0.10}
    rgb = np.zeros((720, 1280, 3), dtype=np.uint8)
    rgb[300:360, 400:460] = (0, 0, 220)
    rgb[500:560, 700:760] = (220, 30, 30)
    rgb[50:250, 50:250] = (30, 200, 60)
    prof = np.full((720, 1280), 300, dtype=np.uint16)
    prof[300:360, 400:460] = 275
    prof[500:560, 700:760] = 290
    grip = np.zeros((600, 800, 3), dtype=np.uint8)

    sc = vision.observer(VLMFaux(), rgb, prof, grip, cal=cal)
    print("cubes   :", [(c["id"], c["couleur"], c["taille"], c["x"], c["y"], c["hauteur_mm"], c["masque_partiel"])
                       for c in sc["cubes"]])
    print("plateaux:", [(p["id"], p["couleur"], p["x"], p["y"]) for p in sc["plateaux"]])
    print("obstacles:", [(o["id"], o["nature"], o["x"], o["y"]) for o in sc["obstacles"]])
    print("fond    :", sc["fond_profondeur"], "| incertitudes :", sc["incertitudes"])

    assert sc["cubes"][0]["couleur"] == "bleu" and abs(sc["cubes"][0]["hauteur_mm"] - 25.0) < 1e-6
    assert sc["cubes"][1]["masque_partiel"] is True
    assert sc["cubes"][1]["couleur"] == "rouge"
    assert len(sc["plateaux"]) == 1 and sc["plateaux"][0]["couleur"] == "vert"
    assert sc["obstacles"][0]["nature"] == "bras"
    assert sc["incertitudes"] == ["zone de droite peu lumineuse"]
    assert sc["fond_profondeur"] == 300.0
    print("TEST VISION OK")


if __name__ == "__main__":
    main()
