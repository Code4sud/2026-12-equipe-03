"""Mission de scénario, découpée en quatre phases :

1. INSPECTER : UNE perception de la zone, figée en carte interne (positions
   de départ des cubes et des plateaux) — pas de fetch supplémentaire.
2. AGIR : les moves du scénario, puisés dans la CARTE (pas de re-perception
   pendant cette phase : ce sont les positions de départ qui font foi).
3. VÉRIFIER : nouvelle perception -> positions relevées, comparées à la
   carte de départ, puis test du but (cube bleu sur le plateau bleu ?).
4. REJOUER : si le but manque, refaire 2. et 3. à partir de la DERNIÈRE
   carte, dans la limite de `max_essais`.

Une perception = deux images (RGB + profondeur) traitées en une passe.
Les délais sont choisis courts : aucune pause longue, aucun fetch en double.
"""
from __future__ import annotations

from agent.agent import Agent

COULEURS = ("rouge", "orange", "jaune", "vert", "cyan", "bleu",
            "violet", "rose", "gris", "blanc", "noir", "marron")


class Carte:
    """Carte interne d'une inspection : cubes, plateaux, positions (x, y)."""

    def __init__(self, objets: list[dict]):
        self.objets = list(objets)

    @classmethod
    def depuis_scene(cls, objets: list[dict]) -> "Carte":
        return cls(objets)

    def cubes(self) -> list[dict]:
        return [o for o in self.objets if o["kind"] == "cube"]

    def plateaux(self) -> list[dict]:
        return [o for o in self.objets if o["kind"] == "tray"]

    def par_couleur(self, couleur: str, kind: str | None = None) -> list[dict]:
        """Objets d'une couleur, `kind` cube|tray si demandé."""
        pool = self.objets if kind is None else [o for o in self.objets if o["kind"] == kind]
        return [o for o in pool if o.get("color") == couleur]

    def resume(self) -> str:
        return ", ".join(f"{o['id']} {o['kind']} {o.get('color', '?')}"
                         f"@({o['x']:.3f},{o['y']:.3f})" for o in self.objets) or "zone vide"


def _couleur_apres(mots: list[str], mot: str) -> str | None:
    """La couleur annoncée après le mot « cube » ou « plateau » de la consigne."""
    for i, m in enumerate(mots):
        if mot in m and i + 1 < len(mots):
            suite = mots[i + 1]
            for c in COULEURS:
                if suite.startswith(c):
                    return c
    return None


def planifier(carte: Carte, consigne: str) -> list[dict]:
    """Actions à partir de la CARTE : « cube bleu » -> grasp(Cx) puis place(Py).

    Ne consulte que la carte figée à la phase 1 : les ids viennent des
    positions de départ, aucune perception en cours de route.
    """
    mots = consigne.lower().replace(".", " ").split()
    couleur_cube = _couleur_apres(mots, "cube")
    couleur_plateau = _couleur_apres(mots, "plateau") or couleur_cube
    if not couleur_cube:
        return []
    cubes = carte.par_couleur(couleur_cube, kind="cube")
    plateaux = carte.par_couleur(couleur_plateau, kind="tray")
    if not cubes or not plateaux:
        return []
    return [{"action": "grasp", "object": cubes[0]["id"]},
            {"action": "place", "destination": plateaux[0]["id"]}]


def but_atteint(carte_finale: Carte, couleur_cube: str, couleur_plateau: str,
                tol: float = 0.05) -> tuple[bool, str]:
    """Le cube de cette couleur est-il posé sur le plateau visé ?"""
    plateaux = carte_finale.par_couleur(couleur_plateau, kind="tray")
    if not plateaux:
        return False, f"plateau {couleur_plateau} absent de la carte finale"
    p = plateaux[0]
    proches = [c for c in carte_finale.par_couleur(couleur_cube, kind="cube")
               if abs(c["x"] - p["x"]) < tol and abs(c["y"] - p["y"]) < tol]
    if proches:
        return True, f"{proches[0]['id']} ({couleur_cube}) posé sur {p['id']}"
    return False, f"aucun cube {couleur_cube} à moins de {tol * 1000:.0f} mm de {p['id']}"


class Mission:
    """Orchestration 1 -> 2 -> 3 -> 4 d'un scénario, avec carte interne."""

    def __init__(self, agent: Agent, consigne: str, max_essais: int = 2):
        self.agent = agent
        self.consigne = consigne
        self.max_essais = max_essais
        self.cartes: list[Carte] = []

    # ---- phase 1 : inspecter + carte interne ----

    def cartographier(self, etape: str) -> Carte:
        """UNE perception (RGB + profondeur) figée en carte interne."""
        carte = Carte.depuis_scene(self.agent.scene())
        self.cartes.append(carte)
        self.agent.note("observation", f"carte [{etape}] : {carte.resume()}")
        return carte

    # ---- phases 2, 3, 4 : agir, vérifier, rejouer ----

    def executer(self) -> bool:
        """Boucle complète : moves -> re-inspection -> but ? -> nouvel essai."""
        mots = self.consigne.lower().replace(".", " ").split()
        couleur_cube = _couleur_apres(mots, "cube") or ""
        couleur_plateau = _couleur_apres(mots, "plateau") or couleur_cube

        for essai in range(1, self.max_essais + 1):
            depart = self.cartes[-1] if self.cartes else self.cartographier("départ")

            # phase 2 : moves du scénario, d'après la carte de départ
            actions = planifier(depart, self.consigne)
            if not actions:
                self.agent.note("observation",
                                "consigne non décomposable (couleur ou objet absent)")
                return False
            for action in actions:
                self.agent.executer_action(action)

            # phase 3 : re-inspection -> nouvelle carte, positions relevées
            fin = self.cartographier(f"vespérification essai {essai}")

            # phase 4 : le but est-il atteint ? Sinon, rejouer avec la
            # nouvelle carte (positions mises à jour).
            ok, detail = but_atteint(fin, couleur_cube, couleur_plateau)
            self.agent.note("verification", f"essai {essai} : {detail}")
            if ok:
                return True
        return False
