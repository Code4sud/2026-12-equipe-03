"""Consigne le recap des correctifs et des tests dans analyse_profondeur.txt."""
from pathlib import Path

RAPPORT = Path(__file__).resolve().parent / "captures" / "analyse_profondeur.txt"
txt = """
================================================================
[12] CORRECTIFS APPLIQUES ET TESTS (suite du tour)
================================================================
  Code modifie :
    - agent/vision.py : fond = MAX des niveaux dominants (>= 200 px), le sol
      etant toujours la chose la plus LOIN de la camera (exclut le bras, meme
      quand il couvre plus de la moitie du champ) ; profondeur de chaque objet
      lue UNIQUEMENT sur les pixels de scene (hors zeros et hors pixels du
      bras, seuil fond-40) ; flag "profondeur_incertaine" quand plus de la
      moitie des pixels de la region a ete ecarte ou quand toute la region est
      masquee (retour sur la mediane brute, jamais un faux 0).
    - agent/agent.py : _hauteur ne transmet plus hauteur_mm quand la region
      est incertaine (le modele re-observe au lieu de viser haut).
    - agent/alignement.py : SEUIL_PROFONDEUR du masque du bras 25 -> 40 mm
      (comme calibration.py) : les cubes de 25 mm ne peuvent plus entrer dans
      le masque du bras, la pointe mesuree ne peut plus devenir un coin de cube.

  Tests (captures/tests_correctifs.txt, ecrit par tests_correctifs.py) :
    A. Non-regression captures reelles : fond 1009, 3 cubes 25 mm, plateau
       2 mm, aucun flag incertain : TOUS OK.
    B. Preuve R1 (bras couvrant la moitie du champ) : l'ancien fond glissait
       a 1004 ; le nouveau reste 1009 ; aucune hauteur negative ; le cube sous
       le bras est flagge incertain ; _hauteur ne transmet plus de hauteur
       fausse ({"profondeur": 789, "profondeur_incertaine": true}) : OK.
    C. Preuve R2 (cube partiellement masque) : prof_med reste 984 (hauteur 25),
       pas de flag car la partie visible domine : OK.
    D. Preuve R2bis (cube tout masque) : flag incertain=True, prof_med rendu
       brut 789 sans jamais etre pris pour une hauteur : OK.
    E. Preuve seuil masque : cube 25 mm HORS masque (0 px), objet 50 mm DANS
       le masque (3600 px) : OK.

  RESULTAT GLOBAL : TOUS LES TESTS PASSENT.
  Reste a faire sur le robot reel : relancer un scenario S1 avec le serveur
  agent (port 8787) pour valider les correctifs en boucle ferme, puis
  re-calibrer si besoin (le seuil du masque a change).
"""
with RAPPORT.open("a", encoding="utf-8") as f:
    f.write(txt)
print("consigne ok")
