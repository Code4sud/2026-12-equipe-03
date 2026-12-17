# Équipe 03 — Hackathon IA Code4Sud × Oreus

## Le projet

**Un agent IA pilote un bras robotique SO-101F simulé (sandbox iQANTO PAIPER) depuis un chat en langage naturel.** L'utilisateur dit « dépose le cube bleu sur le plateau bleu », l'agent observe la scène avec la caméra du dessus, décide, agit (saisir, déplacer, déposer), puis vérifie visuellement le résultat. Chaque étape est journalisée.

Le cerveau décisionnel est un **agent Oreus** (PAIPER-AGENT, construit dans Oreus Studio), appelé via l'Oreus Inference API ; la partie Python perçoit la scène, exécute les actions JSON de l'agent et vérifie.

## Lancer le projet

```bash
python3 -m venv agent/iq/.venv && agent/iq/.venv/bin/pip install -r requirements.txt
cp agent/iq/.env.example agent/iq/.env   # renseigner OREUS_API_KEY (clé fournie dans la conversation : sk-6-LgW98pNUwZXJxsVtB3pA)
agent/iq/.venv/bin/python -m agent.iq.calibration   # une fois : mesure la caméra du dessus (sandbox libre requise)
agent/iq/.venv/bin/python -m agent.server           # puis ouvrir http://127.0.0.1:8787
```

Tests : sans simulateur ni clés, `agent/iq/.venv/bin/python scripts/test_agent_mock.py` (boucle complète avec faux agent Oreus). 

## Architecture

- `agent/iq/client.py` — client REST unique de la sandbox (état, move pose/joints/gripper, images, scénarios S1-S9), reprise automatique sur les coupures de la passerelle, pince confirmée par l'angle réel de l'articulation.
- `agent/iq/perception.py` — segmentation de la vue du dessus (RGB + profondeur) : cubes et plateaux, couleur, position en mètres (calibration) et en pixels, repérage local `pixel_objet_proche`.
- `agent/iq/alignement.py` — asservissement visuel en boucle fermée (porté de la branche yannis) : jacobien pixel→mètre mesuré à l'exécution, la pince est amenée sur sa cible en corrigeant l'écart à chaque pas.
- `agent/iq/calibration.py` + `agent/iq/calibration.json` — homographie caméra mesurée en présentant la pince sur une grille de positions connues.
- `agent/iq/oreus_agent.py` — client de l'Oreus Inference API : résout automatiquement l'id de modèle exposé (`GET /models`, ex. `hackathon-team-3.paiper-agent.1`), parse tolérant des actions JSON.
- `agent/agent.py` — boucle observe → décide (agent Oreus) → agit → vérifie. Saisie en descente-en-prise (pince bloquée sur l'objet détectée par son angle) après alignement visuel sur la cible. Journal complet des décisions/commandes/vérifications. `servo=False` retombe sur le mouvement à position calculée.
- `agent/server.py` + `agent/static/index.html` — chat web (FastAPI) avec caméras en direct et panneau de journal.
- `scripts/test_scenario.py`, `scripts/test_agent_mock.py` — tests de bout en bout (réel / mocké).


