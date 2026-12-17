# Équipe 03 — Hackathon IA Code4Sud × Oreus



## Le projet

**Un agent IA pilote un bras robotique SO101F simulé (sandbox iQANTO) depuis un chat en langage naturel.** L'utilisateur dit « dépose le cube bleu sur le plateau bleu », l'agent observe la scène avec la caméra du dessus, décide, agit (saisir, déplacer, déposer), puis vérifie visuellement le résultat. Chaque étape est journalisée.

## Lancer le projet

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env          # renseigner LLM_API_KEY et LLM_BASE_URL
.venv/bin/python -m agent.calibration   # une fois : mesure la caméra du dessus
.venv/bin/python -m agent.server        # puis ouvrir http://127.0.0.1:8787
```

Test sans interface : `python scripts/test_scenario.py S1`

## Architecture

- `agent/sandbox.py` — client REST de la sandbox (état, move pose/joints/gripper, images, scénarios S1-S9), avec reprise automatique sur les coupures de la passerelle.
- `agent/vision.py` — segmentation de la vue du dessus (RGB + profondeur) : détecte cubes et plateaux, leur couleur, leur position.
- `agent/alignement.py` — asservissement visuel en boucle fermée : mesure le jacobien pixel→mètre à l'exécution et amène la pince sur sa cible en corrigeant l'écart à chaque pas.
- `agent/calibration.py` — homographie caméra mesurée en présentant la pince sur une grille de positions connues (`calibration.json`).
- `agent/agent.py` — boucle LLM (API compatible OpenAI) avec outils : `observer_scene`, `saisir_cube`, `deposer_au_point`, `deplacer_pose`, `pincer`, `arreter`, `charger_scenario`. Journal de toutes les décisions/commandes/vérifications.
- `agent/server.py` + `agent/static/index.html` — interface de chat web (FastAPI) avec les deux caméras en direct et le panneau de journal.
- `scripts/test_scenario.py` — test de bout en bout d'un scénario.

## Publier sur le site du hackathon

1. Complétez `projet.json`.
2. Ajoutez vos captures dans `captures/`.
3. Déposez votre vidéo de démo à la racine du dépôt, sous le nom `video.mp4`.
