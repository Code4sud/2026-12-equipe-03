# ArmPilot

**Hackathon IA Code4Sud × Oreus 2026 · Équipe 03 · École Ri7 et Simplon**

> « Dépose le cube bleu sur le plateau bleu. »

Avec ArmPilot, on décrit le résultat souhaité en français. L’agent utilise les images de la scène pour repérer les objets, puis pilote un bras robotique SO101F simulé dans PAIPER. Deux vues caméra et un journal permettent de suivre la mission depuis le navigateur.

## Ce que montre la démonstration

Le défi tient à l’écart entre ce que voit la caméra et ce que fait le bras. Quelques centimètres d’erreur peuvent suffire pour que la pince se ferme à côté du cube. Pour affiner la visée, nous mesurons comment de petits déplacements du bras se traduisent dans l’image. Le contrôleur peut alors corriger l’écart entre la pince et la cible.

| Étape | Ce qu’on peut vérifier à l’écran |
| --- | --- |
| Repérage | Sur la vue du dessus, comparer les objets visibles aux couleurs et positions détectées. |
| Décision | Dans le journal, suivre les actions que Mistral propose à partir de la consigne et de l’observation. |
| Manipulation | Sur les deux caméras, suivre l’approche de la pince, la prise et le déplacement du cube. |
| Vérification | Après l’ouverture de la pince, contrôler que le cube bleu se trouve sur le plateau bleu. |

Le prototype dépend de la calibration, de la visibilité des objets et de la disponibilité du simulateur. Si la vue finale ne permet pas de confirmer le dépôt, le résultat reste à vérifier.

## Essayer la mission depuis le chat

> **Simulation partagée.** Réserver le bras avec l’équipe avant d’ouvrir le chat. Sur cette branche, la page lance une observation au chargement. Cette opération peut ramener le bras au repos pour dégager la caméra, y compris lors d’une simple question.

1. Démarrer le serveur en suivant les instructions ci-dessous.
2. Ouvrir le [chat](http://127.0.0.1:8787/) et sélectionner le scénario **S1**, puis cliquer sur **Charger**. Le chargement du scénario modifie la scène.
3. Vérifier la présence d’un cube bleu et d’un plateau bleu sur la [vue de supervision](http://127.0.0.1:8787/vues).
4. Envoyer la consigne « Dépose le cube bleu sur le plateau bleu. »
5. Comparer le compte rendu de l’agent avec la position finale du cube sur la caméra du dessus.

## Installation locale

Prévoir Python 3.10 ou plus récent, une clé d’accès au déploiement Oreus de l’équipe et un accès réseau à la simulation iQANTO sur PAIPER. Exécuter les commandes depuis la racine du dépôt.

### 1. Installer les dépendances

**Windows avec PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**Linux ou macOS**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

### 2. Configurer les accès

Créer un fichier local `.env` à la racine du dépôt. Remplacer les deux valeurs entre chevrons. Garder la clé confidentielle et le fichier hors de Git.

```dotenv
LLM_API_KEY=<cle_Oreus>
LLM_BASE_URL=https://app.oreus.ai/api/v1/external/inference
LLM_MODEL=hackathon-team-3.paiper-agent.1
SANDBOX_URL=<URL_de_base_du_simulateur>
PORT=8787
```

### 3. Lancer le serveur

| Système | Commande |
| --- | --- |
| Windows | `.\.venv\Scripts\python.exe -m agent.server` |
| Linux ou macOS | `.venv/bin/python -m agent.server` |

Le serveur expose le [chat](http://127.0.0.1:8787/) et la [supervision](http://127.0.0.1:8787/vues). Ces deux adresses sont locales à la machine qui exécute le serveur.

## Tester la partie robotique séparément

Le [script S1](scripts/test_scenario.py) charge la scène, recherche les deux objets bleus, tente la prise et le dépôt, puis vérifie la proximité du cube et du centre du plateau. **Il commande le bras sans passer par Mistral.** Ce test permet d’isoler un problème de vision ou de mouvement lors du diagnostic.

Une [calibration](agent/calibration.json) est déjà fournie. La recalibration déplace le bras sur une grille et peut remplacer les mesures enregistrées. Réserver cette opération à un changement de configuration de la caméra ou du simulateur, après sauvegarde du fichier.

Contrairement au serveur web, ces deux scripts ne chargent pas automatiquement le fichier `.env`. Dans PowerShell, définir `SANDBOX_URL` avec la même valeur que dans ce fichier, puis choisir l’opération souhaitée.

```powershell
$env:SANDBOX_URL = "<URL_de_base_du_simulateur>"
```

| Opération | Windows PowerShell |
| --- | --- |
| Lancer le test S1 | `.\.venv\Scripts\python.exe scripts/test_scenario.py S1` |
| Recalibrer si nécessaire | `.\.venv\Scripts\python.exe -m agent.calibration` |

## Architecture

| Composant | Rôle |
| --- | --- |
| [Agent](agent/agent.py) | Transmet la consigne et l’observation à Mistral Small 4 via Oreus. Le modèle choisit les appels à effectuer et reçoit leurs résultats. |
| [Vision](agent/vision.py) | Utilise NumPy et SciPy pour distinguer cubes et plateaux à partir de la couleur et de la profondeur. |
| [Calibration](agent/calibration.py) | Convertit les positions dans l’image en coordonnées estimées dans le repère du bras. |
| [Alignement](agent/alignement.py) | Mesure la relation locale entre mouvements et pixels pour corriger la visée. |
| [Client du simulateur](agent/sandbox.py) | Lit les images et l’état du robot et transmet les commandes via HTTPX. |
| [Serveur](agent/server.py) | Relie FastAPI au [chat](agent/static/index.html), aux [caméras](agent/static/vues.html) et au journal des actions. |

## Équipe 03

| Membre | École | GitHub |
| --- | --- | --- |
| Adrien COLAS | École Ri7 | [@ColasAdrienPro](https://github.com/ColasAdrienPro) |
| Sylvain MEUNIER | École Ri7 | [@SylMeu13](https://github.com/SylMeu13) |
| Yannis MOUTIEZ | Simplon | [@Maindargent](https://github.com/Maindargent) |
| Filip RIZOV | Simplon | [@frizov](https://github.com/frizov) |
