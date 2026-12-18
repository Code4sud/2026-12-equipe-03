"""Oreus agent client for PAIPER: the decision brain of the arm loop.

Calls the Oreus Inference API (OpenAI-compatible chat completions) with the
agent's API ID as the `model` field, sends the scene table + instruction as a
user message, and parses the single JSON action the agent must reply with.

Credentials never live in code: put them in agent/iq/.env (gitignored):
    OREUS_API_KEY=<agent API key, from Studio>
    OREUS_AGENT_ID=<Agent API ID, from Studio>
optional:
    OREUS_BASE_URL=https://app.oreus.ai/api/v1/external/inference
"""
import json
import os
import re

import requests

BASE_URL = os.environ.get("OREUS_BASE_URL", "https://app.oreus.ai/api/v1/external/inference")
ACTIONS = {"grasp", "place", "verify", "ask", "done", "impossible"}

SYSTEM_PROMPT = """Vous etes PAIPER-AGENT, le cerveau decisionnaire d'un bras
robotique 6 axes (SO-101F) dans un espace de travail simule.

A chaque tour vous recevez un JSON avec "instruction" (mission en francais),
"scene" (objets visibles : id, kind cube|tray, color, size petit|moyen|grand,
x et y en metres), "held" (id de l'objet tenu ou null), "history" (actions deja
executees et leurs verifications), "failure" (rapport du dernier echec ou
null). Python execute toutes les actions techniques ; vous ne produisez pas
d'appels REST, de coordonnees ou de commandes moteur.

Vous repondez par EXACTEMENT UN objet JSON, sans markdown, ni prose :
- {"action":"grasp","object":"<id_cube>","narration":"<francais>"}
- {"action":"place","destination":"<id_tray>","narration":"<francais>"}
- {"action":"verify","expectation":"<francais>","narration":"<francais>"}
- {"action":"ask","question":"<francais>","narration":"<francais>"}
- {"action":"done","explanation":"<francais>","narration":"<francais>"}
- {"action":"impossible","explanation":"<francais>","narration":"<francais>"}

Regles :
1. Referer les objets UNIQUEMENT par leur id de la "scene".
2. Une action par reponse, brut, sans ``` ni commentaire.
3. Jamais d'objet invente : si la scene ne contient pas ce que la consigne
   demande, repondre ask ou impossible.
4. AMBIGUITE OBLIGATOIRE : si PLUSIEURS objets correspondent a la consigne
   (ex. deux cubes bleus de tailles differentes pour "le cube bleu", une
   destination multiple, une regle incomplete), repondre ask avec une
   question qui nomme les candidats. Ne JAMAIS choisir au hasard : c'est
   la note "Autonomie" du jury qui en depend.
5. verify obligatoire apres le dernier placement d'une mission.
6. Saisir avant de poser ; impossible de saisir si held est non nul.
7. "object" et "destination" sont OBLIGATOIRES et doivent etre exactement
   des "id" de la "scene".
8. Si "failure" contient un echec Python, ne rejouez pas aveuglement : demander
   une nouvelle observation, demander clarification ou declarer impossible selon
   l'incertitude. Ne produisez pas de coordonnees de secours.
9. Ne reclamez pas de succes final sans une verification presente dans l'historique.
10. "narration" est reservee au francais courant, sans JSON, champ technique,
    coordonnee brute ou raisonnement interne. Une a deux phrases suffisent.
Toutes les chaines pour l'utilisateur en francais."""


def load_env(path: str = None):
    """Load agent/iq/.env into the process environment (no external dep)."""
    path = path or os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if not os.path.exists(path):
        return
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


class OreusAgentError(RuntimeError):
    pass


class OreusAgent:
    def __init__(self, api_key: str = None, agent_id: str = None, timeout: float = 60.0):
        load_env()
        self.api_key = api_key or os.environ.get("OREUS_API_KEY")
        self.agent_id = agent_id or os.environ.get("OREUS_AGENT_ID")
        if not self.api_key or not self.agent_id:
            raise OreusAgentError(
                "OREUS_API_KEY and OREUS_AGENT_ID missing: add them to agent/iq/.env "
                "(values come from Oreus Studio, Agents > your agent > API)."
            )
        self.timeout = timeout
        self.history = []
        # The Inference API takes the EXPOSED model id in `model`
        # (e.g. "hackathon-team-3.paiper-agent.1", from GET /models),
        # not the raw agent UUID. Override with OREUS_MODEL_ID, otherwise
        # it is discovered automatically on first call.
        self._model_id = os.environ.get("OREUS_MODEL_ID")

    def _resolve_model_id(self) -> str:
        if self._model_id:
            return self._model_id
        try:
            r = requests.get(BASE_URL + "/models",
                             headers={"Authorization": "Bearer " + self.api_key},
                             timeout=self.timeout)
            if r.status_code == 200:
                models = [m.get("id", "") for m in r.json().get("data", [])]
                for m in models:
                    if self.agent_id and self.agent_id in m:
                        self._model_id = m
                        return m
                for m in models:
                    if "paiper-agent" in m.lower():
                        self._model_id = m
                        return m
                if models:
                    self._model_id = models[0]
                    return models[0]
        except requests.RequestException:
            pass
        self._model_id = self.agent_id  # fallback: raw id
        return self._model_id

    # ---------------- public API ----------------

    def decide(self, instruction: str, scene: list, held=None, failure=None):
        """Ask the Oreus agent for the next action. Returns a dict action.

        The conversation grows turn by turn so the agent sees its own past
        decisions and their verification results (explainability + recovery).
        """
        payload = {
            "instruction": instruction,
            "scene": scene,
            "held": held,
            "history": self.history,
            "failure": failure,
        }
        reply = self._chat(json.dumps(payload, ensure_ascii=False))
        action = self._parse_action(reply)
        self.history.append({"action": action, "raw_reply": reply})
        return action

    def decide_once(self, instruction: str, scene: list, held=None, failure=None):
        """Stateless variant: same as decide() but without memory across calls."""
        payload = {"instruction": instruction, "scene": scene,
                   "held": held, "history": [], "failure": failure}
        return self._parse_action(self._chat(json.dumps(payload, ensure_ascii=False)))

    def record_result(self, ok: bool, detail: str = ""):
        """Feed the verification outcome of the last action back into history."""
        if self.history:
            self.history[-1]["verified"] = bool(ok)
            self.history[-1]["result"] = detail

    # ---------------- transport ----------------

    def _chat(self, user_message: str) -> str:
        headers = {
            "Authorization": "Bearer " + self.api_key,
            "Content-Type": "application/json",
        }
        body = {
            "model": self._resolve_model_id(),
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            "temperature": 0.0,
            "stream": False,
        }
        r = requests.post(BASE_URL + "/chat/completions", headers=headers,
                          json=body, timeout=self.timeout)
        if r.status_code >= 500:
            # one retry, with the explicit extra-token consent header the
            # Oreus docs describe for budget/consent conditions
            headers["X-Oreus-Allow-Extra-Ai-Token"] = "true"
            r = requests.post(BASE_URL + "/chat/completions", headers=headers,
                              json=body, timeout=self.timeout)
        if r.status_code != 200:
            raise OreusAgentError(f"Oreus API {r.status_code}: {r.text[:300]}")
        return r.json()["choices"][0]["message"]["content"]

    # ---------------- parsing (tolerant) ----------------

    @staticmethod
    def _parse_action(reply: str) -> dict:
        text = reply.strip()
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if not m:
            raise OreusAgentError(f"no JSON in agent reply: {text[:200]!r}")
        try:
            action = json.loads(m.group(0))
        except json.JSONDecodeError as e:
            raise OreusAgentError(f"invalid JSON in agent reply: {e}: {text[:200]!r}")

        # Normalise the schema drift we saw live: the agent sometimes says
        # "target" (or "obj") instead of the required "object".
        MAP_RENAME = {"target": "object", "obj": "object", "object_id": "object",
                      "tray": "destination", "dest": "destination",
                      "expectation": "expectation", "question": "question"}
        for key in list(action.keys()):
            canonical = MAP_RENAME.get(key)
            if canonical and canonical not in action:
                action[canonical] = action.pop(key)

        name = action.get("action")
        if name not in ACTIONS:
            raise OreusAgentError(f"unknown action {name!r} in {action}")

        # Validate required fields per action.
        if name == "grasp" and not action.get("object"):
            raise OreusAgentError(f"grasp without object: {action}")
        if name == "place" and not action.get("destination"):
            raise OreusAgentError(f"place without destination: {action}")
        narration = action.get("narration")
        if narration is not None and not isinstance(narration, str):
            raise OreusAgentError(f"narration must be text: {action}")
        return action


if __name__ == "__main__":
    sample = '{"action":"grasp","object":"cube_blue_1"}'
    wrapped = 'Voici ma decision :\n{"action":"verify","expectation":"cube bleu sur le plateau bleu"}'
    print(OreusAgent._parse_action(sample))
    print(OreusAgent._parse_action(wrapped))
    try:
        OreusAgent()
        print("credentials found: ready to call the agent")
    except OreusAgentError as e:
        print("credentials check:", e)
