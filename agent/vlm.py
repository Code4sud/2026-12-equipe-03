"""Client VLM InternVL3 sur Oreus : perception visuelle des 3 caméras.

L'observation de la scène ne vient plus d'heuristiques de couleurs : on montre
les trois vues à InternVL3 (dessus RGB, dessus profondeur, pince) et il rend un
rapport JSON des objets, en coordonnées pixels de la caméra du dessus. Les
mesures métriques (mètres, profondeur) sont ensuite calculées localement dans
vision.py, à partir des pixels indiqués par le VLM.

Deux chemins d'envoi d'image, car la clé d'agent Oreus n'accepte pas forcément
`image_url` :
  1. `image_url` (data URI, compatible OpenAI) ;
  2. en repli, `files` via POST /api/inference/createFile (dépôt du fichier,
     puis référence dans le corps de la requête), le chemin utilisé par le
     reste du projet pour transmettre des images à l'agent PAIPER.
"""

from __future__ import annotations

import base64
import io
import json
import os
import re

import httpx
import numpy as np
from PIL import Image
from dotenv import load_dotenv

# .env chargé ici (et non seulement par le serveur) : les scripts hors serveur
# (tests, scénarios) trouvent aussi VLM_API_KEY / LLM_API_KEY.
load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, ".env"))

VLM_BASE_URL = os.getenv("VLM_BASE_URL", "https://app.oreus.ai/api/v1/external/inference")
VLM_API_KEY = os.getenv("VLM_API_KEY", os.getenv("LLM_API_KEY", ""))
VLM_MODEL = os.getenv("VLM_MODEL", "InternVL3-14B")
# Upload de fichier côté Oreus : POST .../files (multipart : file + purpose).
# Note : /api/inference/createFile n'existe pas sur cette API (404 vérifié).
VLM_CREATE_FILE = os.getenv("VLM_CREATE_FILE", "https://app.oreus.ai/api/v1/external/inference/files")
VLM_PURPOSE = os.getenv("VLM_PURPOSE", "user_data")   # seule valeur acceptée par l'API (vérifié)
VLM_ENVOI = os.getenv("VLM_ENVOI", "image_url")   # "image_url" ou "files"


class VLMError(RuntimeError):
    pass


PROMPT_VLM = """Tu es le système de perception visuelle du bras robotique simulé SO101F.
Tu reçois trois vues de la caméra :
  1. la caméra du dessus en couleurs (repère de l'image : largeur d'abord, puis hauteur,
     origine en haut à gauche, u horizontal vers la droite, v vertical vers le bas) ;
  2. la même caméra du dessus en profondeur (gris clair = proche de la caméra, gris
     foncé = loin, blanc = hors scène) ;
  3. la caméra située sur la pince (porte sur l'environnement rapproché).

Axes du simulateur, à ne pas déduire de l'image : X horizontal, Y profondeur, Z hauteur.

Mission : décrire la scène exactement comme elle est, sans rien inventer.
Décris les objets des familles suivantes : les cubes (petits et grands, colorés),
les plateaux (surfaces de dépose), les obstacles éventuels (autres objets, bras robotique).
Considère toute la surface : bords, fond, centre. Un cube masqué partiellement : signale-le.
Un objet tenu par la pince : état "saisi". Sinon "posé".

Pour chaque objet, rends un RECTANGLE en pixels de la vue du dessus :
rect_px = [u_min, v_min, u_max, v_max] (valeurs entières, 0..largeur-1 / 0..hauteur-1).
Le centre est calculé en dehors. La couleur doit être simple (rouge, bleu, vert,
jaune, orange, violet, cyan, rose, blanc, gris, noir). Taille : "petit", "moyen" ou "grand".

Réponds UNIQUEMENT par ce JSON, sans commentaire :
{
  "cubes": [
    {"couleur": "bleu", "taille": "petit", "rect_px": [u_min,v_min,u_max,v_max],
     "etat": "posé"|"saisi", "masque_partiel": true|false, "note": ""}
  ],
  "plateaux": [
    {"couleur": "bleu", "rect_px": [u_min,v_min,u_max,v_max], "etat": "vide"|"partiellement_occupe"|"occupe",
     "cubes_vue": ["bleu petit", "..."], "note": ""}
  ],
  "obstacles": [
    {"couleur": "gris", "rect_px": [u_min,v_min,u_max,v_max], "nature": "bras"|"autre", "note": ""}
  ],
  "incertitudes": ["..."]
}"""


# ---------- images ----------


def _jpeg(arr: np.ndarray, qualite: int = 85) -> bytes:
    """Encode une vue (uint8 RGB ou uint16 profondeur) en JPEG lisible pour le VLM."""
    a = np.asarray(arr)
    if a.dtype != np.uint8:
        vu = float(a.max())
        if a.ndim == 2:
            echelle = (a.astype(np.float32) / max(vu, 1.0) * 255).astype(np.uint8)
            a = np.stack([echelle] * 3, axis=-1)
        else:
            a = a.astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, format="JPEG", quality=qualite)
    return buf.getvalue()


def _data_uri(octets: bytes, mime: str = "image/jpeg") -> str:
    return f"data:{mime};base64," + base64.b64encode(octets).decode("ascii")


# ---------- extraction JSON ----------


def extraire_json_texte(texte: str) -> dict:
    """Prend le premier objet JSON servi hors code-fences, dans une réponse du VLM."""
    t = (texte or "").strip()
    if t.startswith("```"):
        t = re.sub(r"^```[a-zA-Z]*\s*", "", t)
        t = re.sub(r"\s*```\s*$", "", t)
    i = t.find("{")
    while i != -1:
        try:
            d, _ = json.JSONDecoder().raw_decode(t[i:])
            return d if isinstance(d, dict) else {}
        except json.JSONDecodeError:
            pass
        i = t.find("{", i + 1)
    raise VLMError(f"réponse du VLM sans JSON exploitable : {texte[:300]!r}")


# ---------- client ----------


class VLM:
    """Un modèle InternVL3 servi par Oreus, en accès multimodal."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        timeout: float = 600.0,
    ):
        self.base_url = (base_url or VLM_BASE_URL).rstrip("/")
        self.api_key = api_key if api_key is not None else VLM_API_KEY
        self.model = model or VLM_MODEL
        self.http = httpx.Client(timeout=timeout)

    @staticmethod
    def _redimensionner(arr: np.ndarray, cote_max: int = 768) -> np.ndarray:
        """Réduit l'image avant envoi : le VLM n'a pas besoin de la résolution
        native pour localiser des objets en pixels (les rectangles sont ensuite
        ramenés à la taille réelle dans vision.py via les dimensions d'origine)."""
        h, w = arr.shape[:2]
        if max(h, w) <= cote_max:
            return arr
        facteur = cote_max / float(max(h, w))
        nh, nw = int(round(h * facteur)), int(round(w * facteur))
        return np.asarray(Image.fromarray(arr).resize((nw, nh), Image.LANCZOS))

    def _creer_fichier(self, nom: str, octets: bytes, mime: str = "image/jpeg") -> dict:
        """Dépose un fichier sur Oreus (POST /api/v1/external/inference/files).

        Multipart : `file` (binaire) + `purpose` (exigé par l'API). Rend le
        corps JSON du dépôt (il contient l'identifiant sous `id`/`file_id`).
        """
        r = self.http.post(
            VLM_CREATE_FILE,
            headers={"Authorization": f"Bearer {self.api_key}"},
            files={"file": (nom, octets, mime)},
            data={"purpose": VLM_PURPOSE},
        )
        r.raise_for_status()
        return r.json()

    def _identifiant(self, d: dict, nom: str) -> str:
        for cle in ("id", "file_id", "fileId", "file"):
            if d.get(cle):
                return str(d[cle])
        raise VLMError(f"dépôt de {nom} : identifiant introuvable dans {json.dumps(d, ensure_ascii=False)[:300]}")

    def _envoyer(self, messages: list, file_ids: list | None = None) -> str:
        corps = {"model": self.model, "messages": messages, "stream": False}
        if file_ids:
            # `file_ids` est la seule forme acceptée pour joindre des fichiers
            # déjà déposés (vérifié : `files` est rejeté par la validation).
            corps["file_ids"] = file_ids
        url = self.base_url if self.base_url.endswith("/chat/completions") else self.base_url + "/chat/completions"
        r = self.http.post(
            url,
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            json=corps,
        )
        if r.status_code == 404:
            raise VLMError(self._erreur_modele_inconnu(url, r))
        r.raise_for_status()
        texte = (r.json()["choices"][0]["message"].get("content") or "").strip()
        for marqueur in ("model provider request failed", "provider request failed", "model not loaded"):
            if marqueur in texte.lower():
                raise VLMError(
                    f"l'agent Oreus {self.model!r} a renvoyé « {texte[:120]} » : le modèle VLM sous-jacent "
                    "n'est pas joignable côté Oreus (démarrage du conteneur ou endpoint du modèle à y vérifier). "
                    "Réessaie une fois le modèle actif, ou change VLM_MODEL dans .env."
                )
        return texte

    def _erreur_modele_inconnu(self, url: str, r) -> str:
        """Message clair quand le modèle/agent demandé n'existe pas côté Oreus."""
        dispo: list[str] = []
        try:
            m = self.http.get(
                self.base_url + "/models",
                headers={"Authorization": f"Bearer {self.api_key}"},
                timeout=15,
            )
            if m.status_code == 200:
                dispo = [d.get("id", "?") for d in m.json().get("data", [])]
        except Exception:  # noqa: BLE001
            pass
        if not dispo:
            dispo = ["(liste /models indisponible)"]
        return (
            f"modèle introuvable sur Oreus pour VLM_MODEL={self.model!r} ({url}, "
            f"corps={r.text[:120]!r}). Modèles exposés pour cette clé : {dispo}. "
            "Indique le bon identifiant d'agent VLM dans .env (VLM_MODEL) ou crée un agent "
            "InternVL3-14B côté Oreus et renseigne son identifiant."
        )

    # ---------- observation ----------

    def _parts_images(self, images: dict[str, bytes]) -> list:
        return [
            {"type": "image_url", "image_url": {"url": _data_uri(octets)}}
            for octets in images.values()
        ]

    def observer(self, top_rgb: np.ndarray, top_depth: np.ndarray, gripper_rgb: np.ndarray) -> dict:
        """Rend l'analyse JSON de la scène à partir des 3 vues de la sandbox.

        Les images sont réduites avant envoi (charge mémoire du VLM) : les
        rectangles rendus sont donc exprimés dans l'espace de l'image réduite.
        `_echelles` est renvoyé pour que vision.py les ramène à la résolution
        d'origine, seule exploitable pour la calibration pixel -> mètres.
        """
        if not self.api_key:
            raise VLMError("VLM_API_KEY (ou LLM_API_KEY) manquante : renseigne-la dans .env.")

        echelles = {}
        reduites = {}
        for nom, arr in (("top_rgb", top_rgb), ("top_depth", top_depth), ("gripper_rgb", gripper_rgb)):
            r = self._redimensionner(arr)
            reduites[nom] = r
            h0, w0 = arr.shape[:2]
            h1, w1 = r.shape[:2]
            echelles[nom] = [w0, h0, w1, h1]

        images = {
            "top_rgb": _jpeg(reduites["top_rgb"], qualite=82),
            "top_depth": _jpeg(reduites["top_depth"], qualite=82),
            "gripper_rgb": _jpeg(reduites["gripper_rgb"], qualite=78),
        }
        w_env, h_env = echelles["top_rgb"][2], echelles["top_rgb"][3]
        consigne = {
            "type": "text",
            "text": PROMPT_VLM
            + f"\n\nInformations de cadrage : caméra du dessus redimensionnée à "
              f"{w_env}x{h_env} pixels. Tous les rect_px doivent être exprimés dans "
              f"cette image réduite ({w_env} large, {h_env} haut).",
        }

        messages = [{"role": "user", "content": [consigne, *self._parts_images(images)]}]
        try:
            texte = self._envoyer(messages, file_ids=None)
        except httpx.HTTPStatusError:
            # repli : la clé n'exploite que les fichiers déposés (contournement image_url)
            fids = []
            for nom, octets in images.items():
                d = self._creer_fichier(f"{nom}.jpg", octets, "image/jpeg")
                fids.append(self._identifiant(d, nom))
            texte = self._envoyer([{"role": "user", "content": consigne["text"]}], file_ids=fids)

        brut = extraire_json_texte(texte)
        brut["_echelles"] = echelles
        return brut
