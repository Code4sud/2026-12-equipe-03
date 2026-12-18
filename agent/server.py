"""Serveur web de l'agent : chat + images caméra + journal des décisions.

Lancement :  python -m agent.server   puis  http://127.0.0.1:8787
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

from agent.agent import Agent  # noqa: E402
from agent.sandbox import Sandbox  # noqa: E402

RACINE = Path(__file__).resolve().parent.parent
STATIQUE = RACINE / "agent" / "static"

app = FastAPI(title="Agent bras SO101F")
agent = Agent()
verrou = asyncio.Lock()


class Message(BaseModel):
    texte: str


@app.get("/")
def accueil():
    # page unique du projet, à la racine (celle publiée sur GitHub Pages)
    return FileResponse(RACINE / "index.html")


@app.get("/api/etat")
def etat():
    try:
        st = agent.sandbox.state()
        return JSONResponse(st)
    except Exception as e:  # noqa: BLE001
        return JSONResponse({"erreur": str(e)}, status_code=503)


@app.get("/api/journal")
def journal():
    return JSONResponse({"journal": agent.journal, "tenu": agent.tenu})


@app.get("/api/flux_texte")
async def flux_texte():
    """SSE : pousse les entrées du journal au fur et à mesure (affichage en direct).

    Le chat ouvre cette connexion quand un tour démarre : chaque narration,
    observation ou commande produite pendant la réflexion de l'agent arrive
    immédiatement dans la bulle, sans attendre la fin de l'opération.
    """
    depuis = len(agent.journal)

    async def generer():
        envoye = depuis
        fin = time.time() + 300  # la SSE vit au plus 5 minutes
        while time.time() < fin:
            if envoye < len(agent.journal):
                for e in agent.journal[envoye:]:
                    envoye += 1
                    txt = e.get("texte", "")
                    if not txt:
                        continue
                    donnees = json.dumps({"genre": e.get("genre", ""), "texte": txt},
                                         ensure_ascii=False)
                    yield "data: " + donnees + "\n\n"
            await asyncio.sleep(0.4)

    return StreamingResponse(generer(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache"})


@app.get("/api/scene")
def scene():
    try:
        return JSONResponse(agent.scene())
    except Exception as e:  # noqa: BLE001
        raise HTTPException(503, str(e))


@app.get("/api/image/{nom}")
def image(nom: str):
    """Renvoie une vue de la sandbox en PNG (top, gripper, depth)."""
    sb: Sandbox = agent.sandbox
    try:
        if nom == "gripper":
            arr = sb.gripper_rgb()
        elif nom == "depth":
            from PIL import Image
            import numpy as np
            d = sb.top_depth()
            v = (d.astype(float) / max(1, d.max()) * 255).astype("uint8")
            buf = io.BytesIO()
            Image.fromarray(v).save(buf, format="PNG")
            return JSONResponse({"image": base64.b64encode(buf.getvalue()).decode()})
        else:
            arr = sb.top_rgb()
    except Exception as e:  # noqa: BLE001
        raise HTTPException(503, str(e))
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return JSONResponse({"image": base64.b64encode(buf.getvalue()).decode()})


FPS = 1  # images par seconde du flux vidéo (une image par seconde au plus)


def _image_jpeg(nom: str) -> bytes:
    """Une vue de la sandbox en JPEG (top, gripper, depth)."""
    from PIL import Image
    import numpy as np

    sb: Sandbox = agent.sandbox
    if nom == "gripper":
        arr = sb.gripper_rgb()
    elif nom == "depth":
        d = sb.top_depth()
        arr = (d.astype(float) / max(1, int(d.max())) * 255).astype("uint8")
    else:
        arr = sb.top_rgb()
    buf = io.BytesIO()
    Image.fromarray(np.asarray(arr)).save(buf, format="JPEG", quality=80)
    return buf.getvalue()


@app.get("/api/flux/{nom}")
async def flux(nom: str):
    """Flux MJPEG à 15 images par seconde : top, gripper ou depth."""
    if nom not in ("top", "gripper", "depth"):
        raise HTTPException(404, "vue inconnue : top, gripper ou depth")
    intervalle = 1.0 / FPS

    async def generer():
        boucle = asyncio.get_running_loop()
        while True:
            t0 = boucle.time()
            try:
                jpeg = await asyncio.to_thread(_image_jpeg, nom)
            except Exception:  # noqa: BLE001
                # caméra indisponible : on garde le flux en vie sans image
                await asyncio.sleep(intervalle)
                continue
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
            reste = intervalle - (boucle.time() - t0)
            if reste > 0:
                await asyncio.sleep(reste)

    return StreamingResponse(
        generer(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/vues")
def vues():
    """Interface légère : les caméras du robot en direct."""
    return FileResponse(STATIQUE / "vues.html")


@app.post("/api/discuter")
async def discuter(msg: Message):
    async with verrou:
        try:
            reponse = await asyncio.to_thread(agent.discuter, msg.texte)
        except RuntimeError as e:
            # réglage manquant (clé LLM absente...) : message clair, pas un 500
            raise HTTPException(503, str(e))
        except Exception as e:  # noqa: BLE001
            raise HTTPException(500, f"{type(e).__name__}: {e}")
        return JSONResponse({"reponse": reponse, "journal": agent.journal})


@app.post("/api/scenario/{sid}")
async def scenario(sid: str):
    async with verrou:
        try:
            await asyncio.to_thread(agent.charger_scenario, sid)
        except Exception as e:  # noqa: BLE001
            raise HTTPException(503, str(e))
        return JSONResponse({"ok": True})


@app.post("/api/reset-sandbox")
async def reset_sandbox():
    """Redémarre la sandbox (simulation + Gazebo) et repart d'une scène neuve."""
    async with verrou:
        try:
            res = await asyncio.to_thread(agent.redemarrer_sandbox)
        except Exception as e:  # noqa: BLE001
            raise HTTPException(503, str(e))
        return JSONResponse(res)


@app.post("/api/stop")
async def stop():
    agent.arreter()
    return JSONResponse({"ok": True})


@app.post("/api/observer")
async def observer():
    async with verrou:
        try:
            sc = await asyncio.to_thread(agent.scene)
        except Exception as e:  # noqa: BLE001
            raise HTTPException(503, str(e))
        return JSONResponse(sc)


@app.post("/api/reinitialiser")
def reinitialiser():
    agent.messages = [agent.messages[0]]
    agent.journal.clear()
    agent.tenu = None
    return JSONResponse({"ok": True})


app.mount("/static", StaticFiles(directory=STATIQUE), name="static")


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8787"))
    uvicorn.run(app, host="127.0.0.1", port=port)
