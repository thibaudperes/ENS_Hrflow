"""L'API : une session en entrée, les 10 offres recommandées et la prochaine action en sortie."""

import json
import os
from typing import Literal

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from hrflow.modele import recos_hybride

# Le modèle écrit par entrainer.py (dans Docker, il est monté en lecture seule sur /models)
modele = joblib.load(os.environ.get("MODELE_PATH", "models/modele.joblib"))

app = FastAPI(title="HrFlow : recommandation d'offres d'emploi")


class Session(BaseModel):
    job_ids: list[int] = Field(min_length=1)
    actions: list[Literal["view", "apply"]] = Field(min_length=1)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/recommend")
def recommend(session: Session):
    if len(session.job_ids) != len(session.actions):
        raise HTTPException(422, "job_ids et actions doivent avoir la même longueur")
    inconnues = [j for j in session.job_ids if j not in modele["id_vers_ligne"]]
    if inconnues:
        raise HTTPException(422, f"offres inconnues : {inconnues}")

    recos = [int(j) for j in recos_hybride(session.job_ids, **modele)]
    action = session.actions[-1]

    # Une ligne de journal JSON par recommandation
    journal = {"job_ids": session.job_ids, "actions": session.actions,
               "recommandations": recos, "action": action}
    print(json.dumps(journal), flush=True)
    return {"job_ids": recos, "action": action}
