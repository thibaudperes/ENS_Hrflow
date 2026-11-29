"""API de recommandation : une session en entrée, 10 offres et la prochaine action en sortie.

Chaque requête écrit une ligne JSON sur la sortie standard : des logs structurés, faciles à
relire et à filtrer (par exemple avec `docker logs`).
"""

import json
import os
import sys
import time
from pathlib import Path
from typing import Literal

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from hrflow.hybride import recos_hybride
from hrflow.simples import derniere_action

MODELS = Path(__file__).resolve().parents[2] / "models"


def log_event(event: str, **champs) -> None:
    """Une ligne JSON par événement sur la sortie standard (un log structuré)."""
    print(json.dumps({"severity": "INFO", "message": event, **champs}), file=sys.stdout, flush=True)


class Session(BaseModel):
    job_ids: list[int] = Field(min_length=1, max_length=100)
    actions: list[Literal["view", "apply"]] = Field(min_length=1, max_length=100)

    # L'exemple prérempli de la page /docs (numéros d'offres fictifs).
    model_config = {
        "json_schema_extra": {
            "examples": [{"job_ids": [415, 409, 410], "actions": ["view", "view", "apply"]}]
        }
    }


class Recommandation(BaseModel):
    job_ids: list[int]
    action: Literal["view", "apply"]


def charger_modele(chemin: str | Path | None = None) -> dict:
    """Le dictionnaire modele écrit par scripts/entrainer.py (monté sur /models dans Docker)."""
    return joblib.load(chemin or os.environ.get("MODELE_PATH", MODELS / "modele.joblib"))


def create_app(modele: dict) -> FastAPI:
    app = FastAPI(title="HrFlow : recommandation d'offres d'emploi par session")
    offres_connues = set(modele["ids_offres"])

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/recommend")
    def recommend(session: Session) -> Recommandation:
        if len(session.job_ids) != len(session.actions):
            raise HTTPException(422, "job_ids and actions must have the same length")
        inconnues = sorted(set(session.job_ids) - offres_connues)
        if inconnues:
            log_event("rejected", n_jobs=len(session.job_ids), n_unknown=len(inconnues))
            raise HTTPException(422, f"unknown job ids: {inconnues[:10]}")

        debut = time.perf_counter()
        recos = [int(j) for j in recos_hybride(session.job_ids, modele)]
        reco = Recommandation(job_ids=recos, action=derniere_action(session.actions))
        log_event(
            "recommendation",
            job_ids=session.job_ids,
            actions=session.actions,
            recommended=reco.job_ids,
            action=reco.action,
            latency_ms=round(1000 * (time.perf_counter() - debut), 1),
        )
        return reco

    return app
