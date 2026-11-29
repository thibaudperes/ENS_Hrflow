import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from hrflow.api import create_app
from hrflow.hybride import entrainer

# Mini-modèle synthétique : 80 offres fictives, et on va toujours de 10 vers 11.
OFFRES = {str(j): f"offre {['data', 'vente', 'python', 'compta'][j % 4]} {j}" for j in range(80)}
X = pd.DataFrame({"job_ids": [[10, 11], [11, 12], [9, 10], [30, 31]]})
Y = pd.DataFrame({"job_id": [12, 13, 11, 29]})


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(create_app(entrainer(X, Y, OFFRES)))


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_recommend_dix_offres_jamais_vues(client):
    reponse = client.post("/recommend", json={"job_ids": [9, 10], "actions": ["view", "apply"]})
    assert reponse.status_code == 200
    corps = reponse.json()
    assert len(corps["job_ids"]) == len(set(corps["job_ids"])) == 10
    assert not {9, 10} & set(corps["job_ids"])
    assert corps["job_ids"][0] == 11  # la transition 10 → 11 du mini-modèle
    assert corps["action"] == "apply"  # la dernière action


@pytest.mark.parametrize(
    "session",
    [
        {"job_ids": [999], "actions": ["view"]},  # offre inconnue
        {"job_ids": [9, 10], "actions": ["view"]},  # longueurs différentes
        {"job_ids": [9], "actions": ["click"]},  # action invalide
        {"job_ids": [], "actions": []},  # session vide
    ],
)
def test_entree_invalide_422(client, session):
    assert client.post("/recommend", json=session).status_code == 422


def test_recommandation_loggee_en_json(client, capsys):
    client.post("/recommend", json={"job_ids": [9, 10], "actions": ["view", "apply"]})
    entree = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert entree["severity"] == "INFO"
    assert entree["message"] == "recommendation"
    assert entree["job_ids"] == [9, 10]
    assert len(entree["recommended"]) == 10
    assert entree["latency_ms"] >= 0


def test_rejet_logge_en_json(client, capsys):
    client.post("/recommend", json={"job_ids": [9, 999], "actions": ["view", "view"]})
    entree = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert entree == {"severity": "INFO", "message": "rejected", "n_jobs": 2, "n_unknown": 1}


def test_exemple_prerempli_dans_docs(client):
    schema = client.get("/openapi.json").json()["components"]["schemas"]["Session"]
    assert schema["examples"][0]["job_ids"] == [415, 409, 410]
