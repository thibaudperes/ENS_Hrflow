import importlib
import json
import os

import joblib
import pytest
from fastapi.testclient import TestClient

from tests.test_modele import modele_invente_ranker


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    # L'API lit le modèle au démarrage : je lui donne un modèle appris sur des données inventées
    chemin = tmp_path_factory.mktemp("models") / "modele.joblib"
    joblib.dump(modele_invente_ranker(), chemin)
    os.environ["MODELE_PATH"] = str(chemin)
    api = importlib.import_module("hrflow.api")
    return TestClient(api.app)


def test_dix_offres_et_une_ligne_de_journal_json(client, capsys):
    reponse = client.post("/recommend", json={"job_ids": [9, 10], "actions": ["view", "apply"]})
    assert reponse.status_code == 200
    corps = reponse.json()
    assert len(corps["job_ids"]) == len(set(corps["job_ids"])) == 10
    assert not {9, 10} & set(corps["job_ids"])
    assert corps["action"] == "apply"

    journal = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert journal["job_ids"] == [9, 10]
    assert journal["recommandations"] == corps["job_ids"]


@pytest.mark.parametrize("session, message", [
    ({"job_ids": [999], "actions": ["view"]}, "offres inconnues : [999]"),
    ({"job_ids": [9, 10], "actions": ["view"]}, "job_ids et actions doivent avoir la même longueur"),
])
def test_erreur_claire(client, session, message):
    reponse = client.post("/recommend", json=session)
    assert reponse.status_code == 422
    assert reponse.json()["detail"] == message


@pytest.mark.parametrize("session", [
    {"job_ids": [9], "actions": ["click"]},
    {"job_ids": [], "actions": []},
])
def test_demande_mal_formee(client, session):
    assert client.post("/recommend", json=session).status_code == 422
