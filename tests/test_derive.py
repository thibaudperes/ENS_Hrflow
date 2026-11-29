import numpy as np
import pandas as pd
import pytest

from hrflow.derive import caracteristiques_actions, profil_sessions, table_derive


def sessions_au_hasard(rng, n, taux_apply, offres=500):
    lignes = []
    for _ in range(n):
        longueur = int(rng.integers(2, 10))
        actions = np.where(rng.random(longueur) < taux_apply, "apply", "view").tolist()
        lignes.append({"job_ids": rng.integers(1, offres, longueur).tolist(), "actions": actions})
    return pd.DataFrame(lignes)


def test_caracteristiques_d_une_session():
    derniere, serie, part, changements, longueur = caracteristiques_actions(
        ["view", "apply", "apply"]
    )
    assert (derniere, serie, changements, longueur) == (1, 2, 1, 3)
    assert part == pytest.approx(2 / 3)


def test_profil_et_offres_inconnues():
    x = pd.DataFrame({"job_ids": [[1, 2, 9]], "actions": [["view", "view", "apply"]]})
    profil = profil_sessions(x, offres_connues={1, 2})
    assert profil.shape == (1, 7)
    assert profil.loc[0, "id_median"] == 2
    assert profil.loc[0, "part_inconnues"] == pytest.approx(1 / 3)


def test_ks_detecte_un_decalage_et_pas_le_bruit():
    rng = np.random.default_rng(0)
    reference = pd.DataFrame({"meme": rng.normal(0, 1, 2000), "decale": rng.normal(0, 1, 2000)})
    courant = pd.DataFrame({"meme": rng.normal(0, 1, 500), "decale": rng.normal(1, 1, 500)})
    table = table_derive(reference, courant).set_index("caracteristique")
    assert not table.loc["meme", "derive"]
    assert table.loc["decale", "derive"]


def test_derive_des_actions_sur_des_sessions():
    # Comme scripts/verifier_derive.py : profils de sessions, puis un test KS par colonne.
    rng = np.random.default_rng(0)
    connues = set(range(1, 500))
    reference = profil_sessions(sessions_au_hasard(rng, 2000, 0.3), connues)
    pareil = profil_sessions(sessions_au_hasard(rng, 300, 0.3), connues)
    decale = profil_sessions(sessions_au_hasard(rng, 300, 0.8), connues)
    assert not table_derive(reference, pareil)["derive"].any()
    table = table_derive(reference, decale).set_index("caracteristique")
    assert table.loc["part_apply", "derive"]
