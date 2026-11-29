import numpy as np
import pandas as pd

from hrflow.hybride import candidats_hybride, entrainer, notes, recos_hybride

# 80 offres fictives, et quelques sessions où l'on va toujours de 10 vers 11, puis 12.
OFFRES = {str(j): f"offre {['data', 'vente', 'python', 'compta'][j % 4]} {j}" for j in range(80)}
X = pd.DataFrame({"job_ids": [[10, 11], [11, 12], [9, 10], [30, 31]]})
Y = pd.DataFrame({"job_id": [12, 13, 11, 29]})


def test_dix_offres_jamais_vues():
    modele = entrainer(X, Y, OFFRES)
    for session in ([9, 10], [30], [70, 71, 72]):
        recos = recos_hybride(session, modele)
        assert len(recos) == len(set(recos)) == 10
        assert not set(session) & set(recos)


def test_markov_passe_en_tete():
    modele = entrainer(X, Y, OFFRES)
    assert recos_hybride([9, 10], modele)[0] == 11


def test_notes_normalisees_entre_0_et_1():
    modele = entrainer(X, Y, OFFRES)
    session = [9, 10]
    cands, m, v, t = notes(session, candidats_hybride(session, modele), modele)
    assert len(cands) == len(m) == len(v) == len(t)
    for x in (m, v, t):
        assert x.min() >= 0 and np.isclose(x.max(), 1)


def test_jamais_d_offre_hors_catalogue():
    modele = entrainer(X, Y, OFFRES)  # catalogue : offres 0 à 79
    # Près des bords, der−50 et der+50 tombent sur des numéros sans offre (négatifs, ≥ 80).
    for session in ([1, 2], [77, 78]):
        candidats = candidats_hybride(session, modele)
        assert candidats <= set(range(80))
        recos = recos_hybride(session, modele)
        assert len(recos) == 10 and set(recos) <= set(range(80))


def test_session_hors_catalogue():
    modele = entrainer(X, Y, OFFRES)
    # Aucune offre du catalogue autour de 500 : liste vide, sans erreur ni nan.
    assert recos_hybride([500], modele) == []
