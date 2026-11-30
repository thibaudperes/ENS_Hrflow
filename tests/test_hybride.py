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


def test_voisins_aux_ecarts_les_plus_frequents():
    # Sans l'offre 40 dans le catalogue, la session [40] n'a ni texte ni successeur :
    # la présélection ne contient que les offres situées aux écarts vus à l'entraînement.
    catalogue = {k: v for k, v in OFFRES.items() if k != "40"}
    modele = entrainer(X, Y, catalogue)  # écarts vus : +1 (3 fois), −2 (1 fois)
    assert candidats_hybride([40], modele) == {41, 38}


def test_jamais_d_offre_hors_catalogue():
    modele = entrainer(X, Y, OFFRES)  # catalogue : offres 0 à 79
    # Près des bords, der − 2 et der + 1 tombent sur des numéros sans offre (−1, 80).
    for session in ([2, 1], [78, 79]):
        candidats = candidats_hybride(session, modele)
        assert candidats <= set(range(80))
        recos = recos_hybride(session, modele)
        assert len(recos) == 10 and set(recos) <= set(range(80))


def test_session_hors_catalogue():
    modele = entrainer(X, Y, OFFRES)
    # Aucune offre du catalogue autour de 500 : liste vide, sans erreur ni nan.
    # (Session d'une seule offre, inconnue du modèle et sans texte.)
    assert recos_hybride([500], modele) == []
