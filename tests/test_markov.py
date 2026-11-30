import pandas as pd

from hrflow.markov import compter_transitions, recos_markov, successeurs

X = pd.DataFrame({"job_ids": [[1, 2, 3], [1, 2, 4], [2, 3]]})
Y = pd.DataFrame({"job_id": [4, 1, 1]})


def test_dictionnaire_de_dictionnaires():
    transitions = compter_transitions(X, Y)
    assert transitions[1] == {2: 2}
    assert transitions[2] == {3: 2, 4: 1}


def test_derniere_offre_vers_cible():
    transitions = compter_transitions(X, Y)
    assert transitions[3] == {4: 1, 1: 1}  # 3 → 4 (session 0) et 3 → 1 (session 2)
    assert transitions[4] == {1: 1}


def test_successeurs_tries_et_offre_inconnue():
    transitions = compter_transitions(X, Y)
    assert successeurs(transitions, 2) == [3, 4]
    assert successeurs(transitions, 99) == []


CATALOGUE = list(range(1, 101))  # offres 1 à 100


def test_offre_inconnue_comblee_par_les_voisines():
    modele = {
        "transitions": compter_transitions(X, Y),
        "top_ecarts": [-1, 1, -2, 2],
        "ids_offres": CATALOGUE,
    }
    assert recos_markov([99], modele) == [98, 100, 97]  # 101 est hors catalogue


def test_ni_doublon_ni_offre_hors_catalogue():
    # Après 2 : les successeurs 3 et 4, puis les voisines 3 (doublon), 1 (déjà vue), 0 (hors
    # catalogue) et 4 (doublon).
    modele = {
        "transitions": compter_transitions(X, Y),
        "top_ecarts": [1, -1, -2, 2],
        "ids_offres": CATALOGUE,
    }
    recos = recos_markov([1, 2], modele)
    assert recos == [3, 4]
    assert len(recos) == len(set(recos))


def test_recos_markov_sans_offres_vues():
    modele = {
        "transitions": compter_transitions(X, Y),
        "top_ecarts": [-1, 1, -2, 2],
        "ids_offres": CATALOGUE,
    }
    recos = recos_markov([1, 2], modele)
    assert recos[:2] == [3, 4]
    assert not {1, 2} & set(recos)
