import pandas as pd

from hrflow.simples import (
    calculer_ecarts,
    classement_popularite,
    derniere_action,
    plus_frequents,
    recos_popularite,
    recos_voisins,
)


def test_popularite_sans_offres_vues():
    x = pd.DataFrame({"job_ids": [[305, 299], [299, 84], [84, 299, 12]]})
    classement = classement_popularite(x)
    assert classement[:2] == [299, 84]
    assert recos_popularite([299, 7], classement) == [84, 305, 12]


def test_ecarts_alignes_sur_les_sessions():
    # Index mélangés, comme après un découpage : la soustraction doit suivre les étiquettes.
    x = pd.DataFrame({"job_ids": [[5, 261], [9, 250], [7, 301]]}, index=[12, 3, 40])
    y = pd.DataFrame({"job_id": [260, 241, 300]}, index=[12, 3, 40])
    ecart = calculer_ecarts(x, y)
    assert ecart.tolist() == [-1, -9, -1]
    assert plus_frequents(ecart, n=1) == [-1]


def test_voisins_et_derniere_action():
    assert recos_voisins([305, 299, 261], [-1, 0, 1]) == [260, 262]
    assert derniere_action(["view", "apply", "apply"]) == "apply"
