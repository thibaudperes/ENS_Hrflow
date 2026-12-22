import numpy as np
import pandas as pd
from lightgbm import LGBMRanker

from hrflow.derive import profil_sessions, table_derive
from hrflow.modele import (
    NOMS_VARIABLES,
    calculer_ecart,
    compter_clics,
    compter_covisit,
    compter_transitions,
    hit_at_10,
    markov,
    mrr_at_10,
    notes,
    numeroter_chaines,
    popularite,
    recos_hybride,
    recos_ranker,
    recos_texte,
    score_final,
    variables,
    vectoriser,
)

# Données inventées : 80 offres, et des sessions où l'on va souvent de 10 vers 11
OFFRES = {str(j): f"offre {['data', 'vente', 'python', 'compta'][j % 4]} {j}" for j in range(80)}
X = pd.DataFrame({"job_ids": [[10, 11], [11, 12], [9, 10], [30, 31]]})
Y = pd.DataFrame({"job_id": [12, 13, 11, 29]})


def modele_invente(offres=OFFRES):
    ecart = calculer_ecart(X.copy(), Y)
    ids_offres, M, id_vers_ligne = vectoriser(offres)
    return {"transitions": compter_transitions(X, Y), "ecart": ecart,
            "freq_ecart": dict(ecart.value_counts()), "M": M, "ids_offres": ids_offres,
            "id_vers_ligne": id_vers_ligne, "covisit": compter_covisit(X, Y)}


def modele_invente_ranker():
    """Le modèle inventé, avec les clics et un petit ranker appris sur des variables au hasard."""
    modele = modele_invente()
    rng = np.random.default_rng(0)
    ranker = LGBMRanker(n_estimators=5, min_child_samples=1, verbose=-1)
    ranker.fit(rng.random((40, len(NOMS_VARIABLES))), np.tile([1, 0, 0, 0], 10), group=[4] * 10)
    modele["clics"] = compter_clics(X)
    modele["ranker"] = ranker
    return modele


def test_mrr_exemple_a_trois_sessions():
    # rang 1, rang 2, absente : (1 + 1/2 + 0) / 3
    assert mrr_at_10([[84, 12, 7], [5, 241, 9], [1, 2, 3]], [84, 241, 303]) == 0.5


def test_mrr_et_hit_ignorent_la_11e_position():
    recos = [[1, 2, 3, 4, 5, 6, 7, 8, 9, 84, 77]]
    assert mrr_at_10(recos, [84]) == 0.1
    assert mrr_at_10(recos, [77]) == 0
    assert hit_at_10(recos, [84]) == 1
    assert hit_at_10(recos, [77]) == 0


def test_score_final_est_un_nombre():
    assert np.isclose(score_final(0.1, 0.8), 0.7 * 0.1 + 0.3 * 0.8)


def test_chaines():
    # 0 → 1 → 2 forment une navigation (la cible est la 1re offre de la suivante), 3 → 4 une autre
    x = pd.DataFrame({"job_ids": [[10, 11], [20, 21], [30, 31], [40, 41], [50, 51], [60, 61]]})
    y = pd.DataFrame({"job_id": [20, 30, 99, 50, 98, 97]})
    x["premiere_suivante"] = pd.Series([s[0] for s in x["job_ids"]]).shift(-1)
    assert numeroter_chaines(x, y) == [0, 0, 0, 1, 1, 2]


def test_transitions_avec_derniere_offre_vers_cible():
    transitions = compter_transitions(X, Y)
    assert transitions[10] == {11: 2}  # session [10, 11], et la cible 11 après [9, 10]
    assert transitions[11] == {12: 2}  # session [11, 12], et la cible 12 après [10, 11]


def test_covisit_symetrique():
    covisit = compter_covisit(X, Y)
    # 10 et 11 sont vues ensemble dans [10, 11] + 12 et dans [9, 10] + 11
    assert covisit[10][11] == covisit[11][10] == 2
    assert covisit[30][29] == 1


def test_popularite_jamais_d_offre_deja_vue():
    # clics : 10 et 11 deux fois, les autres une fois ; 10 et 11 sont déjà vues
    recos = popularite(X, pd.DataFrame({"job_ids": [[10, 11]]}))
    assert recos == [[12, 9, 30, 31]]


def test_markov_sans_doublon_ni_offre_vue_ni_hors_catalogue():
    x_val = pd.DataFrame({"job_ids": [[9, 10], [78, 79]]})
    for session, recos in zip(x_val["job_ids"], markov(x_val, compter_transitions(X, Y),
                                                       [1, -1, -2, 2], OFFRES)):
        assert len(recos) == len(set(recos))
        assert not set(session) & set(recos)
        assert set(recos) <= set(range(80))
    assert markov(x_val, compter_transitions(X, Y), [1, -1], OFFRES)[0][0] == 11


def test_hybride_dix_offres_jamais_vues():
    modele = modele_invente()
    for session in ([9, 10], [30], [78, 79]):
        recos = recos_hybride(session, **modele)
        assert len(recos) == len(set(recos)) == 10
        assert not set(session) & set(recos)
        assert set(recos) <= set(range(80))
    assert recos_hybride([9, 10], **modele)[0] == 11  # la transition 10 → 11


def test_variables_une_ligne_par_candidate():
    modele = modele_invente_ranker()
    cands, Xv = variables([9, 10], modele["transitions"], modele["ecart"], modele["freq_ecart"],
                          modele["M"], modele["ids_offres"], modele["id_vers_ligne"],
                          modele["covisit"], modele["clics"])
    assert Xv.shape == (len(cands), len(NOMS_VARIABLES))


def test_ranker_dix_offres_jamais_vues():
    modele = modele_invente_ranker()
    for session in ([9, 10], [30], [78, 79]):
        recos = recos_ranker(session, **modele)
        assert len(recos) == len(set(recos)) == 10
        assert not set(session) & set(recos)
        assert set(recos) <= set(range(80))


def test_session_sans_texte():
    # L'offre 40 n'a pas de texte : pas de profil, note texte à 0, et pas de nan
    modele = modele_invente({k: v for k, v in OFFRES.items() if k != "40"})
    assert recos_texte([40], modele["M"], modele["ids_offres"], modele["id_vers_ligne"]) == []
    _, _, v, t = notes([40], {41, 38}, modele["transitions"], modele["freq_ecart"],
                       modele["M"], modele["id_vers_ligne"])
    assert list(t) == [0, 0]
    assert not np.isnan(v).any()


def sessions_au_hasard(rng, n, taux_apply):
    longueurs = rng.integers(2, 10, n)
    return pd.DataFrame({
        "job_ids": [rng.integers(1, 500, k).tolist() for k in longueurs],
        "actions": [np.where(rng.random(k) < taux_apply, "apply", "view").tolist()
                    for k in longueurs],
    })


def test_derive_detectee_seulement_quand_les_actions_changent():
    rng = np.random.default_rng(0)
    connues = set(range(1, 500))
    reference = profil_sessions(sessions_au_hasard(rng, 2000, 0.3), connues)
    assert reference.shape[1] == 7
    pareil = table_derive(reference, profil_sessions(sessions_au_hasard(rng, 300, 0.3), connues))
    assert not pareil["derive"].any()
    decale = table_derive(reference, profil_sessions(sessions_au_hasard(rng, 300, 0.8), connues))
    assert decale.set_index("nombre").loc["part_apply", "derive"]
