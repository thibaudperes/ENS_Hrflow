import pytest

from hrflow.metriques import accuracy, hit_at_10, mrr_at_10, score_final


def test_exemple_a_trois_sessions():
    assert mrr_at_10([[84, 12, 7], [5, 241, 9], [1, 2, 3]], [84, 241, 303]) == 0.5


def test_cible_en_10e_position():
    assert mrr_at_10([[1, 2, 3, 4, 5, 6, 7, 8, 9, 84]], [84]) == pytest.approx(0.1)


def test_cible_en_11e_position_compte_zero():
    assert mrr_at_10([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 84]], [84]) == 0


def test_cible_en_double_comptee_une_fois():
    # Seule la 1re apparition compte : rang 1, et non 1 + 1/3.
    assert mrr_at_10([[84, 12, 84]], [84]) == 1


def test_hit_at_10_ignore_le_rang_mais_pas_la_11e_position():
    recos = [[84, 12, 7], [5, 241, 9], [1, 2, 3], [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 84]]
    assert hit_at_10(recos, [84, 241, 303, 84]) == 0.5


def test_accuracy_compare_element_par_element():
    assert accuracy(["view", "view", "view"], ["view", "apply", "apply"]) == pytest.approx(1 / 3)


def test_score_final_est_un_nombre():
    # La première version renvoyait un tuple (« 0,3 » au lieu de « 0.3 »).
    score = score_final(0.1, 0.8)
    assert isinstance(score, float)
    assert score == pytest.approx(0.7 * 0.1 + 0.3 * 0.8)
