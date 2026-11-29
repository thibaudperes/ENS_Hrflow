import pandas as pd

from hrflow.chaines import decouper_par_chaine, numeroter_chaines, part_fuite

# 6 sessions : 0 → 1 → 2 forment une navigation (la cible est la 1re offre de la suivante),
# 3 → 4 une autre, 5 est seule.
X = pd.DataFrame(
    {
        "session_id": range(6),
        "job_ids": [[10, 11], [20, 21], [30, 31], [40, 41], [50, 51], [60, 61]],
    }
)
Y = pd.DataFrame({"session_id": range(6), "job_id": [20, 30, 99, 50, 98, 97]})


def test_part_fuite():
    assert part_fuite(X, Y) == 3 / 6


def test_numeroter_chaines():
    assert numeroter_chaines(X, Y).tolist() == [0, 0, 0, 1, 1, 2]


def test_aucune_chaine_des_deux_cotes():
    x = pd.concat([X] * 10, ignore_index=True)  # 60 sessions, 30 chaînes
    y = pd.concat([Y] * 10, ignore_index=True)
    chaines = numeroter_chaines(x, y)
    x_tr, x_val, _, _ = decouper_par_chaine(x, y, chaines)
    assert len(x_val) > 0
    assert not set(chaines.loc[x_tr.index]) & set(chaines.loc[x_val.index])
