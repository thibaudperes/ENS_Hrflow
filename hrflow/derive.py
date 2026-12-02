"""La dérive : je résume chaque session par 7 nombres, puis un test KS compare au train.

python hrflow/derive.py   compare les sessions de test à celles de l'entraînement
"""

from ast import literal_eval
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

COLONNES = ["derniere_apply", "serie_finale", "part_apply", "changements", "longueur",
            "id_median", "part_inconnues"]


def resumer(job_ids, actions, offres_connues):
    """Les 7 nombres d'une session."""
    applies = [a == "apply" for a in actions]

    # nombre de passages de view à apply, ou d'apply à view
    changements = 0
    for k in range(1, len(applies)):
        if applies[k] != applies[k - 1]:
            changements = changements + 1

    # combien de fois la dernière action se répète à la fin de la session
    serie_finale = 1
    while serie_finale < len(applies) and applies[-serie_finale - 1] == applies[-1]:
        serie_finale = serie_finale + 1

    inconnues = [j not in offres_connues for j in job_ids]
    return [applies[-1], serie_finale, np.mean(applies), changements, len(applies),
            np.median(job_ids), np.mean(inconnues)]


def profil_sessions(x, offres_connues):
    """Une ligne de 7 nombres par session."""
    lignes = [resumer(j, a, offres_connues) for j, a in zip(x["job_ids"], x["actions"])]
    return pd.DataFrame(lignes, columns=COLONNES, dtype=float)


def table_derive(reference, courant, alpha=0.01):
    """Un test de Kolmogorov-Smirnov par nombre : dérive si la p-value est sous alpha."""
    lignes = []
    for col in reference.columns:
        test = ks_2samp(reference[col], courant[col])
        lignes.append([col, reference[col].mean(), courant[col].mean(), test.statistic,
                       test.pvalue, test.pvalue < alpha])
    return pd.DataFrame(lignes, columns=["nombre", "moyenne_train", "moyenne_courante",
                                         "statistique_ks", "p_value", "derive"])


if __name__ == "__main__":
    RAW = Path("data/raw")
    x_train = pd.read_csv(RAW / "x_train.csv")
    y_train = pd.read_csv(RAW / "y_train.csv")
    x_test = pd.read_csv(RAW / "x_test.csv")
    for x in (x_train, x_test):
        x["job_ids"] = x["job_ids"].apply(literal_eval)
        x["actions"] = x["actions"].apply(literal_eval)

    offres_connues = set(x_train["job_ids"].explode()) | set(y_train["job_id"])
    table = table_derive(profil_sessions(x_train, offres_connues),
                         profil_sessions(x_test, offres_connues))
    print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
