"""Dérive des données : chaque session est résumée en 7 nombres, comparés à une référence."""

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

ALPHA = 0.01
CARACTERISTIQUES = ["derniere_apply", "serie_finale", "part_apply", "changements", "longueur"]


def caracteristiques_actions(actions) -> list[float]:
    """Dernière action, longueur de la série finale, part d'apply, changements, longueur."""
    applies = np.asarray(actions) == "apply"
    changements = np.flatnonzero(applies[1:] != applies[:-1])
    serie_finale = len(applies) - (changements[-1] + 1) if len(changements) else len(applies)
    return [applies[-1], serie_finale, applies.mean(), len(changements), len(applies)]


def profil_sessions(x: pd.DataFrame, offres_connues: set[int]) -> pd.DataFrame:
    """Une ligne par session : 5 caractéristiques d'actions, offre médiane, part d'inconnues."""
    lignes = [caracteristiques_actions(actions) for actions in x["actions"]]
    profil = pd.DataFrame(lignes, columns=CARACTERISTIQUES, dtype=float)
    profil["id_median"] = [float(np.median(jobs)) for jobs in x["job_ids"]]
    profil["part_inconnues"] = [
        float(np.mean([j not in offres_connues for j in jobs])) for jobs in x["job_ids"]
    ]
    return profil


def table_derive(reference: pd.DataFrame, courant: pd.DataFrame, alpha=ALPHA) -> pd.DataFrame:
    """Test de Kolmogorov-Smirnov par colonne : courant a-t-il la même distribution ?"""
    lignes = []
    for col in reference.columns:
        test = ks_2samp(reference[col], courant[col])
        lignes.append(
            {
                "caracteristique": col,
                "moyenne_reference": reference[col].mean(),
                "moyenne_courante": courant[col].mean(),
                "statistique_ks": test.statistic,
                "p_value": test.pvalue,
                "derive": test.pvalue < alpha,
            }
        )
    return pd.DataFrame(lignes)
