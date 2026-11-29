"""Modèles simples : popularité, offres voisines, dernière action (notebook, sections 3, 4.3, 8)."""

import pandas as pd


def classement_popularite(x_tr: pd.DataFrame) -> list[int]:
    """Les offres du train, de la plus cliquée à la moins cliquée."""
    compteur = {}
    for session in x_tr["job_ids"]:
        for offre in session:
            compteur[offre] = compteur.get(offre, 0) + 1
    return sorted(compteur, key=compteur.get, reverse=True)


def recos_popularite(session, classement):
    return [k for k in classement if k not in session][:10]


def calculer_ecarts(x_tr: pd.DataFrame, y_tr: pd.DataFrame) -> pd.Series:
    """Écart entre la cible et la dernière offre de chaque session du train donné.

    Correction : la première version calculait ces écarts sur le découpage au hasard,
    où une partie des sessions de validation par chaîne étaient comptées.
    """
    derniere_tr = pd.Series([session[-1] for session in x_tr["job_ids"]], index=x_tr.index)
    return y_tr["job_id"] - derniere_tr


def plus_frequents(ecart: pd.Series, n: int = 30) -> list[int]:
    """Les n écarts les plus fréquents (l'index de value_counts, déjà trié)."""
    return [int(e) for e in ecart.value_counts().index[:n]]


def recos_voisins(session, top_ecarts):
    der = session[-1]
    return [der + k for k in top_ecarts if der + k not in session][:10]


def derniere_action(actions):
    return actions[-1]
