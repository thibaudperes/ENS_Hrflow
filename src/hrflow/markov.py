"""Le modèle de Markov : un dictionnaire de dictionnaires."""

import pandas as pd


def compter_transitions(x_tr: pd.DataFrame, y_tr: pd.DataFrame) -> dict:
    """transitions[a][b] = nombre de fois où un candidat est allé de l'offre a à l'offre b."""
    transitions = {}
    # 1. Les paires d'offres consécutives à l'intérieur de chaque session
    for session in x_tr["job_ids"]:
        for a, b in zip(session, session[1:], strict=False):
            if a not in transitions:
                transitions[a] = {}
            transitions[a][b] = transitions[a].get(b, 0) + 1
    # 2. La paire « dernière offre → cible », à cheval entre x_tr et y_tr
    for session, cible in zip(x_tr["job_ids"], y_tr["job_id"], strict=True):
        derniere = session[-1]
        cible = int(cible)
        if derniere not in transitions:
            transitions[derniere] = {}
        transitions[derniere][cible] = transitions[derniere].get(cible, 0) + 1
    return transitions


def successeurs(transitions, offre):
    """Les successeurs d'une offre, du plus fréquent au moins fréquent ([] si inconnue)."""
    if offre in transitions:
        boites = transitions[offre]
        return sorted(boites, key=boites.get, reverse=True)
    else:
        return []


def recos_markov(session, modele):
    """Les successeurs de la dernière offre, puis les offres voisines pour combler.

    Sans doublon, sans offre déjà vue, et seulement des offres du catalogue.
    """
    der = session[-1]
    candidats = successeurs(modele["transitions"], der) + [der + e for e in modele["top_ecarts"]]
    catalogue = set(modele["ids_offres"])
    recos = []
    for k in candidats:
        if k in catalogue and k not in session and k not in recos:
            recos.append(k)
    return recos[:10]
