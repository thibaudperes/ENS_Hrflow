"""Le modèle de Markov : un dictionnaire de dictionnaires (notebook, section 5)."""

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
        last = session[-1]
        cible = int(cible)
        if last not in transitions:
            transitions[last] = {}
        transitions[last][cible] = transitions[last].get(cible, 0) + 1
    return transitions


def successeurs(transitions, offre):
    """Les successeurs d'une offre, du plus fréquent au moins fréquent ([] si inconnue)."""
    if offre in transitions:
        boites = transitions[offre]
        return sorted(boites, key=boites.get, reverse=True)
    else:
        return []


def recos_markov(session, modele):
    """Les successeurs de la dernière offre, puis les offres voisines pour combler."""
    der = session[-1]
    candidats = successeurs(modele["transitions"], der) + [der + e for e in modele["top_ecarts"]]
    return [k for k in candidats if k not in session][:10]
