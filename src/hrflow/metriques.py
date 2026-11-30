"""Métriques du challenge (notebook, section 2)."""

import numpy as np


def mrr_at_10(recos, cibles):
    """Moyenne de 1 / rang de la cible dans les 10 premières recommandations (0 si absente)."""
    score = 0
    for k in range(len(recos)):  # une liste de recommandations par session
        for i in range(len(recos[k][:10])):  # sans jamais dépasser la 10e position
            if recos[k][i] == cibles[k]:
                score = score + 1 / (i + 1)
    return score / len(recos)


def hit_at_10(recos, cibles):
    """Part des sessions dont la cible est dans les 10 premières recommandations."""
    touches = [cible in liste[:10] for liste, cible in zip(recos, cibles, strict=True)]
    return sum(touches) / len(recos)


def accuracy(pred, vrai):
    """Part des actions bien devinées ; numpy compare élément par élément."""
    return (np.array(pred) == np.array(vrai)).mean()


def score_final(mrr, acc):
    # Correction : la première version écrivait « 0,3*acc », qui fabrique un tuple.
    return 0.7 * mrr + 0.3 * acc
