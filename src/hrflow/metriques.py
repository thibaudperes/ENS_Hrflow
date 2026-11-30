"""Les métriques du challenge."""

import numpy as np


def mrr_at_10(recos, cibles):
    """Moyenne de 1 / rang de la cible dans les 10 premières recommandations (0 si absente)."""
    score = 0
    for liste, cible in zip(recos, cibles, strict=True):  # une liste de recommandations par session
        top_10 = list(liste[:10])  # sans jamais dépasser la 10e position
        if cible in top_10:
            score = score + 1 / (top_10.index(cible) + 1)  # rang de la 1re apparition
    return score / len(recos)


def hit_at_10(recos, cibles):
    """Part des sessions dont la cible est dans les 10 premières recommandations."""
    touches = [cible in liste[:10] for liste, cible in zip(recos, cibles, strict=True)]
    return sum(touches) / len(recos)


def accuracy(pred, vrai):
    """Part des actions bien devinées ; numpy compare élément par élément."""
    return (np.array(pred) == np.array(vrai)).mean()


def score_final(mrr, acc):
    """Le score du challenge : 0,7 × MRR@10 + 0,3 × accuracy."""
    return 0.7 * mrr + 0.3 * acc
