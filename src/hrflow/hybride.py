"""Le modèle hybride : présélection, 3 notes normalisées, somme pondérée.

Le modèle est un simple dictionnaire : transitions, top_ecarts, freq_ecart, M, ids_offres,
id_vers_ligne.
"""

import numpy as np

from hrflow.markov import compter_transitions, successeurs
from hrflow.simples import calculer_ecarts, plus_frequents
from hrflow.texte import profil, recos_texte, vectoriser

# Poids repris de la première version du projet (grille de 30 combinaisons sur une moitié
# de la validation par chaîne, vérifiés sur l'autre moitié).
WM, WV, WT = 1, 0.5, 0.5


def entrainer(x_tr, y_tr, offres=None, texte=None) -> dict:
    """Le dictionnaire modele. texte = (M, ids_offres, id_vers_ligne), à réutiliser s'il existe."""
    M, ids_offres, id_vers_ligne = texte if texte is not None else vectoriser(offres)
    ecart = calculer_ecarts(x_tr, y_tr)
    return {
        "transitions": compter_transitions(x_tr, y_tr),
        "top_ecarts": plus_frequents(ecart),
        "freq_ecart": {int(e): int(n) for e, n in ecart.value_counts().items()},
        "M": M,
        "ids_offres": ids_offres,
        "id_vers_ligne": id_vers_ligne,
    }


def candidats_hybride(session, modele):
    """La présélection : ce que proposent les 3 signaux, sans doublons ni offres déjà vues.

    Les Voisins peuvent proposer des numéros sans offre (négatifs, trous dans la numérotation) :
    on ne garde que les offres du catalogue.
    """
    der = session[-1]
    freq_ecart = modele["freq_ecart"]
    top_50_ecarts = sorted(freq_ecart, key=freq_ecart.get, reverse=True)[:50]
    A = set(successeurs(modele["transitions"], der)[:50])  # Markov : 50 favorites
    B = {der + e for e in top_50_ecarts}  # Voisins : offres aux 50 écarts les plus fréquents
    C = set(recos_texte(session, modele, n=50))  # Texte : 50 favorites
    catalogue = set(modele["ids_offres"])
    return ((A | B | C) & catalogue) - set(session)


def notes(session, candidats, modele):
    """Les 3 notes de chaque candidate (Markov, Voisins, Texte), chacune divisée par son max."""
    der = session[-1]
    candidats = list(candidats)  # un ordre fixe : les 3 tableaux de notes suivent cet ordre
    transitions, freq_ecart = modele["transitions"], modele["freq_ecart"]
    M, id_vers_ligne = modele["M"], modele["id_vers_ligne"]

    m = np.array([transitions.get(der, {}).get(c, 0) for c in candidats], dtype=float)
    v = np.array([freq_ecart.get(c - der, 0) for c in candidats], dtype=float)

    p = profil(session, modele)
    if p is not None:
        t = np.array(
            [(M[id_vers_ligne[c]] @ p)[0] if c in id_vers_ligne else 0 for c in candidats],
            dtype=float,
        )
    else:  # aucune offre de la session n'a de texte : note Texte à 0 (au lieu de nan)
        t = np.zeros(len(candidats))

    for x in (m, v, t):  # normalisation par le max, sur place
        if x.max() > 0:
            x /= x.max()
    return candidats, m, v, t


def recos_hybride(session, modele, wm=WM, wv=WV, wt=WT):
    """Les 10 candidates qui ont la meilleure somme pondérée des 3 notes."""
    candidats = candidats_hybride(session, modele)
    if not candidats:  # aucune offre du catalogue à proposer
        return []
    cands, m, v, t = notes(session, candidats, modele)
    total = wm * m + wv * v + wt * t
    ordre = np.argsort(-total)[:10]
    return [cands[i] for i in ordre]
