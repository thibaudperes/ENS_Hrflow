"""Le texte des offres : TF-IDF et profil pondéré de la session (notebook, section 6)."""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


def vectoriser(offres: dict):
    """M : une ligne TF-IDF par offre ; ids_offres et id_vers_ligne relient offres et lignes."""
    ids_offres = [int(k) for k in offres.keys()]  # les clés JSON sont du texte : "84" → 84
    textes = list(offres.values())  # dans le même ordre que ids_offres
    tfidf = TfidfVectorizer(max_features=50000, min_df=2, strip_accents="unicode")
    M = tfidf.fit_transform(textes)
    id_vers_ligne = {o: i for i, o in enumerate(ids_offres)}
    return M, ids_offres, id_vers_ligne


def profil(session, modele):
    """Moyenne des vecteurs des offres de la session, avec des poids 1, 2, 3… vers la fin."""
    id_vers_ligne = modele["id_vers_ligne"]
    lignes = [id_vers_ligne[o] for o in session if o in id_vers_ligne]
    # Correction (sécurité) : sans aucune offre avec un texte, poids.sum() vaudrait 0.
    if not lignes:
        return None
    poids = np.arange(1, len(lignes) + 1)
    return np.asarray((poids @ modele["M"][lignes]) / poids.sum()).ravel()


def recos_texte(session, modele, n=10):
    """Les n offres les plus proches du profil (cosinus), sans les offres déjà vues."""
    p = profil(session, modele)
    if p is None:
        return []
    scores = modele["M"] @ p  # les lignes de M sont normalisées : même classement que le cosinus
    meilleures = np.argsort(-scores)[: n + len(session)]
    candidats = [modele["ids_offres"][i] for i in meilleures]
    return [o for o in candidats if o not in session][:n]
