"""Les fonctions du notebook, dans le même ordre."""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


def numeroter_chaines(x_train, y_train):
    """Un numéro de chaîne par session : les morceaux d'une même navigation ont le même."""
    lien = (y_train["job_id"] == x_train["premiere_suivante"])
    ## Une liste de True et False

    chaines = []
    numero = 0   # numéro 0 = 1re chaîne, numéro 1 = 2e chaîne, etc.
    for s in range(len(x_train)):  ## je parcours chaque session de x_train
        chaines.append(numero)  ## j'ajoute le numéro de la chaîne en cours
        if lien.iloc[s] == False:  ## la session n'est pas liée à la suivante : la chaîne s'arrête
            numero = numero + 1
    return chaines


def mrr_at_10(recos, cibles):
    """Moyenne de 1/rang de la cible dans les 10 recommandations (0 si absente)."""
    score = 0
    ## recos : les 10 recommandations de chaque session ; cibles : la vraie offre suivante de chaque session
    for k in range(len(recos)):  ## on parcourt chaque liste de recos (pas encore les éléments d'une liste)
        for i in range(len(recos[k][:10])):  ## on parcourt chaque élément d'une liste
            if recos[k][i] == cibles[k]:
                score = score + 1/(i+1)
    return score/len(recos)


def hit_at_10(recos, cibles):
    """Part des sessions dont la cible est dans les 10 recommandations."""
    score = 0
    for k in range(len(recos)):
        for i in range(len(recos[k][:10])):
            if recos[k][i] == cibles[k]:
                score = score + 1
    return score/len(recos)


def popularite(x_tr, x_val):
    """Les 10 offres les plus cliquées à l'entraînement, sans celles de la session."""
    ## Compter les clics sur les sessions d'entraînement seulement
    compteur = {}
    for session in x_tr["job_ids"]:
        for offre in session:
            compteur[offre] = compteur.get(offre, 0) + 1

    classement = sorted(compteur, key=compteur.get, reverse=True)

    recos = []
    for session in x_val["job_ids"]:  # ici je balaye toutes les sessions de validation
        recos.append([k for k in classement if k not in session][:10])
    return recos


def calculer_ecart(x_tr, y_tr):
    """Écart entre la cible et la dernière offre de chaque session."""
    ## Ici je garde la dernière offre de chaque session du train
    x_tr["derniere"] = [session[-1] for session in x_tr["job_ids"]]

    ## Calculer l'écart entre la cible et la dernière offre
    ecart = y_tr["job_id"] - x_tr["derniere"]
    return ecart


def voisins(x_val, top_ecarts):
    """Les offres situées aux écarts les plus fréquents de la dernière offre."""
    recos_ecart = []
    for session in x_val["job_ids"]:
        der = session[-1]
        recos_ecart.append([der + k for k in top_ecarts if der + k not in session][:10])
    return recos_ecart


def compter_transitions(x_tr, y_tr):
    """transitions[a][b] : nombre de fois où un candidat est allé de l'offre a à l'offre b."""
    transitions = {}
    for session in x_tr["job_ids"]:  ## je balaye chaque session
        for a, b in zip(session, session[1:]):  ## je balaye tous les couples (a, b)
            if a not in transitions:
                transitions[a] = {}  ## je crée un dico vide pour la clé a ; b sera une clé du sous-dico
            transitions[a][b] = transitions[a].get(b, 0) + 1

    for session, cible in zip(x_tr["job_ids"], y_tr["job_id"]):  # parcours des sessions et de leurs cibles
        last = session[-1]
        if last not in transitions:
            transitions[last] = {}  ## je crée un dico vide pour la clé last
        transitions[last][cible] = transitions[last].get(cible, 0) + 1
    return transitions


def successeurs(transitions, offre):
    """Les successeurs d'une offre, du plus fréquent au moins fréquent."""
    if offre in transitions:
        boites = transitions[offre]
        return sorted(boites, key=boites.get, reverse=True)
    else:
        return []


def markov(x_val, transitions, top_ecarts, offres):
    """Les successeurs de la dernière offre, complétés par les voisins."""
    recos_markov = []
    for session in x_val["job_ids"]:
        der = session[-1]
        candidats = successeurs(transitions, der) + [der + e for e in top_ecarts]
        # sans doublon (un successeur peut aussi être un voisin), et seulement des offres du catalogue (un voisin peut ne pas exister)
        liste = []
        for k in candidats:
            if k not in session and k not in liste and str(k) in offres:
                liste.append(k)
        recos_markov.append(liste[:10])
    return recos_markov


def vectoriser(offres):
    """Une ligne TF-IDF par offre (M), et le lien entre numéro d'offre et ligne de M."""
    ids_offres = [int(k) for k in offres.keys()]
    textes = list(offres.values())

    tfidf = TfidfVectorizer(max_features=50000, min_df=2, strip_accents="unicode")
    M = tfidf.fit_transform(textes)

    id_vers_ligne = {o: i for i, o in enumerate(ids_offres)}
    return ids_offres, M, id_vers_ligne


def recos_texte(session, M, ids_offres, id_vers_ligne, n=10):
    """Les n offres dont le texte est le plus proche du profil de la session."""
    lignes = [id_vers_ligne[o] for o in session if o in id_vers_ligne]
    # si aucune offre de la session n'a de texte, il n'y a pas de profil (sinon division par 0)
    if len(lignes) == 0:
        return []
    poids = np.arange(1, len(lignes) + 1)
    profil = np.asarray((poids @ M[lignes]) / poids.sum()).ravel()
    scores = M @ profil
    meilleures = np.argsort(-scores)[:n + len(session)]
    candidats = [ids_offres[i] for i in meilleures]
    return [o for o in candidats if o not in session][:n]


def candidats_hybride(session, transitions, ecart, M, ids_offres, id_vers_ligne):
    """Les offres proposées par Markov, les écarts et le texte, sans doublon ni offre vue."""
    der = session[-1]
    A = set(successeurs(transitions, der)[:50])
    # les offres aux 50 écarts les plus fréquents, comme pour le modèle des voisins
    B = set(der + e for e in ecart.value_counts().index[:50])
    C = set(recos_texte(session, M, ids_offres, id_vers_ligne, n=50))
    # je retire aussi les numéros qui ne sont pas des offres du catalogue
    return ((A | B | C) & set(ids_offres)) - set(session)


def notes(session, candidats, transitions, freq_ecart, M, id_vers_ligne):
    """Les 3 notes de chaque candidate, chacune divisée par la meilleure de son modèle."""
    der = session[-1]
    candidats = list(candidats)

    m = np.array([transitions.get(der, {}).get(c, 0) for c in candidats], dtype=float)
    v = np.array([freq_ecart.get(c - der, 0) for c in candidats], dtype=float)

    lignes = [id_vers_ligne[o] for o in session if o in id_vers_ligne]
    if len(lignes) == 0:
        # si aucune offre de la session n'a de texte, la note texte vaut 0 (sinon division par 0)
        t = np.zeros(len(candidats))
    else:
        poids = np.arange(1, len(lignes) + 1)
        profil = np.asarray((poids @ M[lignes]) / poids.sum()).ravel()
        t = np.array([(M[id_vers_ligne[c]] @ profil)[0] if c in id_vers_ligne else 0 for c in candidats], dtype=float)

    for x in (m, v, t):
        if x.max() > 0:
            x /= x.max()
    return candidats, m, v, t


def recos_hybride(session, transitions, ecart, freq_ecart, M, ids_offres, id_vers_ligne,
                  wm=1, wv=0.5, wt=0.5):
    """Les 10 candidates qui ont la meilleure somme pondérée des 3 notes."""
    cands, m, v, t = notes(
        session,
        candidats_hybride(session, transitions, ecart, M, ids_offres, id_vers_ligne),
        transitions, freq_ecart, M, id_vers_ligne,
    )
    total = wm * m + wv * v + wt * t
    ordre = np.argsort(-total)[:10]
    return [cands[i] for i in ordre]


def recall_candidats(sessions, cibles, transitions, ecart, M, ids_offres, id_vers_ligne):
    """Part des sessions dont la cible est parmi les candidates, avant le classement."""
    score = 0
    tailles = []  ## le nombre de candidates de chaque session
    for k in range(len(sessions)):
        cands = candidats_hybride(sessions[k], transitions, ecart, M, ids_offres, id_vers_ligne)
        tailles.append(len(cands))
        if cibles[k] in cands:
            score = score + 1
    return score/len(sessions), np.mean(tailles)


def accuracy(pred, vrai):
    """Part des actions bien devinées."""
    ## on compare les prédictions (view ou apply) avec les vraies actions, élément par élément
    return (np.array(pred) == np.array(vrai)).mean()


def derniere_action(x_val):
    """La prochaine action prédite : la dernière action de chaque session."""
    lastaction = []
    for session in x_val["actions"]:
        lastaction.append(session[-1])
    return lastaction


def score_final(mrr, acc):
    """Le score du challenge."""
    return 0.7*mrr + 0.3*acc
