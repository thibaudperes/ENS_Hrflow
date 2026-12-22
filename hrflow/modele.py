"""Les fonctions du notebook, dans le même ordre."""

import numpy as np
from lightgbm import LGBMRanker
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupShuffleSplit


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


def compter_covisit(x_tr, y_tr):
    """covisit[a][b] : nombre de sessions d'entraînement où les offres a et b sont vues ensemble."""
    covisit = {}
    for session, cible in zip(x_tr["job_ids"], y_tr["job_id"]):
        vues = set(session + [cible])  ## la cible fait partie de la navigation, comme pour Markov
        for a in vues:
            if a not in covisit:
                covisit[a] = {}
            for b in vues:
                if a != b:
                    covisit[a][b] = covisit[a].get(b, 0) + 1
    return covisit


def votes_covisit(covisit, session):
    """Chaque offre de la session vote pour les offres vues avec elle ; la dernière compte le plus."""
    votes = {}
    for k in range(len(session)):
        poids = k + 1
        if session[k] in covisit:
            for b, nb in covisit[session[k]].items():
                votes[b] = votes.get(b, 0) + poids * nb
    return votes


def covisitation(x_val, covisit):
    """Les 10 offres qui ont le plus de votes de co-visitation, sans celles de la session."""
    recos_covisit = []
    for session in x_val["job_ids"]:
        votes = votes_covisit(covisit, session)
        recos_covisit.append([b for b in sorted(votes, key=votes.get, reverse=True) if b not in session][:10])
    return recos_covisit


def candidats_hybride(session, transitions, ecart, M, ids_offres, id_vers_ligne, covisit):
    """Les offres proposées par Markov, les écarts, le texte et la co-visitation, sans doublon ni offre vue."""
    der = session[-1]
    A = set(successeurs(transitions, der)[:50])
    # les offres aux 50 écarts les plus fréquents, comme pour le modèle des voisins
    B = set(der + e for e in ecart.value_counts().index[:50])
    C = set(recos_texte(session, M, ids_offres, id_vers_ligne, n=50))
    # les 50 offres qui ont le plus de votes de co-visitation
    votes = votes_covisit(covisit, session)
    D = set([b for b in sorted(votes, key=votes.get, reverse=True) if b not in session][:50])
    # je retire aussi les numéros qui ne sont pas des offres du catalogue
    return ((A | B | C | D) & set(ids_offres)) - set(session)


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


def recos_hybride(session, transitions, ecart, freq_ecart, M, ids_offres, id_vers_ligne, covisit,
                  wm=1, wv=0.5, wt=0.5, wc=0.5):
    """Les 10 candidates qui ont la meilleure somme pondérée des 4 notes."""
    cands, m, v, t = notes(
        session,
        candidats_hybride(session, transitions, ecart, M, ids_offres, id_vers_ligne, covisit),
        transitions, freq_ecart, M, id_vers_ligne,
    )
    # la note de co-visitation, divisée par la meilleure, comme les 3 autres
    votes = votes_covisit(covisit, session)
    cv = np.array([votes.get(o, 0) for o in cands], dtype=float)
    if cv.max() > 0:
        cv /= cv.max()
    total = wm * m + wv * v + wt * t + wc * cv
    ordre = np.argsort(-total)[:10]
    return [cands[i] for i in ordre]


def recall_candidats(sessions, cibles, transitions, ecart, M, ids_offres, id_vers_ligne, covisit):
    """Part des sessions dont la cible est parmi les candidates, avant le classement."""
    score = 0
    tailles = []  ## le nombre de candidates de chaque session
    for k in range(len(sessions)):
        cands = candidats_hybride(sessions[k], transitions, ecart, M, ids_offres, id_vers_ligne, covisit)
        tailles.append(len(cands))
        if cibles[k] in cands:
            score = score + 1
    return score/len(sessions), np.mean(tailles)


NOMS_VARIABLES = ["note_markov", "note_ecart", "note_texte", "note_covisit", "markov_brut",
                  "votes_brut", "taille_ecart", "sens_ecart", "clics", "longueur_session"]


def compter_clics(x):
    """clics[o] : nombre de fois où l'offre o a été ouverte dans les sessions de x."""
    clics = {}
    for session in x["job_ids"]:
        for offre in session:
            clics[offre] = clics.get(offre, 0) + 1
    return clics


def variables(session, transitions, ecart, freq_ecart, M, ids_offres, id_vers_ligne, covisit, clics):
    """Les candidates d'une session, et une ligne de 10 variables par candidate (NOMS_VARIABLES)."""
    der = session[-1]
    candidats = candidats_hybride(session, transitions, ecart, M, ids_offres, id_vers_ligne, covisit)
    cands, m, v, t = notes(session, candidats, transitions, freq_ecart, M, id_vers_ligne)
    votes = votes_covisit(covisit, session)
    votes_brut = np.array([votes.get(c, 0) for c in cands], dtype=float)
    if votes_brut.max() > 0:
        cv = votes_brut / votes_brut.max()
    else:
        cv = np.zeros(len(cands))
    markov_brut = np.array([transitions.get(der, {}).get(c, 0) for c in cands], dtype=float)
    ecarts = np.array([c - der for c in cands], dtype=float)
    nb_clics = np.array([clics.get(c, 0) for c in cands], dtype=float)
    X = np.column_stack([m, v, t, cv, np.log1p(markov_brut), np.log1p(votes_brut),
                         np.log1p(np.abs(ecarts)), np.sign(ecarts), np.log1p(nb_clics),
                         np.full(len(cands), len(session))])
    return cands, X


def entrainer_ranker(x, y, M, ids_offres, id_vers_ligne):
    """Le ranker LightGBM : compteurs appris sur 70 % des chaînes de x, ranker sur les 30 % restants."""
    ## je coupe par chaîne, pour que le ranker n'apprenne jamais sur des sessions déjà comptées
    gss = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=0)
    idx_fit, idx_rank = next(gss.split(x, y, groups=x["chaine"]))
    x_fit, x_rank = x.iloc[idx_fit], x.iloc[idx_rank]
    y_fit, y_rank = y.iloc[idx_fit], y.iloc[idx_rank]

    ecart = calculer_ecart(x_fit.copy(), y_fit)
    freq_ecart = dict(ecart.value_counts())
    transitions = compter_transitions(x_fit, y_fit)
    covisit = compter_covisit(x_fit, y_fit)
    clics = compter_clics(x_fit)

    X_list, y_list, groupes = [], [], []
    for session, cible in zip(x_rank["job_ids"], y_rank["job_id"]):
        cands, X = variables(session, transitions, ecart, freq_ecart, M, ids_offres, id_vers_ligne,
                             covisit, clics)
        etiquettes = np.array([1 if c == cible else 0 for c in cands])
        if etiquettes.sum() == 0:  ## la bonne offre n'est pas parmi les candidates : rien à apprendre sur l'ordre
            continue
        X_list.append(X)
        y_list.append(etiquettes)
        groupes.append(len(cands))  ## un groupe = les candidates d'une même session

    ## réglages choisis sur une partie de l'entraînement, sans regarder la validation
    ranker = LGBMRanker(objective="lambdarank", n_estimators=42, learning_rate=0.1,
                        num_leaves=15, min_child_samples=100, random_state=0, verbose=-1)
    ranker.fit(np.vstack(X_list), np.concatenate(y_list), group=groupes)
    return ranker


def recos_ranker(session, transitions, ecart, freq_ecart, M, ids_offres, id_vers_ligne, covisit,
                 clics, ranker):
    """Les 10 candidates les mieux classées par le ranker LightGBM."""
    cands, X = variables(session, transitions, ecart, freq_ecart, M, ids_offres, id_vers_ligne,
                         covisit, clics)
    scores = ranker.predict(X)
    ordre = np.argsort(-scores)[:10]
    return [cands[i] for i in ordre]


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
