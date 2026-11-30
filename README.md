# HrFlow : recommander la prochaine offre d'emploi

[![CI](https://github.com/thibaudperes/hrflow-recommandation/actions/workflows/ci.yml/badge.svg)](https://github.com/thibaudperes/hrflow-recommandation/actions/workflows/ci.yml)
[![Licence : MIT](https://img.shields.io/badge/licence-MIT-blue.svg)](LICENSE)

Sur une plateforme de recrutement, un candidat ouvre des offres les unes après les autres.
L'objectif de ce projet est de deviner, à partir de cette navigation, quelle offre il va
consulter ensuite et s'il va postuler. Les données viennent du
[Challenge Data ENS × HrFlow.ai](https://challengedata.ens.fr/challenges/164).

Le modèle final obtient un score de 0,3194 en validation et classe la bonne offre environ
17 fois mieux qu'une simple recommandation des offres populaires. La partie la plus intéressante
du projet a été de repérer une fuite dans les données d'entraînement, qui aurait complètement
faussé l'évaluation si je ne l'avais pas traitée. Le modèle est ensuite servi par une API FastAPI
dans un conteneur Docker, avec des tests et une intégration continue.

Stack : Python, pandas, scikit-learn, FastAPI, Docker, pytest, GitHub Actions, MLflow.

## Le problème

Une session ressemble à ça (identifiants fictifs) :

```
offres consultées :  415   409   410
actions           :  view  view  apply
```

`view` veut dire que le candidat a seulement lu l'offre, `apply` qu'il a postulé. Pour chaque
session, il faut rendre deux choses : une liste de 10 offres classées, dans laquelle doit
figurer, le plus haut possible, l'offre que le candidat ouvrira ensuite, et sa prochaine action.

La liste est notée avec le MRR@10. Si la bonne offre est en première position, la session
rapporte 1 point ; en deuxième, 1/2 ; en troisième, 1/3, et ainsi de suite jusqu'à la dixième.
Si elle n'est pas dans la liste, la session rapporte 0. On fait ensuite la moyenne sur toutes
les sessions. L'action est notée avec l'accuracy, et le score final vaut :

```
score = 0,7 × MRR@10 + 0,3 × accuracy
```

Les données comptent 15 882 sessions d'entraînement, 1 819 sessions de test et les descriptions
de 21 917 offres.

## Démarche

Tous les scores ci-dessous sont mesurés en validation par `scripts/evaluer.py` et enregistrés
dans [`results/`](results/).

### Une référence pour commencer

Avant de modéliser quoi que ce soit, j'ai regardé ce que donne la solution la plus naïve :
proposer à tout le monde les 10 offres les plus populaires. Le MRR@10 tombe à 0,0051, ce qui veut
dire que la bonne offre se trouve dans la liste dans 5 % des sessions au mieux. C'est le score à
battre.

### Une fuite dans les données

En explorant les sessions, j'ai remarqué que dans 60,5 % des cas, l'offre à deviner était
exactement la première offre de la session suivante. Les données contiennent en fait de longues
navigations qui ont été coupées en plusieurs sessions numérotées à la suite :

```
navigation d'origine :  415  409  410  388  377  371
sessions fournies    :  [415, 409, 410]  [388, 377, 371]
offre à deviner pour la 1re session : 388, le début de la 2e
```

Les 15 882 sessions d'entraînement ne correspondent donc qu'à 6 267 navigations, certaines
coupées jusqu'en 14 morceaux.

Le problème est double. D'abord, un modèle qui regarderait la session suivante atteindrait un
MRR@10 d'au moins 0,605 sans avoir rien appris d'utile, puisqu'en production on ne connaît pas
la suite de la navigation d'un candidat. Ensuite, si on découpe la validation au hasard, des
morceaux d'une même navigation se retrouvent des deux côtés, et le score mesuré devient trop
optimiste.

J'ai donc reconstitué les navigations, que j'appelle des chaînes, et découpé la validation par
chaîne avec `GroupShuffleSplit` : 12 664 sessions pour l'entraînement, 3 218 pour la validation,
et aucune navigation partagée entre les deux. Le modèle n'utilise jamais la session suivante. Sur
Markov, l'écart entre les deux découpages reste modeste (0,0811 au hasard contre 0,0793 par
chaîne), mais au moins le score annoncé correspond à ce qu'on obtiendrait sur de nouvelles
données. Le détail est dans [`results/fuite.json`](results/fuite.json).

### Trois signaux

J'ai ensuite construit trois modèles simples, chacun à partir d'une observation sur la façon dont
les candidats naviguent.

**Proximité des identifiants (0,0336).** Les candidats parcourent souvent les listes du site dans
l'ordre, donc l'offre suivante a fréquemment un numéro proche de la dernière. Le modèle mesure sur
l'entraînement quels écarts d'identifiant reviennent le plus souvent, et propose les offres
situées à ces écarts.

**Markov (0,0793).** Certains enchaînements reviennent d'un candidat à l'autre. Pour chaque offre,
je compte vers quelles offres les candidats sont allés juste après, dans un dictionnaire de
dictionnaires : `{410: {388: 12, 377: 3}}` signifie qu'après la 410, la 388 a été ouverte 12 fois
et la 377 trois fois. Le modèle propose les successeurs les plus fréquents de la dernière offre de
la session, et complète avec la proximité quand ces successeurs ne suffisent pas à remplir les 10 places.

**Similarité textuelle (0,0162).** Chaque description d'offre devient un vecteur TF-IDF. Je calcule
un profil de la session en moyennant les vecteurs de ses offres, avec plus de poids pour les
dernières consultées, puis je cherche les offres les plus proches de ce profil. Seul, ce signal
est faible, car les candidats suivent davantage l'ordre des listes que le contenu des offres.
C'est pourtant le seul des trois qui regarde ce que contiennent les offres.

### Le modèle hybride

Aucun des trois ne suffit seul, alors je les combine :

1. Chaque signal propose des candidates : les 50 meilleures selon Markov, les offres dont
   l'identifiant est à 50 ou moins de la dernière, et les 50 plus proches par le texte. Je retire
   celles déjà vues dans la session et celles qui n'existent pas dans le catalogue.
2. Chaque candidate reçoit une note de chacun des trois signaux, divisée par la meilleure note de
   ce signal pour que tout soit entre 0 et 1.
3. Le score d'une candidate vaut `1 × Markov + 0,5 × proximité + 0,5 × texte`, et je garde les
   10 meilleures.

Le MRR@10 monte à 0,0889, mieux que chacun des signaux seuls et environ 17 fois la référence.

![MRR@10 en validation](reports/figures/progression_mrr.png)

### L'action

Pour l'action, la règle la plus simple marche très bien : reprendre la dernière action de la
session. Elle est juste dans 85,74 % des cas en validation.

Score final : 0,7 × 0,0889 + 0,3 × 0,8574 = **0,3194**.

## Mise en production

Je voulais aussi que le modèle puisse être utilisé par une autre application, et pas seulement
depuis un notebook.

- L'API FastAPI expose `POST /recommend`, qui prend une session et renvoie les 10 offres et
  l'action, et `GET /health` pour vérifier que le service tourne. La documentation interactive
  est sur `/docs`.
- Les entrées sont validées : une offre inconnue ou des listes de tailles différentes renvoient
  une erreur 422 au lieu de faire planter le service. Chaque recommandation, et chaque rejet
  pour offre inconnue, écrit une ligne de log en JSON.
- L'image Docker contient le code et ses dépendances aux versions fixées par `uv.lock`, et tourne
  avec un utilisateur non root. Le modèle entraîné n'est pas dans l'image : il est monté en
  lecture seule au lancement.
- Les tests `pytest` tournent sur des données inventées (métrique, découpage par chaîne, modèles,
  API, dérive), puisque les vraies données ne peuvent pas être publiées.
- À chaque push et à chaque pull request sur `main`, GitHub Actions lance ruff, les tests et la
  construction de l'image. C'est ce qu'indique le badge en haut de la page.
- Pour la dérive, chaque session est résumée par quelques indicateurs, et un test de
  Kolmogorov-Smirnov compare les nouvelles sessions à celles de l'entraînement. Sur les sessions
  de test, il ne détecte pas de changement de comportement, et 6,7 % des offres consultées
  dans le test n'apparaissent jamais à l'entraînement.
- Chaque évaluation est enregistrée dans MLflow, avec ses paramètres et ses scores.

Un appel ressemble à ça :

```
POST /recommend
{"job_ids": [415, 409, 410], "actions": ["view", "view", "apply"]}

réponse : {"job_ids": [...10 offres...], "action": "apply"}
```

```mermaid
flowchart LR
    data[(Données du challenge<br/>non publiées)] --> entrainer[scripts/entrainer.py]
    entrainer --> modele[Modèle entraîné]
    modele -->|monté en lecture seule| api[Conteneur Docker<br/>API FastAPI]
    requete[Session] --> api
    api --> reponse[10 offres + action]
    api --> logs[Logs JSON]
    code[Code et tests] --> ci[GitHub Actions<br/>ruff, pytest, build Docker]
```

## Limites

Ce que j'améliorerais avec plus de temps :

- Les poids 1 / 0,5 / 0,5 de l'hybride viennent d'une recherche sur grille faite lors d'un travail
  antérieur, et n'ont pas été réajustés pour ce modèle. Refaire cette recherche en validation
  serait la première chose à essayer.
- Markov ne regarde que la dernière offre. Un modèle de séquence pourrait exploiter toute la
  session.
- La validation repose sur un seul découpage ; une validation croisée groupée donnerait des scores
  plus stables.
- L'API n'est pas déployée : elle a été testée en local, sans vrai trafic.

## Reproduire

Les données ne sont pas incluses. Après inscription au challenge, il faut placer `x_train.csv`,
`y_train.csv`, `x_test.csv` et `job_listings.json` dans `data/raw/`.

```bash
uv sync
uv run python scripts/evaluer.py          # scores de validation, dans results/
uv run python scripts/entrainer.py        # modèle final, dans models/
uv run python scripts/soumettre.py        # prédictions sur le test, dans submissions/
uv run python scripts/verifier_derive.py  # comparaison entraînement / test
uv run python scripts/figures.py          # figure du README
uv run pytest
```

Pour lancer l'API (après `entrainer.py`) :

```bash
docker build -t hrflow-reco .
docker run --rm -p 8080:8080 -v "$(pwd)/models:/models:ro" hrflow-reco
curl -X POST http://127.0.0.1:8080/recommend \
  -H "Content-Type: application/json" \
  -d '{"job_ids": [415, 409, 410], "actions": ["view", "view", "apply"]}'
```

## Organisation du dépôt

```
notebooks/hrflow_analyse.ipynb    l'analyse complète, avec le code commenté
src/hrflow/
  donnees.py  metriques.py  chaines.py          données, métrique, chaînes et découpage
  simples.py  markov.py  texte.py  hybride.py   modèles
  api.py  serve.py                              API
  derive.py                                     détection de dérive
scripts/            évaluation, entraînement, soumission, dérive, figure
results/            scores de validation et chiffres de la fuite
reports/figures/    figure du README
tests/              tests sur données inventées
```

Le notebook reprend toute l'analyse pas à pas ; le package `src/hrflow/` contient les mêmes
fonctions et retrouve les mêmes scores. Les identifiants utilisés dans les exemples sont fictifs,
et les sorties qui affichaient des données du challenge ont été effacées.

## Licence

Le code est sous licence MIT. Les données appartiennent à HrFlow.ai et aux organisateurs du
Challenge Data ENS : elles ne sont pas dans ce dépôt et ne sont pas couvertes par cette licence.
