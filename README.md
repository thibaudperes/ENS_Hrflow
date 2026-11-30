# HrFlow : recommander la prochaine offre d'emploi

[![CI](https://github.com/thibaudperes/hrflow-recommandation/actions/workflows/ci.yml/badge.svg)](https://github.com/thibaudperes/hrflow-recommandation/actions/workflows/ci.yml)
[![Licence : MIT](https://img.shields.io/badge/licence-MIT-blue.svg)](LICENSE)

Un candidat consulte des offres d'emploi sur une plateforme. À partir de ces offres, je cherche
à deviner la prochaine qu'il va ouvrir. Et s'il va postuler.

Les données viennent du [Challenge Data ENS × HrFlow.ai](https://challengedata.ens.fr/challenges/164).

Le modèle final obtient 0,3194 en validation. Il classe la bonne offre environ 17 fois mieux
qu'une recommandation par popularité.

Le point le plus intéressant du projet est une fuite dans les données d'entraînement. Un modèle
pouvait obtenir un très bon score grâce à une information absente en conditions réelles. Je l'ai
repérée, puis neutralisée.

Le modèle est servi par une API FastAPI, dans un conteneur Docker. Le tout est testé et vérifié
par une CI.

Stack : Python, pandas, scikit-learn, FastAPI, Docker, pytest, GitHub Actions, MLflow.

## Le problème

Une session, c'est la suite des offres consultées par un candidat. Exemple avec des numéros
fictifs :

```
offres  :  415   409   410
actions :  view  view  apply
```

`view` : le candidat a lu l'offre. `apply` : il a postulé.

Pour chaque session, il faut rendre deux choses :

- une liste de 10 offres classées, qui doit contenir la prochaine offre consultée, le plus haut
  possible ;
- la prochaine action, `view` ou `apply`.

La liste est notée avec le MRR@10. Bonne offre en 1re position : 1 point. En 2e : 1/2. En 3e :
1/3. Et ainsi de suite jusqu'à la 10e. Absente de la liste : 0. On fait la moyenne sur toutes les
sessions.

L'action est notée avec l'accuracy.

```
score = 0,7 × MRR@10 + 0,3 × accuracy
```

Les données : 15 882 sessions d'entraînement, 1 819 sessions de test, et 21 917 offres avec leur
description.

## Démarche

Tous les scores sont mesurés en validation par `scripts/evaluer.py`. Ils sont enregistrés dans
[`results/`](results/).

### 1. Une référence

J'ai commencé par la solution la plus simple. Proposer à tout le monde les 10 offres les plus
populaires.

MRR@10 : 0,0051. La bonne offre n'est dans la liste que pour 1,4 % des sessions.

C'est le score à battre.

### 2. Une fuite dans les données

En explorant les sessions, j'ai remarqué quelque chose d'étrange. Dans 60,5 % des cas, l'offre à
deviner est la première offre de la session suivante.

La raison : de longues navigations ont été coupées en plusieurs sessions.

```
navigation :  415  409  410  388  377  371
sessions   :  [415, 409, 410]   [388, 377, 371]
à deviner pour la 1re session : 388
```

Les 15 882 sessions viennent en fait de 6 267 navigations. Certaines sont coupées en 14 morceaux.

C'est un problème pour deux raisons.

- Un modèle qui lirait la session suivante aurait au moins 0,605 de MRR@10. Sans rien apprendre
  d'utile. En production, on ne connaît pas la suite.
- Avec une validation tirée au hasard, des morceaux d'une même navigation tombent des deux côtés.
  Le score mesuré devient trop optimiste.

Ma solution : reconstituer les navigations, que j'appelle des chaînes. Puis découper la
validation par chaîne, avec `GroupShuffleSplit`. On obtient 12 664 sessions d'entraînement et
3 218 de validation. Aucune navigation n'est des deux côtés.

Le modèle n'utilise jamais la session suivante.

Sur Markov, l'écart entre les deux découpages est faible : 0,0811 au hasard, 0,0793 par chaîne.
Mais au moins, le score annoncé est le bon. Les chiffres sont dans
[`results/fuite.json`](results/fuite.json).

### 3. Trois signaux

J'ai construit trois modèles simples. Chacun part d'une observation.

**Proximité des identifiants : 0,0336.**
Les candidats parcourent souvent les listes du site dans l'ordre. L'offre suivante a donc souvent
un numéro proche de la dernière. Le modèle repère les écarts de numéro les plus fréquents à
l'entraînement. Il propose les offres situées à ces écarts.

**Markov : 0,0793.**
Certains enchaînements reviennent d'un candidat à l'autre. Pour chaque offre, je compte les
offres ouvertes juste après. Je range ces comptes dans un dictionnaire de dictionnaires :

```python
{410: {388: 12, 377: 3}}  # après la 410 : 12 fois la 388, 3 fois la 377
```

Le modèle propose les successeurs les plus fréquents de la dernière offre. Il écarte ceux déjà
vus. S'il en reste moins de 10, il complète avec la proximité.

**Similarité textuelle : 0,0162.**
Chaque description devient un vecteur TF-IDF. Je fais la moyenne des offres de la session, avec
plus de poids pour les dernières. Puis je cherche les offres les plus proches. Seul, ce signal est
faible. Les candidats suivent l'ordre des listes plus que le contenu. Mais c'est le seul qui
regarde ce que disent les offres.

### 4. Le modèle hybride

Aucun signal ne suffit seul. Je les combine en trois étapes.

1. **Candidates.** Les 50 meilleures selon Markov. Les offres à 50 numéros ou moins de la
   dernière. Les 50 plus proches par le texte. J'enlève les offres déjà vues et celles absentes
   du catalogue.
2. **Notes.** Chaque signal note chaque candidate. Je divise par la meilleure note du signal. Tout
   est ainsi entre 0 et 1.
3. **Classement.** `1 × Markov + 0,5 × proximité + 0,5 × texte`. Je garde les 10 meilleures.

MRR@10 : 0,0889. C'est mieux que chaque signal seul. Et environ 17 fois la référence.

![MRR@10 en validation](reports/figures/progression_mrr.png)

### 5. L'action

Une règle simple suffit : reprendre la dernière action de la session. Elle a raison dans 85,74 %
des cas.

Score final : **0,3194**.

## Mise en production

Je voulais que le modèle serve à une autre application. Pas seulement dans un notebook.

- **API.** FastAPI. `POST /recommend` prend une session et renvoie les 10 offres et l'action.
  `GET /health` vérifie que le service tourne. La documentation est sur `/docs`.
- **Entrées vérifiées.** Une offre inconnue ou des listes de tailles différentes renvoient une
  erreur 422. Le service ne plante pas.
- **Logs.** Chaque recommandation écrit une ligne en JSON. Chaque rejet pour offre inconnue aussi.
- **Docker.** Le code et ses dépendances, aux versions fixées par `uv.lock`. Un utilisateur non
  root. Le modèle n'est pas dans l'image. Il est monté en lecture seule au lancement.
- **Tests.** `pytest`, sur des données inventées. Les vraies ne peuvent pas être publiées. Ils
  couvrent la métrique, le découpage par chaîne, les modèles, l'API et la dérive.
- **CI.** À chaque push sur `main`, GitHub Actions lance ruff, les tests et la construction de
  l'image.
- **Dérive.** Chaque session est résumée par 5 indicateurs de comportement. Un test de
  Kolmogorov-Smirnov les compare à ceux de l'entraînement. Sur le test, aucune dérive. Par contre,
  6,7 % des offres consultées dans le test n'apparaissent jamais à l'entraînement.
- **MLflow.** Chaque évaluation est enregistrée, avec ses paramètres et ses scores.

Un appel ressemble à ça :

```
POST /recommend
{"job_ids": [415, 409, 410], "actions": ["view", "view", "apply"]}

réponse : {"job_ids": [...10 offres...], "action": "apply"}
```

```mermaid
flowchart LR
    data[(Données du challenge<br/>non incluses dans ce dépôt)] --> entrainer[scripts/entrainer.py]
    entrainer --> modele[Modèle entraîné]
    modele -->|monté en lecture seule| api[Conteneur Docker<br/>API FastAPI]
    requete[Session] --> api
    api --> reponse[10 offres + action]
    api --> logs[Logs JSON]
    code[Code et tests] --> ci[GitHub Actions<br/>ruff, pytest, build Docker]
```

## Limites

- Les poids 1 / 0,5 / 0,5 viennent d'une recherche sur grille faite plus tôt dans le projet. Je ne
  les ai pas réajustés pour ce modèle.
- Markov ne regarde que la dernière offre. Un modèle de séquence pourrait utiliser toute la
  session.
- Il n'y a qu'un découpage de validation. Une validation croisée groupée donnerait des scores plus
  stables.
- L'API n'est pas déployée. Je l'ai testée en local, sans vrai trafic.

## Reproduire

Les données ne sont pas incluses. Après inscription au challenge, mettre `x_train.csv`,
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

Pour lancer l'API, après `entrainer.py` :

```bash
docker build -t hrflow-reco .
docker run --rm -p 8080:8080 -v "$(pwd)/models:/models:ro" hrflow-reco
curl -X POST http://127.0.0.1:8080/recommend \
  -H "Content-Type: application/json" \
  -d '{"job_ids": [415, 409, 410], "actions": ["view", "view", "apply"]}'
```

## Organisation du dépôt

```
notebooks/hrflow_analyse.ipynb    l'analyse complète, code commenté
src/hrflow/
  donnees.py  metriques.py  chaines.py          données, métrique, chaînes, découpage
  simples.py  markov.py  texte.py  hybride.py   modèles
  api.py  serve.py                              API
  derive.py                                     dérive
scripts/            évaluation, entraînement, soumission, dérive, figure
results/            scores de validation, chiffres de la fuite
reports/figures/    figure du README
tests/              tests sur données inventées
```

Le notebook refait toute l'analyse. Le package `src/hrflow/` contient les mêmes fonctions et
retrouve les mêmes scores. Les numéros d'offres des exemples sont fictifs. Les sorties qui
montraient des données du challenge sont effacées.

## Licence

Code sous licence MIT. Les données appartiennent à HrFlow.ai et aux organisateurs du Challenge
Data ENS. Elles ne sont pas dans ce dépôt.
