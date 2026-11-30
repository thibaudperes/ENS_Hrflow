# HrFlow : recommander la prochaine offre d'emploi d'un candidat

[![CI](https://github.com/thibaudperes/hrflow-recommandation/actions/workflows/ci.yml/badge.svg)](https://github.com/thibaudperes/hrflow-recommandation/actions/workflows/ci.yml)
[![Licence : MIT](https://img.shields.io/badge/licence-MIT-blue.svg)](LICENSE)

Système de recommandation par session, construit sur les données du
[Challenge Data ENS × HrFlow.ai](https://challengedata.ens.fr/challenges/164) : un modèle hybride
simple, une validation honnête, et une API conteneurisée, testée en local.

## Le problème

Un candidat ouvre des offres d'emploi les unes après les autres :
c'est une **session**. À partir de cette session, il faut deviner
**la prochaine offre** qu'il ouvrira, en proposant une **liste de
10 offres classées** (la bonne doit être le plus haut possible),
ainsi que sa **prochaine action** (`view` ou `apply`).
Score : 0,7 × MRR@10 (1 point si la bonne offre est 1re, 1/2 si
elle est 2e…, 0 si elle est absente) + 0,3 × la part d'actions
bien prédites.

## 3 résultats clés

Validation groupée par chaîne de sessions : 12 664 sessions d'entraînement, 3 218 de validation
(source : [`results/validation.json`](results/validation.json)).

| | Résultat |
|---|---|
| **Score final** | **0,3194** (0,7 × MRR@10 de l'hybride + 0,3 × accuracy de l'action) |
| **Hybride face à la popularité** | MRR@10 de **0,0889** contre 0,0051, environ 17 fois mieux |
| **Action** | **85,74 %** de bonnes réponses en répétant la dernière action de la session |

Une première version de ce projet (avec mise à jour en ligne du modèle) a obtenu 0,3269 sur le
test public du challenge, 11e sur 70, alors que sa validation par chaîne prévoyait 0,3228. Cette
version-ci n'a pas été soumise.

| Modèle | Popularité | Texte | Offres voisines | Markov | **Hybride** |
|---|---:|---:|---:|---:|---:|
| MRR@10 | 0,0051 | 0,0162 | 0,0336 | 0,0793 | **0,0889** |

## 3 idées fortes

**1. Une fuite de données, mesurée puis écartée.** Dans **60,5 %** des sessions d'entraînement,
l'offre à prédire est la première offre de la session suivante : de longues navigations ont été
coupées en morceaux numérotés à la suite. Les 15 882 sessions ne forment en fait que 6 267
navigations (jusqu'à 14 morceaux). En conditions réelles, on ne connaît jamais la session suivante
d'un candidat : le modèle n'utilise pas cette information. La validation est découpée **par chaîne**
(`GroupShuffleSplit`) : une navigation est entièrement d'un seul côté. Pour Markov, un découpage au
hasard donne 0,0811 contre 0,0793 par chaîne : un gain trompeur, faible ici, que ce découpage
supprime ([`results/fuite.json`](results/fuite.json)).

**2. Un hybride à trois juges.**
- **Markov** : les transitions entre offres, comptées dans un dictionnaire de dictionnaires
  (« après l'offre A, les candidats vont vers B ») ;
- **Offres voisines** : la prochaine offre a souvent un numéro proche de la dernière, car les
  candidats font défiler la liste ;
- **Texte** : TF-IDF des offres, et un profil de session pondéré vers les dernières offres ouvertes ;
  il rapproche les offres par leur contenu, y compris celles jamais vues à l'entraînement.

Les trois juges proposent leurs favorites (une shortlist limitée aux offres du catalogue), notent
chaque candidate, chaque note est divisée par son maximum, puis une somme pondérée (1 ; 0,5 ; 0,5)
classe les candidates. L'hybride fait mieux que chaque juge seul.

**3. La mise en production, testée en local.**
- **API FastAPI** : `POST /recommend` (une session → 10 offres et l'action), `GET /health`,
  validation des entrées (erreur 422 sur une offre inconnue ou des longueurs différentes), et page
  `/docs` avec un exemple prérempli ;
- **logs JSON** : une ligne par requête (session reçue, recommandations, latence) ;
- **Docker** : image construite en deux couches avec uv, utilisateur non root, modèle monté en
  lecture seule sur `/models` (il n'est pas dans l'image) ;
- **CI GitHub Actions** : ruff, pytest, puis construction de l'image ;
- **détection de dérive** : chaque session est résumée en 7 nombres, comparés entre sessions
  d'entraînement et de test par un test de Kolmogorov-Smirnov ;
- **MLflow** : une run par évaluation, en local.

```mermaid
flowchart LR
    data[(data/raw<br/>données du challenge<br/>non versionnées)] --> evaluer[scripts/evaluer.py]
    evaluer --> results[results/*.json]
    evaluer --> mlflow[MLflow local]
    data --> entrainer[scripts/entrainer.py]
    entrainer --> modele[models/modele.joblib]
    modele -->|monté en lecture seule| api[Conteneur Docker<br/>API FastAPI]
    requete[POST /recommend] --> api
    api --> logs[logs JSON]
    data --> derive[scripts/verifier_derive.py<br/>test KS]
    code[code et tests] --> ci[GitHub Actions<br/>ruff, pytest, docker build]
```

## Le notebook pas à pas

[`notebooks/hrflow_pas_a_pas.ipynb`](notebooks/hrflow_pas_a_pas.ipynb) déroule tout le projet comme
un cours : pour chaque étape, le pourquoi, un mini-exemple, puis le code commenté. C'est la
meilleure porte d'entrée. Le code de `src/hrflow/` en reprend les fonctions et retrouve les mêmes
scores. Les numéros d'offres des exemples sont fictifs, et les sorties qui montraient des données
du challenge sont effacées.

## Reproduire

Les données ne sont pas fournies : après inscription au challenge, placer `x_train.csv`,
`y_train.csv`, `x_test.csv` et `job_listings.json` dans `data/raw/`.

```bash
uv sync
uv run python scripts/evaluer.py          # scores de validation → results/, une run MLflow
uv run python scripts/entrainer.py        # modèle final → models/modele.joblib
uv run python scripts/soumettre.py        # prédictions du test → submissions/soumission.csv
uv run python scripts/verifier_derive.py  # dérive entre sessions d'entraînement et de test
uv run pytest                             # tests sur des données synthétiques
```

L'API dans Docker (après `entrainer.py`) :

```bash
docker build -t hrflow-reco .
docker run --rm -p 8080:8080 -v "$(pwd)/models:/models:ro" hrflow-reco
curl -X POST http://127.0.0.1:8080/recommend \
  -H "Content-Type: application/json" \
  -d '{"job_ids": [415, 409, 410], "actions": ["view", "view", "apply"]}'
```

Documentation interactive : http://127.0.0.1:8080/docs.

## Limites

- Les poids de l'hybride (1 ; 0,5 ; 0,5) viennent d'une première version du projet : ils n'ont pas
  été réajustés pour cet hybride.
- Markov ne regarde que la dernière offre de la session : pas de modèle de séquence.
- Le texte seul reste faible (MRR@10 de 0,0162) : les candidats suivent l'ordre de la liste plus que
  le contenu des offres.
- Une seule coupe de validation : les scores ont une part d'incertitude.
- Les scores de cette version sont ceux de la validation par chaîne : elle n'a pas été soumise au
  challenge. Pour la première version, cette validation avait prévu le score public à 0,005 près
  (0,3228 contre 0,3269).
- L'API et la détection de dérive tournent en local : elles n'ont jamais vu de vrai trafic.

## Arborescence

```
notebooks/hrflow_pas_a_pas.ipynb       le projet pas à pas (porte d'entrée)
src/hrflow/
  donnees.py  metriques.py  chaines.py          données, métrique, fuite et découpages
  simples.py  markov.py  texte.py  hybride.py   les modèles
  api.py  serve.py                              API FastAPI
  derive.py                                     profils de sessions et test KS
scripts/   evaluer.py  entrainer.py  soumettre.py  verifier_derive.py
results/   validation.json  fuite.json
tests/     tests pytest, sur des données synthétiques
Dockerfile  .github/workflows/ci.yml  pyproject.toml  uv.lock
```

## Licence et données

Code sous licence [MIT](LICENSE). Les données appartiennent à HrFlow.ai et aux organisateurs du
Challenge Data ENS : elles ne sont pas incluses dans ce dépôt et ne sont pas couvertes par cette
licence.
