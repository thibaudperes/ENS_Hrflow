# HrFlow : deviner la prochaine offre d'emploi qu'un candidat va ouvrir

[![CI](https://github.com/thibaudperes/hrflow-recommandation/actions/workflows/ci.yml/badge.svg)](https://github.com/thibaudperes/hrflow-recommandation/actions/workflows/ci.yml)
[![Licence : MIT](https://img.shields.io/badge/licence-MIT-blue.svg)](LICENSE)

Projet construit sur les données du
[Challenge Data ENS × HrFlow.ai](https://challengedata.ens.fr/challenges/164).

**En bref**

- Un **système de recommandation** : à partir des offres qu'un candidat vient de consulter, proposer
  celles qu'il ouvrira ensuite.
- Une **fuite de données** repérée dans le jeu d'entraînement, mesurée, puis écartée par une
  validation adaptée.
- Le modèle transformé en **service** : une API, une image Docker, des tests automatiques.

---

## Le problème, sur un exemple

Sur un site d'emploi, un candidat ouvre des offres les unes après les autres. Cette suite, c'est
une **session**. Par exemple (numéros fictifs) :

```
offres ouvertes :  415   →   409   →   410
actions        :  view      view      apply      (view = consulter, apply = postuler)
```

Deux questions :

1. **Quelle offre va-t-il ouvrir juste après ?** On ne doit pas donner une seule réponse, mais une
   **liste de 10 offres, classées** de la plus probable à la moins probable.
2. **Va-t-il seulement la consulter (`view`) ou postuler (`apply`) ?**

## Comment on est noté

**Pour la liste de 10 offres : le MRR@10.** On regarde à quel rang se trouve la bonne offre
dans notre liste :

| La bonne offre est… | Points |
|---|---|
| 1re de la liste | 1 |
| 2e | 1/2 |
| 3e | 1/3 |
| … 10e | 1/10 |
| absente de la liste | 0 |

Le **MRR@10** est la moyenne de ces points sur toutes les sessions. Il vaut 1 si la bonne offre
est toujours en tête, et 0 si elle n'est jamais dans la liste.

**Pour l'action :** la part de bonnes réponses (*accuracy*).

**Score final = 0,7 × MRR@10 + 0,3 × accuracy de l'action.**

## Résultats

Mesurés sur une validation de 3 218 sessions, jamais vues à l'entraînement
(source : [`results/validation.json`](results/validation.json)).

**Score final : 0,3194.**

| Méthode | Ce qu'elle propose | MRR@10 |
|---|---|---:|
| Popularité | les 10 offres les plus consultées par tout le monde | 0,0051 |
| Texte | les offres dont la description ressemble à celles de la session | 0,0162 |
| Offres voisines | les offres dont le numéro est proche de la dernière ouverte | 0,0336 |
| Markov | les offres que les autres candidats ont ouvertes juste après la dernière | 0,0793 |
| **Hybride** | **les trois précédentes combinées** | **0,0889** |

Pour l'action, **répéter la dernière action de la session** donne **85,74 %** de bonnes réponses.

Un MRR@10 de 0,0889 paraît faible, mais il faut retrouver une offre précise parmi des milliers :
l'hybride fait environ **17 fois mieux** que de proposer les offres les plus populaires.

Une première version de ce projet (avec une mise à jour du modèle en continu) a obtenu **0,3269**
sur le test public du challenge, **11e sur 70**. Sa validation avait prévu 0,3228, soit le bon
score à 0,005 près. La version de ce dépôt n'a pas été soumise.

---

## Idée 1 : un piège dans les données

En regardant les données, on remarque que **dans 60,5 % des sessions, l'offre à deviner est
exactement la première offre de la session suivante**.

L'explication : de longues navigations ont été **découpées en morceaux**, numérotés à la suite.

```
une même navigation :  415 → 409 → 410 → 388 → 377 → 371
découpée en sessions :  [415, 409, 410]   [388, 377, 371]
                                    ↑ à deviner : 388 = début de la session suivante
```

Les 15 882 sessions ne forment en réalité que **6 267 navigations** (jusqu'à 14 morceaux pour
une seule).

**Pourquoi c'est un problème :** si on mélange les sessions au hasard pour créer la validation,
les morceaux d'une même navigation se retrouvent des deux côtés. Le modèle a alors déjà vu « la
suite » pendant l'entraînement, et son score de validation est trop beau. Et dans la vraie vie, on
ne connaît jamais la session suivante d'un candidat.

**La solution :** recoller les morceaux en **chaînes**, puis découper la validation **par chaîne**
(`GroupShuffleSplit`) : une navigation est entièrement à l'entraînement, ou entièrement en
validation. Le score obtenu est alors honnête, comme l'a confirmé le test public pour la première
version (0,005 d'écart).
Les chiffres de la fuite sont dans [`results/fuite.json`](results/fuite.json).

## Idée 2 : trois juges, puis un vote

Chaque méthode simple voit une partie de la vérité. On les fait travailler ensemble.

**Les trois juges :**

- **Markov** regarde la dernière offre ouverte et compte, sur tout l'entraînement, vers quelles
  offres les candidats sont allés juste après. Ces comptes sont rangés dans un dictionnaire de
  dictionnaires : `{410: {388: 12, 377: 3}, …}`, c'est-à-dire « après 410, on est allé 12 fois
  vers 388 et 3 fois vers 377 ».
- **Offres voisines** : les candidats font souvent défiler la liste du site, donc la prochaine
  offre a souvent un numéro proche de la dernière.
- **Texte** : chaque description d'offre est transformée en vecteur (TF-IDF). On fait la moyenne
  des offres de la session, en donnant plus de poids aux dernières, puis on cherche les offres les
  plus ressemblantes. C'est le seul juge qui regarde le contenu des offres : il peut proposer une
  offre que personne n'a encore ouverte, ce que Markov ne peut pas faire.

**Le vote :**

1. Markov et Texte proposent chacun leurs 50 meilleures candidates, Offres voisines toutes les
   offres à 50 numéros ou moins de la dernière ; on les réunit (en retirant les offres déjà vues
   et celles absentes du catalogue) ;
2. chaque juge donne une note à chaque candidate, divisée par sa note maximale (pour que les trois
   notes soient entre 0 et 1) ;
3. on additionne : **1 × Markov + 0,5 × voisines + 0,5 × texte** ;
4. les 10 candidates avec le plus grand total forment la liste.

## Idée 3 : du modèle au service

Un modèle dans un notebook ne sert qu'à son auteur. Ici, il est utilisable par une autre
application.

- **Une API** (FastAPI) : on lui envoie une session, elle renvoie la liste et l'action.

  ```
  envoi   : {"job_ids": [415, 409, 410], "actions": ["view", "view", "apply"]}
  réponse : {"job_ids": [10 offres recommandées], "action": "apply"}
  ```

  Une entrée invalide (offre inconnue, listes de longueurs différentes) renvoie une erreur claire
  (code 422) au lieu de faire planter le service. Chaque recommandation, et chaque rejet pour offre
  inconnue, est noté dans un journal (logs JSON).
- **Une image Docker** : le code et ses bibliothèques, aux versions exactes, dans une « boîte »
  qui tourne à l'identique sur n'importe quelle machine. Le modèle entraîné n'est pas dans
  l'image : il est branché au lancement, en lecture seule.
- **Des tests automatiques** (pytest), sur des données inventées : ils vérifient par exemple que
  la métrique est juste et que la liste ne propose jamais une offre déjà vue.
- **L'intégration continue** (GitHub Actions) : à chaque envoi de code sur la branche `main` et à chaque
  pull request, une machine
  relance la vérification du style (ruff), les tests et la construction de l'image. Le badge vert
  en haut de cette page en est le résultat.
- **La détection de dérive** : chaque session est résumée en 7 nombres (longueur, part de
  candidatures…), et un test statistique (Kolmogorov-Smirnov) vérifie que les nouvelles sessions
  ressemblent à celles de l'entraînement. Si les candidats changent de comportement, on le voit.

```mermaid
flowchart LR
    data[(Données du challenge<br/>absentes du dépôt)] --> entrainer[scripts/entrainer.py]
    entrainer --> modele[Modèle entraîné]
    modele -->|branché en lecture seule| api[Image Docker<br/>API FastAPI]
    requete[Une session] --> api
    api --> reponse[10 offres + action]
    api --> logs[Journal JSON]
    code[Code et tests] --> ci[GitHub Actions<br/>ruff, pytest, image]
```

---

## Le notebook pas à pas

[`notebooks/hrflow_pas_a_pas.ipynb`](notebooks/hrflow_pas_a_pas.ipynb) refait tout le projet comme
un cours : pour chaque étape, le pourquoi, un petit exemple, puis le code commenté. C'est la
meilleure porte d'entrée. Le code de `src/hrflow/` en reprend les fonctions et retrouve les mêmes
scores. Les numéros d'offres des exemples sont fictifs, et les sorties qui montraient des données
du challenge sont effacées.

## Reproduire

Les données ne sont pas fournies : après inscription au challenge, placer `x_train.csv`,
`y_train.csv`, `x_test.csv` et `job_listings.json` dans `data/raw/`.

```bash
uv sync
uv run python scripts/evaluer.py          # scores de validation → results/
uv run python scripts/entrainer.py        # modèle final → models/modele.joblib
uv run python scripts/soumettre.py        # prédictions du test → submissions/soumission.csv
uv run python scripts/verifier_derive.py  # dérive entre sessions d'entraînement et de test
uv run pytest                             # tests sur des données inventées
```

L'API dans Docker (après `entrainer.py`) :

```bash
docker build -t hrflow-reco .
docker run --rm -p 8080:8080 -v "$(pwd)/models:/models:ro" hrflow-reco
curl -X POST http://127.0.0.1:8080/recommend \
  -H "Content-Type: application/json" \
  -d '{"job_ids": [415, 409, 410], "actions": ["view", "view", "apply"]}'
```

Documentation interactive de l'API : http://127.0.0.1:8080/docs.

## Limites

- Les poids du vote (1 ; 0,5 ; 0,5) viennent de la première version du projet : ils n'ont pas été
  réajustés.
- Markov ne regarde que la dernière offre ouverte, pas toute la session.
- Le texte seul reste faible (0,0162) : les candidats suivent l'ordre de la liste du site plus que
  le contenu des offres.
- Une seule coupe de validation : les scores ont une part d'incertitude.
- L'API et la détection de dérive tournent en local : elles n'ont jamais reçu de vrai trafic.

## Arborescence

```
notebooks/hrflow_pas_a_pas.ipynb       le projet pas à pas (porte d'entrée)
src/hrflow/
  donnees.py  metriques.py  chaines.py          données, métrique, fuite et découpages
  simples.py  markov.py  texte.py  hybride.py   les juges et le vote
  api.py  serve.py                              API FastAPI
  derive.py                                     détection de dérive
scripts/   evaluer.py  entrainer.py  soumettre.py  verifier_derive.py
results/   validation.json  fuite.json
tests/     tests pytest, sur des données inventées
Dockerfile  .github/workflows/ci.yml  pyproject.toml  uv.lock
```

## Licence et données

Code sous licence [MIT](LICENSE). Les données appartiennent à HrFlow.ai et aux organisateurs du
Challenge Data ENS : elles ne sont pas incluses dans ce dépôt et ne sont pas couvertes par cette
licence.
