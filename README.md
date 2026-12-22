# HrFlow – Recommander la prochaine offre d'emploi à partir de la navigation

4ᵉ place au classement de l’ENS Challenge HrFlow.

[![CI](https://github.com/thibaudperes/hrflow-recommandation/actions/workflows/ci.yml/badge.svg)](https://github.com/thibaudperes/hrflow-recommandation/actions/workflows/ci.yml)
[![Licence : MIT](https://img.shields.io/badge/licence-MIT-blue.svg)](LICENSE)

## Contexte

Quand un candidat arrive sur un jobboard sans compte, le site ne sait rien de lui. Beaucoup
de plateformes demandent alors un CV ou un formulaire, mais une partie des candidats
abandonne avant même d'avoir vu une offre.

L'idée du challenge est de faire comme YouTube ou Amazon : recommander uniquement à partir
de la navigation. Les offres qu'un candidat ouvre, et celles auxquelles il postule, en disent
déjà beaucoup sur ce qu'il cherche, sans qu'il ait besoin de se connecter.

La difficulté, c'est que les préférences changent pendant la session. Un candidat peut
commencer par un type de poste, puis partir vers autre chose après quelques offres. Il faut
donc suivre ce qui l'intéresse maintenant, pas seulement au début de sa navigation. C'est
pour ça que mon modèle s'appuie surtout sur les dernières offres consultées.

## Objectif et évaluation

Pour chaque session, il faut prédire deux choses à partir des offres déjà consultées :

1. les 10 offres que le candidat a le plus de chances d'ouvrir ensuite, classées ;
2. sa prochaine action : `view` (il lit l'offre) ou `apply` (il postule).

Aucune information sur le profil n'est disponible (CV, compétences, formation) :
seulement la suite des offres et des actions.

La liste de 10 offres est notée avec le **MRR@10**. Si la bonne offre est 1re, la session
rapporte 1 point ; 2e, 1/2 ; 3e, 1/3 ; et ainsi de suite jusqu'à la 10e. Si elle n'est pas
dans la liste, 0. On fait ensuite la moyenne sur toutes les sessions.

L'action est notée avec l'**accuracy** (la part de bonnes réponses).

    score = 0,7 × MRR@10 + 0,3 × accuracy

Le challenge suggère des approches d'online learning ou de bandits, pour suivre les
préférences qui changent. J'ai préféré des modèles plus simples, plus faciles à valider et à
expliquer, qui s'appuient surtout sur les dernières offres consultées. Ils sont présentés un
par un dans la démarche.

## Données

Le challenge fournit deux types de données : le texte des offres d'emploi, et l'historique
de navigation des candidats sur le jobboard.

### Les offres : `job_listings.json`

Un dictionnaire qui associe à chaque identifiant d'offre son texte de description :

    {"84": "Data Analyst H/F – CDI – Lyon. Nous recherchons…", …}

Ces textes sont volontairement imparfaits, comme sur un vrai site : fautes de frappe, mise
en forme irrégulière, informations manquantes. Le jeu en contient 21 917.

### Les sessions : `x_train.csv` et `x_test.csv`

Une ligne par session de recherche :

| Colonne | Contenu |
|---|---|
| `session_id` | identifiant de la session |
| `job_ids` | la suite des offres ouvertes, dans l'ordre |
| `actions` | l'action sur chaque offre : `view` (le candidat a lu l'offre) ou `apply` (il a postulé) |

Exemple (numéros fictifs) :

| session_id | job_ids | actions |
|---|---|---|
| 1024 | [415, 409, 410] | [view, view, apply] |

Les deux listes ont toujours la même longueur : la k-ième action porte sur la k-ième offre.

### La cible : `y_train.csv`

Pour chaque session d'entraînement, ce que le candidat a fait juste après :

| Colonne | Contenu |
|---|---|
| `session_id` | identifiant de la session (même ordre que `x_train`) |
| `job_id` | l'offre ouverte ensuite |
| `action` | l'action sur cette offre : `view` ou `apply` |

Pour le test, cette cible est cachée : c'est ce qu'il faut prédire.

### Le format de sortie

Une ligne par session de test, avec trois colonnes : `session_id`, `job_id` (la liste des
10 offres recommandées, de la plus probable à la moins probable) et `action` (la prochaine
action prédite).

### Quelques chiffres

- 15 882 sessions d'entraînement et 1 819 sessions de test
- 21 917 offres d'emploi différentes

### Ce que précise l'énoncé

- **Les longues navigations ont été coupées** en plusieurs sessions plus courtes, sans
  chevauchement entre elles. Une même personne peut donc apparaître dans plusieurs
  sessions à la suite.
- **L'entraînement et le test sont séparés par navigation** : aucune session du test
  n'appartient à une navigation présente dans l'entraînement.
- **Les offres ne sont pas consultées de façon équilibrée** : certaines reviennent beaucoup
  plus souvent que d'autres.

Chacun de ces trois points a une conséquence sur la méthode :
- la découpe des navigations crée une fuite (section suivante) ;
- la séparation entre entraînement et test impose de valider par navigation entière ;
- le déséquilibre fait de la recommandation par popularité une première référence naturelle.

## Démarche

J'ai avancé dans cet ordre : d'abord m'assurer que je mesurais correctement, ensuite construire
le modèle petit à petit. À chaque étape, je pars d'une observation sur les données, j'en tire
un modèle simple, et je mesure ce qu'il apporte.

### 1. Une fuite à écarter

L'énoncé prévient que les longues navigations ont été coupées en plusieurs sessions. J'ai
voulu voir ce que ça donnait concrètement dans les données.

Résultat : dans 60,5 % des sessions d'entraînement, l'offre à prédire est exactement la
première offre de la session suivante.

```
navigation d'origine :  415  409  410  388  377  371
sessions fournies    :  [415, 409, 410]   [388, 377, 371]
à prédire pour la 1re session : 388, le début de la 2e
```

En recollant les morceaux, les 15 882 sessions ne forment que 6 267 navigations. Certaines
ont été coupées en 14 morceaux.

C'est ce qu'on appelle une fuite de données : la réponse se trouve en partie ailleurs dans le
fichier. Un modèle qui irait lire la session suivante obtiendrait au moins 0,605 de MRR@10
sans rien avoir appris. Mais sur un vrai site, au moment de recommander, la suite de la
navigation n'existe pas encore.

J'ai donc fixé une règle pour tout le projet : le modèle n'utilise jamais la session suivante.

### 2. Une validation fiable

Pour savoir si un modèle est bon, je mets de côté une partie des sessions d'entraînement.
Le modèle ne les voit pas, et je mesure son score dessus. C'est la validation.

La façon classique est de tirer ces sessions au hasard. Ici, ça pose un problème. Les morceaux
d'une même navigation se retrouveraient des deux côtés, et le modèle serait testé sur des
navigations qu'il connaît déjà en partie. Or l'énoncé précise que le test ne contient que des
navigations nouvelles.

J'ai donc reconstitué les navigations. Deux sessions qui se suivent appartiennent à la même
navigation quand l'offre à prédire de la première est la première offre de la seconde.
J'appelle ces groupes des chaînes.

Ensuite, je découpe par chaîne entière, avec `GroupShuffleSplit` : 80 % des chaînes pour
l'entraînement, 20 % pour la validation. Ça donne 12 664 sessions d'un côté et 3 218 de
l'autre, sans aucune navigation en commun.

Tous les scores de la suite sont mesurés sur ces 3 218 sessions.

### 3. Une référence : les offres populaires

Avant de chercher un bon modèle, il faut savoir ce que vaut le plus simple possible.
L'énoncé dit que certaines offres sont beaucoup plus consultées que d'autres. Je propose donc
à tout le monde les 10 offres les plus consultées.

MRR@10 : 0,0051. La bonne offre n'est dans la liste que pour 1,4 % des sessions.

C'est le score à battre. Il montre aussi que le problème est difficile : il faut retrouver une
offre précise parmi plus de 20 000.

### 4. Premier signal : les numéros d'offres proches

En comparant le numéro de l'offre à prédire avec celui de la dernière offre consultée, j'ai
vu que l'écart est très souvent petit. Les candidats font sans doute défiler une liste, et
ouvrent des offres voisines.

Le modèle est simple. Sur l'entraînement, je mesure quels écarts reviennent le plus souvent.
Pour une nouvelle session, je pars du numéro de la dernière offre et je propose les offres
situées à ces écarts.

MRR@10 : 0,0336. C'est déjà près de 7 fois la référence, sans rien savoir du contenu des
offres.

### 5. Deuxième signal : les enchaînements entre offres

Deuxième observation : certains enchaînements reviennent d'un candidat à l'autre. Après une
offre donnée, beaucoup de candidats ouvrent la même offre suivante.

Pour chaque offre, je compte donc les offres ouvertes juste après, sur tout l'entraînement.
Je range ces comptes dans un dictionnaire de dictionnaires :

```
{410: {388: 12, 377: 3}}     après la 410 : 12 fois la 388, 3 fois la 377
```

Pour une nouvelle session, je regarde sa dernière offre et je propose ses suites les plus
fréquentes. J'écarte les offres déjà vues dans la session. S'il en reste moins de 10, je
complète avec le modèle de l'étape 4.

Ce type de modèle porte un nom : un modèle de Markov. Son principe est que la prochaine offre
ne dépend que de la dernière consultée. Ça correspond bien au problème, puisque les envies
d'un candidat changent en cours de session.

MRR@10 : 0,0803. C'est le signal le plus fort des trois.

J'en ai profité pour vérifier l'effet de l'étape 2. Avec une validation tirée au hasard, ce
même modèle affiche 0,0817. L'écart est faible, mais il va bien dans le sens attendu : le
découpage au hasard est un peu trop optimiste.

### 6. Troisième signal : le texte des offres

Les deux premiers modèles ont une limite. Ils ne connaissent une offre que par son numéro et
par les candidats passés avant. Ils ne savent rien de ce qu'elle contient.

Pour utiliser les descriptions, je transforme chaque texte en une liste de nombres avec la
méthode TF-IDF. Un mot compte beaucoup s'il revient souvent dans l'offre et rarement dans les
autres. Deux offres qui parlent du même métier obtiennent ainsi des listes de nombres proches.

Je résume ensuite la session par un profil : la moyenne de ses offres, où la dernière compte
plus que l'avant-dernière, et ainsi de suite. Puis je propose les offres dont le texte
ressemble le plus à ce profil.

MRR@10 : 0,0162. Seul, ce signal est faible. Les candidats suivent visiblement l'ordre des
listes plus que le contenu des offres. Mais c'est le seul des trois qui regarde ce que disent
les offres, donc il peut aider là où les deux autres n'ont rien à proposer.

### 7. Combiner les trois modèles

J'ai maintenant trois modèles : Markov (étape 5), les écarts de numéros (étape 4) et le
TF-IDF (étape 6). Chacun a ses forces. Je les combine en trois temps.

**1. Chaque modèle propose 50 offres.**

- Markov propose les 50 offres qui suivent le plus souvent la dernière offre de la session.
- Les écarts de numéros proposent les 50 offres situées aux écarts les plus fréquents à
  l'entraînement.
- Le TF-IDF propose les 50 offres dont le texte ressemble le plus à la session.

Je mets toutes ces offres ensemble. Ce sont les candidates. J'enlève celles que le candidat a
déjà vues, et celles qui n'existent pas dans le catalogue.

**2. Chaque modèle note chaque candidate.**

- Note de Markov : combien de fois cette offre a suivi la dernière offre, à l'entraînement.
- Note d'écart : la fréquence de son écart de numéro avec la dernière offre, à
  l'entraînement.
- Note de TF-IDF : à quel point son texte ressemble à la session.

Ces trois notes n'ont pas la même échelle. Je divise donc chacune par la meilleure note du
même modèle. Toutes les notes sont alors entre 0 et 1.

**3. J'additionne les notes et je classe.**

```
note finale = 1 × Markov + 0,5 × écart + 0,5 × TF-IDF
```

Markov compte double, parce que c'est le modèle le plus fiable. Les 10 candidates avec la
meilleure note finale forment la liste.

Exemple avec trois candidates (valeurs fictives) :

| Candidate | Markov | Écart | TF-IDF | Note finale |
|---|---:|---:|---:|---:|
| 388 | 1 | 0,1 | 0,2 | 1 + 0,05 + 0,1 = **1,15** |
| 411 | 0,25 | 1 | 0,5 | 0,25 + 0,5 + 0,25 = **1,00** |
| 502 | 0 | 0 | 1 | 0 + 0 + 0,5 = **0,50** |

La 388 passe en tête grâce à Markov. La 411 la suit de près : Markov la note mal, mais son
écart avec la dernière offre est très fréquent. La 502 n'est soutenue que par le texte.

MRR@10 : 0,0889. La combinaison fait mieux que chacun des trois modèles seul.

J'ai aussi mesuré ce que la combinaison peut faire au mieux. Une offre absente des
candidates ne peut pas finir dans les 10. Or la bonne offre ne figure parmi les candidates
(111 en moyenne) que dans 28,7 % des sessions. Le classement en garde un peu moins de 60 %
dans le top 10, soit 16,9 % des sessions. La marge principale est donc dans le choix des
candidates, avant le classement.

### 8. La prochaine action

Il reste à prédire si le candidat va lire l'offre ou postuler. Une règle très simple suffit :
reprendre la dernière action de la session. Un candidat qui vient de postuler postule souvent
encore, et un candidat qui lit continue de lire.

Cette règle a raison dans 85,74 % des cas.

## Résultats

Scores mesurés sur les 3 218 sessions de validation
([`results/validation.json`](results/validation.json)).

| Modèle | MRR@10 | Bonne offre dans la liste |
|---|---:|---:|
| Offres populaires (référence) | 0,0051 | 1,4 % |
| Texte des offres (TF-IDF) | 0,0162 | 3,4 % |
| Écarts de numéros | 0,0336 | 6,3 % |
| Enchaînements (Markov) | 0,0803 | 15,3 % |
| **Combinaison des trois** | **0,0889** | **16,9 %** |

![MRR@10 en validation](reports/figures/progression_mrr.png)

Le modèle final place la bonne offre dans sa liste pour 16,9 % des sessions, contre 1,4 % pour
la référence. Son MRR@10 est environ 17 fois plus élevé.

Avec l'action, juste dans 85,74 % des cas, le score final est de **0,3194**.

Pour la soumission, le modèle est réentraîné sur toutes les sessions d'entraînement, puis
appliqué aux 1 819 sessions de test. Pour chaque session de test, il ne regarde que ses
propres offres, jamais la session suivante.

## Du notebook à un service

Un modèle qui ne tourne que dans un notebook ne sert qu'à son auteur. J'ai voulu aller un
cran plus loin et le rendre utilisable par une autre application.

**Une API.** C'est une porte d'entrée pour d'autres programmes. On lui envoie une session,
elle répond avec les 10 offres et l'action. Je l'ai écrite avec FastAPI.

```
POST /recommend
{"job_ids": [415, 409, 410], "actions": ["view", "view", "apply"]}

réponse : {"job_ids": [...10 offres...], "action": "apply"}
```

Si la demande est invalide (une offre inconnue, deux listes de tailles différentes), l'API
répond par une erreur claire au lieu de planter. Chaque recommandation est notée dans un
journal, au format JSON.

**Un conteneur Docker.** C'est une boîte qui contient le code et toutes ses bibliothèques, aux
bonnes versions. Elle tourne de la même façon sur n'importe quelle machine. Le modèle entraîné
n'est pas dans la boîte : il est branché au lancement, en lecture seule.

**Des tests automatiques.** Ce sont de petits programmes qui vérifient que le code fait ce
qu'il doit. Par exemple, que le MRR est bien calculé, ou qu'une offre déjà vue n'est jamais
recommandée. Ils tournent sur des données inventées, puisque les vraies ne peuvent pas être
publiées.

**L'intégration continue.** À chaque modification envoyée sur GitHub, une machine relance
automatiquement les tests et reconstruit le conteneur. Le badge vert en haut de la page
indique que tout passe.

**La surveillance de la dérive.** Un modèle vieillit si les candidats changent de
comportement. Je résume chaque session par 7 nombres, puis un test statistique
(Kolmogorov-Smirnov) compare les nouvelles sessions à celles de l'entraînement. Sur les
sessions de test, le comportement ne change pas. Une seule chose ressort : 6,7 % des offres
consultées n'apparaissent jamais dans l'entraînement.

**Le suivi des expériences.** Chaque évaluation est enregistrée avec MLflow, avec ses réglages
et ses scores. Ça permet de comparer deux versions du modèle sans se fier à sa mémoire.

## Le notebook

Toute la démarche est détaillée dans
[`notebooks/hrflow_analyse.ipynb`](notebooks/hrflow_analyse.ipynb), avec le code et les
résultats de chaque étape. Il se lit directement sur GitHub, sans rien installer.

## Limites

- Les candidates ne contiennent la bonne offre que dans 28,7 % des sessions. C'est la
  première piste d'amélioration, avant le classement.
- Les poids 1 / 0,5 / 0,5 viennent d'une recherche faite plus tôt dans le projet. Je ne les
  ai pas réajustés pour cette version.
- Le modèle de Markov ne regarde que la dernière offre. Un modèle de séquence pourrait
  utiliser toute la session.
- Je n'ai qu'un seul découpage de validation. En répéter plusieurs donnerait des scores plus
  stables.
- L'API n'est pas déployée. Je l'ai testée sur ma machine, sans vrai trafic.
- Les données appartiennent à HrFlow.ai et au Challenge Data ENS : elles ne sont pas incluses
  dans ce dépôt.
