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
préférences qui changent. J'ai préféré une approche hors ligne, plus facile à valider et à
expliquer : des signaux simples, qui s'appuient surtout sur les dernières offres consultées,
puis un modèle qui apprend à les classer. Ils sont présentés un par un dans la démarche.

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

### 7. Quatrième signal : les offres vues ensemble

Markov a une limite : il ne connaît que l'offre ouverte juste après. Deux offres peuvent
pourtant être liées sans jamais se suivre, parce que les mêmes candidats les ouvrent dans la
même navigation.

Pour chaque paire d'offres, je compte donc le nombre de sessions d'entraînement où elles
apparaissent ensemble, cible comprise. Ce signal s'appelle la co-visitation. Je range les
comptes dans un dictionnaire de dictionnaires, comme pour Markov :

```
{410: {377: 8, 388: 5}}     410 et 377 ont été vues dans 8 mêmes sessions
```

Pour une nouvelle session, chaque offre vote pour les offres vues avec elle. La dernière offre
compte le plus : poids 1 pour la première, 2 pour la deuxième, et ainsi de suite. Je propose
les offres qui ont le plus de votes.

MRR@10 : 0,0783. Son MRR@10 est un peu sous celui de Markov, mais il place la bonne offre dans
les 10 bien plus souvent : 19,8 % des sessions, contre 15,3 % pour Markov.

### 8. Les candidates : réunir les quatre sources

J'ai maintenant quatre modèles : Markov (étape 5), les écarts de numéros (étape 4), le TF-IDF
(étape 6) et la co-visitation (étape 7). Chacun propose ses 50 meilleures offres. Je les mets
toutes ensemble : ce sont les candidates. J'enlève celles que le candidat a déjà vues, et
celles qui n'existent pas dans le catalogue.

Avant de les classer, je vérifie que la bonne offre est au moins parmi elles. Une offre
absente des candidates ne pourra jamais finir dans les 10, quel que soit le classement.

| Sources | Bonne offre parmi les candidates | Candidates en moyenne |
|---|---:|---:|
| Markov, écarts, TF-IDF | 28,7 % | 111 |
| + co-visitation | **50,1 %** | 150 |

La co-visitation fait presque doubler la part des sessions où la bonne offre est parmi les
candidates. Il reste à bien les classer.

### 9. Le classement : des poids fixes à un modèle appris

**Première version : des poids fixes.** Chaque modèle note chaque candidate. Ces notes n'ont
pas la même échelle : je divise chacune par la meilleure note du même modèle, pour qu'elles
soient toutes entre 0 et 1. Puis j'additionne :

```
note finale = 1 × Markov + 0,5 × écart + 0,5 × TF-IDF + 0,5 × co-visitation
```

Exemple avec trois candidates (valeurs fictives) :

| Candidate | Markov | Écart | TF-IDF | Co-visitation | Note finale |
|---|---:|---:|---:|---:|---:|
| 388 | 1 | 0,1 | 0,2 | 0,4 | 1 + 0,05 + 0,1 + 0,2 = **1,35** |
| 411 | 0,25 | 1 | 0,5 | 0,2 | 0,25 + 0,5 + 0,25 + 0,1 = **1,10** |
| 502 | 0 | 0 | 1 | 0 | 0 + 0 + 0,5 + 0 = **0,50** |

MRR@10 : 0,0960. La bonne offre est dans les 10 pour 20,3 % des sessions. Sur les 50,1 % où
elle est parmi les candidates, ce classement n'en garde donc qu'environ 41 %.

Le problème des poids fixes, c'est qu'ils sont les mêmes pour toutes les sessions. Quand la
dernière offre n'a jamais été vue à l'entraînement, Markov n'a rien à dire, et son poids de 1
ne sert à rien. Avec les trois premières sources, j'ai aussi essayé de prendre plus de
candidates, jusqu'à 200 par modèle au lieu de 50 : la bonne offre est plus souvent parmi
elles, mais le MRR@10 et le hit@10 restent exactement les mêmes. Les nouvelles candidates
sont moins bien notées que les anciennes par tous les modèles à la fois : en pratique, une
somme pondérée ne les fait pas remonter.

**Deuxième version : un modèle qui apprend à classer.** Je remplace la somme par un LightGBM
avec l'objectif lambdarank : c'est la méthode LambdaMART. Il ne cherche pas à dire si chaque
offre est bonne ou non. Il compare les candidates d'une même session deux à deux, et corrige
en priorité les erreurs en haut de la liste, là où se joue le MRR@10.

Pour chaque candidate, il reçoit 10 variables :

| Variable | Contenu |
|---|---|
| `note_markov`, `note_ecart`, `note_texte`, `note_covisit` | les 4 notes, entre 0 et 1 |
| `markov_brut`, `votes_brut` | le nombre de transitions et de votes, sans division |
| `taille_ecart`, `sens_ecart` | l'écart de numéro avec la dernière offre, en taille et en sens |
| `clics` | le nombre de fois où l'offre a été ouverte à l'entraînement |
| `longueur_session` | le nombre d'offres déjà consultées |

L'étiquette vaut 1 pour la vraie offre suivante, 0 pour les autres candidates.

Il y a un piège. Prenons trois sessions d'entraînement :

```
S1 : dernière offre 10 → cible 20
S2 : dernière offre 10 → cible 20
S3 : dernière offre 10 → cible 30
```

Si je compte Markov sur les trois sessions, puis que le modèle apprend sur S3, sa bonne réponse
30 a une transition : 10 → 30 a été vu une fois. Mais ce compte vient de S3 elle-même : la
réponse est cachée dans la variable. Avec ce comptage, dans toutes les sessions où le modèle
apprend, la bonne réponse a au moins une transition. Il en conclurait qu'une offre sans
transition n'est jamais la bonne, et la mettrait en bas de la liste. Or, sur de vraies
nouvelles sessions, la bonne réponse n'a une transition que dans environ 18 % des cas : dans
82 % des cas, il la classerait mal. C'est pareil pour la co-visitation.

Je sépare donc l'entraînement en deux, par chaîne : les compteurs sont calculés sur 70 % des
chaînes (comme S1 et S2), et le modèle apprend sur les 30 % restants (comme S3). La bonne
réponse n'a alors une transition que dans une partie des cas, comme en vrai. Pour la
validation et la soumission, les sessions ne sont pas dans l'entraînement : je peux compter
sur tout l'entraînement sans risque, et les compteurs sont plus complets.

Pour choisir les réglages, je n'ai pas regardé la validation. J'ai recoupé les 30 % en deux :
le modèle apprend sur 80 % et je le note sur les 20 % restants. J'ai essayé 18 combinaisons
(pas d'apprentissage, nombre de feuilles, taille minimale d'une feuille), en arrêtant
d'ajouter des arbres dès que la note ne progresse plus. Le meilleur réglage est simple :
42 arbres, un pas de 0,1, 15 feuilles au plus, et au moins 100 candidates par feuille. Avec
mes premiers réglages (300 arbres), le modèle apprenait par cœur ses sessions
d'entraînement. J'ai cherché les poids fixes de la même façon, mais les poids trouvés font
moins bien sur la validation que ceux de départ (MRR@10 de 0,0947 contre 0,0960) : je garde
donc ceux de départ.

MRR@10 : 0,1137. La bonne offre est dans les 10 pour 24,1 % des sessions : le classement garde
maintenant environ 48 % des bonnes offres présentes parmi les candidates, contre 41 % avec
les poids fixes. Les candidates sont les mêmes : tout le gain vient du classement.

Les variables qui comptent le plus pour le modèle (part du gain) :

| Variable | Part |
|---|---:|
| `note_covisit` | 40,0 % |
| `note_ecart` | 20,4 % |
| `clics` | 9,5 % |
| `note_texte` | 8,9 % |
| `taille_ecart` | 7,1 % |
| `note_markov` | 6,2 % |
| `votes_brut` | 5,7 % |
| `markov_brut` | 0,8 % |
| `longueur_session` | 0,7 % |
| `sens_ecart` | 0,6 % |

La co-visitation arrive largement en tête. Markov ne pèse presque plus rien, sans doute parce
que la co-visitation compte aussi la paire « dernière offre → cible » : elle contient déjà
l'essentiel de son information.

### 10. La prochaine action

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
| Offres vues ensemble (co-visitation) | 0,0783 | 19,8 % |
| Enchaînements (Markov) | 0,0803 | 15,3 % |
| Combinaison à poids fixes | 0,0960 | 20,3 % |
| **Classement appris (LightGBM)** | **0,1137** | **24,1 %** |

![MRR@10 en validation](reports/figures/progression_mrr.png)

Le modèle final place la bonne offre dans sa liste pour 24,1 % des sessions, contre 1,4 % pour
la référence. Son MRR@10 est environ 22 fois plus élevé.

Avec l'action, juste dans 85,74 % des cas, le score final est de **0,3368**.

Pour la soumission, le modèle est réentraîné sur toutes les sessions d'entraînement, puis
appliqué aux 1 819 sessions de test. Pour chaque session de test, il ne regarde que ses
propres offres, jamais la session suivante.

### Le gain du classement appris est-il solide ?

Un écart mesuré sur un seul découpage peut venir du hasard. J'ai donc refait tout le duel
sur 5 autres découpages par chaîne : à chaque fois, tous les compteurs et le modèle sont
réappris de zéro.

| Découpage | Poids fixes | Classement appris |
|---|---:|---:|
| 1 | 0,1033 | **0,1331** |
| 2 | 0,0980 | **0,1205** |
| 3 | 0,0925 | **0,1090** |
| 4 | 0,0939 | **0,1152** |
| 5 | 0,0972 | **0,1170** |

Le classement appris gagne sur les 5 découpages : +0,0220 de MRR@10 en moyenne (environ
+23 %), et jamais moins de +0,0165.

### Les offres jamais vues à l'entraînement

Dans 8,0 % des sessions de validation (259 sessions), la bonne offre n'apparaît nulle part à
l'entraînement. Aucune transition, aucun vote : la co-visitation ne peut pas la trouver.

| Modèle | Offres déjà vues | Offres jamais vues |
|---|---:|---:|
| Co-visitation | 0,0851 | 0,0000 |
| Combinaison à poids fixes | 0,0967 | 0,0885 |
| **Classement appris** | **0,1085** | **0,1725** |

Sur ces offres, le classement appris fait presque deux fois mieux que les poids fixes. Mon
hypothèse : il s'appuie sur l'écart de numéro quand la co-visitation ne dit rien, car une offre
nouvelle porte sans doute un numéro proche de la dernière offre ouverte. Je ne l'ai pas vérifié
en détail. Ces chiffres ne reposent que sur 259 sessions : ils sont à lire avec prudence.

## Du notebook à un service

Un modèle qui ne tourne que dans un notebook ne sert qu'à son auteur. J'ai voulu aller un
cran plus loin et le rendre utilisable par une autre application.

**Une API.** C'est une porte d'entrée pour d'autres programmes. On lui envoie une session,
elle répond avec les 10 offres du classement appris et l'action. Je l'ai écrite avec FastAPI.

```
POST /recommend
{"job_ids": [415, 409, 410], "actions": ["view", "view", "apply"]}

réponse : {"job_ids": [...10 offres...], "action": "apply"}
```

Si la demande est invalide (une offre inconnue, deux listes de tailles différentes), l'API
répond par une erreur claire au lieu de planter. Chaque recommandation est notée dans un
journal, au format JSON.

**Le temps de réponse.** Sur 500 sessions de validation, le modèle répond en 15,2 ms en
moyenne, et en moins de 16,4 ms pour 95 % d'entre elles. C'est mesuré sur ma machine, sans
le réseau.

**Un conteneur Docker.** C'est une boîte qui contient le code et toutes ses bibliothèques, aux
bonnes versions. Elle tourne de la même façon sur n'importe quelle machine. LightGBM a besoin
d'une bibliothèque système (`libgomp1`), que j'installe dans l'image. Le modèle entraîné
n'est pas dans la boîte : il est branché au lancement, en lecture seule.

**Des tests automatiques.** Ce sont de petits programmes qui vérifient que le code fait ce
qu'il doit. Par exemple, que le MRR est bien calculé, ou qu'une offre déjà vue n'est jamais
recommandée. Ils tournent sur des données inventées, puisque les vraies ne peuvent pas être
publiées.

**L'intégration continue.** À chaque modification envoyée sur GitHub, une machine relance
automatiquement les tests et reconstruit le conteneur. Le badge vert en haut de la page
indique que tout passe.

**La surveillance de la dérive.** Un modèle vieillit si les candidats changent de
comportement. Je résume donc chaque session par 7 nombres (sa longueur, la part de
candidatures…), puis un test statistique (Kolmogorov-Smirnov) compare les nouvelles sessions
à celles de l'entraînement. Sur les sessions de test, les candidats naviguent comme à
l'entraînement. Une seule différence ressort : 6,7 % des offres qu'ils ouvrent sont nouvelles,
absentes de l'entraînement. C'est normal sur un site d'emploi, où des annonces sont publiées
en continu.

**Le suivi des expériences.** Chaque évaluation est enregistrée avec MLflow, avec ses réglages
et ses scores. Ça permet de comparer deux versions du modèle sans se fier à sa mémoire.

## Et en ligne ?

Toutes ces mesures sont faites hors ligne, sur des navigations passées. Elles ont une
limite : les candidats n'ont pu ouvrir que les offres que le site leur montrait. Une offre que
mon modèle recommande, mais que le site n'affichait pas, ne peut jamais apparaître comme
bonne réponse. C'est le biais d'exposition : le score hors ligne peut sous-estimer ou
surestimer un modèle qui recommande autre chose que le site.

Pour savoir si le modèle fait vraiment mieux, il faudrait un test A/B. Je couperais les
visiteurs au hasard en deux groupes : l'un voit les recommandations actuelles du site,
l'autre celles de mon modèle. Après deux à quatre semaines, je comparerais d'abord le taux de
clic sur les offres recommandées, puis ce qui compte vraiment pour un jobboard : le taux de
candidatures. Je surveillerais aussi le temps de réponse, pour que la page ne ralentisse pas.

## Le notebook

Toute la démarche est détaillée dans
[`notebooks/hrflow_analyse.ipynb`](notebooks/hrflow_analyse.ipynb), avec le code et les
résultats de chaque étape. Il se lit directement sur GitHub, sans rien installer.

La validation croisée, les offres jamais vues et le temps de réponse sont calculés par
`evaluer.py`, qui écrit tout dans `results/validation.json`. Il tourne en environ 16 minutes,
à cause des 5 modèles de la validation croisée.

## Limites

- Les candidates ne contiennent la bonne offre que dans 50,1 % des sessions. Une nouvelle
  source, par exemple des vecteurs d'offres appris sur les sessions, pourrait en ajouter.
- Les compteurs utilisés par le modèle sont calculés sur 70 % de l'entraînement quand il
  apprend, et sur tout l'entraînement quand il recommande. Les valeurs brutes (votes,
  transitions, clics) sont donc environ 1,4 fois plus grandes au moment de recommander.
- Les réglages du LightGBM ont été choisis sur une partie de l'entraînement, parmi 18
  combinaisons seulement. Les poids 1 / 0,5 / 0,5 viennent d'une recherche faite plus tôt dans
  le projet, et le poids 0,5 de la co-visitation a été choisi en regardant la validation : la
  comparaison est donc plutôt favorable aux poids fixes.
- Les résultats sur les offres jamais vues ne reposent que sur 259 sessions.
- Le temps de réponse est mesuré sur ma machine, sans le réseau. L'API n'est pas déployée : je
  l'ai testée en local et dans Docker, sans vrai trafic.
- Les données appartiennent à HrFlow.ai et au Challenge Data ENS : elles ne sont pas incluses
  dans ce dépôt.
