"""Le modèle final, appris sur tout le train : sa sauvegarde pour l'API, puis la soumission.

python entrainer.py   écrit models/modele.joblib et submissions/soumission.csv
"""

import json
from ast import literal_eval
from pathlib import Path

import joblib
import pandas as pd

from hrflow.modele import (
    calculer_ecart,
    compter_clics,
    compter_covisit,
    compter_transitions,
    derniere_action,
    entrainer_ranker,
    numeroter_chaines,
    recos_ranker,
    vectoriser,
)

RAW = Path("data/raw")

# 1. Les données
x_train = pd.read_csv(RAW / "x_train.csv")
y_train = pd.read_csv(RAW / "y_train.csv")
x_test = pd.read_csv(RAW / "x_test.csv")
for x in (x_train, x_test):
    x["job_ids"] = x["job_ids"].apply(literal_eval)
    x["actions"] = x["actions"].apply(literal_eval)
with open(RAW / "job_listings.json", encoding="utf-8") as f:
    offres = json.load(f)

# Les chaînes, pour que le ranker apprenne sur des navigations entières
x_train["premiere"] = [x_train["job_ids"][k][0] for k in range(len(x_train))]
x_train["premiere_suivante"] = x_train["premiere"].shift(-1)
x_train["chaine"] = numeroter_chaines(x_train, y_train)

# 2. Le modèle sur TOUT le train : Markov, les écarts et le texte, la co-visitation et le ranker
ecart = calculer_ecart(x_train, y_train)
ids_offres, M, id_vers_ligne = vectoriser(offres)
modele = {
    "transitions": compter_transitions(x_train, y_train),
    "ecart": ecart,
    "freq_ecart": dict(ecart.value_counts()),
    "M": M,
    "ids_offres": ids_offres,
    "id_vers_ligne": id_vers_ligne,
    "covisit": compter_covisit(x_train, y_train),
    "clics": compter_clics(x_train),
    "ranker": entrainer_ranker(x_train, y_train, M, ids_offres, id_vers_ligne),
}
Path("models").mkdir(exist_ok=True)
joblib.dump(modele, "models/modele.joblib")

# 3. La soumission : chaque session de test ne regarde que ses propres offres
recos_test = [recos_ranker(s, **modele) for s in x_test["job_ids"]]
soumission = pd.DataFrame({
    "session_id": x_test["session_id"],
    "action": derniere_action(x_test),
    "job_id": [str(r) for r in recos_test],
})
Path("submissions").mkdir(exist_ok=True)
soumission.to_csv("submissions/soumission.csv", index=False)

print(soumission.head())
print(len(soumission), all(len(r) == 10 for r in recos_test))
