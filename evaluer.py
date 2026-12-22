"""La validation par chaîne de tous les modèles, l'enregistrement MLflow et la figure du README.

python evaluer.py           écrit results/ et reports/figures/progression_mrr.png
python evaluer.py dossier   écrit tout dans dossier (pour vérifier sans toucher à results/)
"""

import json
import sys
from ast import literal_eval
from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from hrflow.modele import (
    accuracy,
    calculer_ecart,
    compter_transitions,
    derniere_action,
    hit_at_10,
    markov,
    mrr_at_10,
    numeroter_chaines,
    popularite,
    recos_hybride,
    recos_texte,
    recall_candidats,
    score_final,
    vectoriser,
    voisins,
)

RAW = Path("data/raw")
if len(sys.argv) > 1:
    RESULTS = FIGURES = Path(sys.argv[1])
else:
    RESULTS, FIGURES = Path("results"), Path("reports/figures")

# 1. Les données
x_train = pd.read_csv(RAW / "x_train.csv")
y_train = pd.read_csv(RAW / "y_train.csv")
x_train["job_ids"] = x_train["job_ids"].apply(literal_eval)
x_train["actions"] = x_train["actions"].apply(literal_eval)
with open(RAW / "job_listings.json", encoding="utf-8") as f:
    offres = json.load(f)

# 2. La fuite et les chaînes
x_train["premiere"] = [x_train["job_ids"][k][0] for k in range(len(x_train))]
x_train["premiere_suivante"] = x_train["premiere"].shift(-1)
part_fuite = (x_train["premiere_suivante"] == y_train["job_id"]).mean()
x_train["chaine"] = numeroter_chaines(x_train, y_train)

# 3. Le découpage par chaîne
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
idx_tr, idx_val = next(gss.split(x_train, y_train, groups=x_train["chaine"]))
x_tr, x_val = x_train.iloc[idx_tr], x_train.iloc[idx_val]
y_tr, y_val = y_train.iloc[idx_tr], y_train.iloc[idx_val]
cibles = list(y_val["job_id"])

# 4. Les modèles, appris sur x_tr et mesurés sur x_val
ecart = calculer_ecart(x_tr, y_tr)
top_ecarts = ecart.value_counts().index[:30]
freq_ecart = dict(ecart.value_counts())
transitions = compter_transitions(x_tr, y_tr)
ids_offres, M, id_vers_ligne = vectoriser(offres)

recos = {
    "popularite": popularite(x_tr, x_val),
    "voisins": voisins(x_val, top_ecarts),
    "texte": [recos_texte(s, M, ids_offres, id_vers_ligne) for s in x_val["job_ids"]],
    "markov": markov(x_val, transitions, top_ecarts, offres),
    "hybride": [recos_hybride(s, transitions, ecart, freq_ecart, M, ids_offres, id_vers_ligne)
                for s in x_val["job_ids"]],
}
mrr = {nom: mrr_at_10(r, cibles) for nom, r in recos.items()}
hit = {nom: hit_at_10(r, cibles) for nom, r in recos.items()}
acc = accuracy(derniere_action(x_val), y_val["action"])
score = score_final(mrr["hybride"], acc)
recall_cands, n_cands = recall_candidats(list(x_val["job_ids"]), cibles, transitions, ecart,
                                         M, ids_offres, id_vers_ligne)

# 5. Markov avec un découpage au hasard, pour comparer
x_tr_hasard, x_val_hasard, y_tr_hasard, y_val_hasard = train_test_split(
    x_train, y_train, train_size=0.8, random_state=42)
transitions_hasard = compter_transitions(x_tr_hasard, y_tr_hasard)
top_ecarts_hasard = calculer_ecart(x_tr_hasard, y_tr_hasard).value_counts().index[:30]
recos_markov_hasard = markov(x_val_hasard, transitions_hasard, top_ecarts_hasard, offres)
markov_hasard = mrr_at_10(recos_markov_hasard, list(y_val_hasard["job_id"]))

# 6. Les résultats
validation = {
    "decoupage": "par chaîne (GroupShuffleSplit, 20 % des chaînes, graine 42)",
    "n_train": len(x_tr),
    "n_validation": len(x_val),
    "mrr_at_10": {nom: round(v, 4) for nom, v in mrr.items()},
    "hit_at_10": {nom: round(v, 4) for nom, v in hit.items()},
    "recall_candidats": round(recall_cands, 4),
    "n_candidats_moyen": round(n_cands, 1),
    "accuracy_derniere_action": round(acc, 4),
    "score_final": round(score, 4),
    "poids_hybride": {"markov": 1, "voisins": 0.5, "texte": 0.5},
}
fuite = {
    "n_sessions": len(x_train),
    "part_cible_egale_premiere_offre_suivante": round(part_fuite, 4),
    "n_chaines": x_train["chaine"].nunique(),
    "plus_longue_chaine": int(x_train["chaine"].value_counts().max()),
    "markov_mrr_at_10": {
        "decoupage_au_hasard": round(markov_hasard, 4),
        "decoupage_par_chaine": round(mrr["markov"], 4),
    },
    "n_validation": {"decoupage_au_hasard": len(x_val_hasard), "decoupage_par_chaine": len(x_val)},
}
RESULTS.mkdir(parents=True, exist_ok=True)
for nom, contenu in [("validation.json", validation), ("fuite.json", fuite)]:
    texte = json.dumps(contenu, indent=2, ensure_ascii=False) + "\n"
    (RESULTS / nom).write_text(texte, encoding="utf-8")
print(json.dumps(validation, indent=2, ensure_ascii=False))
print(json.dumps(fuite, indent=2, ensure_ascii=False))

# 7. MLflow : les réglages et les scores de cette évaluation
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("hrflow")
with mlflow.start_run(run_name="evaluer"):
    mlflow.log_params({"decoupage": "par_chaine", "graine": 42, "n_train": len(x_tr),
                       "n_val": len(x_val), "poids_markov": 1, "poids_voisins": 0.5,
                       "poids_texte": 0.5})
    mlflow.log_metrics({f"mrr_{nom}": v for nom, v in mrr.items()})
    mlflow.log_metrics({f"hit_{nom}": v for nom, v in hit.items()})
    mlflow.log_metrics({"accuracy": acc, "score_final": score, "mrr_markov_hasard": markov_hasard,
                        "recall_candidats": recall_cands})

# 8. La figure du README : le MRR@10 de chaque modèle
noms = {"popularite": "Offres populaires", "texte": "TF-IDF", "voisins": "Écarts de numéros",
        "markov": "Markov", "hybride": "Combinaison des trois"}
valeurs = [validation["mrr_at_10"][cle] for cle in noms]
couleurs = ["#d9480f" if cle == "hybride" else "#9aa5b1" for cle in noms]

fig, ax = plt.subplots(figsize=(8, 3.6))
barres = ax.barh(list(noms.values()), valeurs, color=couleurs)
ax.invert_yaxis()  # Offres populaires en haut
for barre, valeur in zip(barres, valeurs):
    ax.text(barre.get_width() + max(valeurs) * 0.01, barre.get_y() + barre.get_height() / 2,
            f"{valeur:.4f}".replace(".", ","), va="center")
ax.set_xlim(0, max(valeurs) * 1.15)
ax.set_xlabel("MRR@10")
ax.xaxis.set_major_formatter(lambda x, _: f"{x:.2f}".replace(".", ","))
ax.set_title("MRR@10 en validation")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
FIGURES.mkdir(parents=True, exist_ok=True)
fig.savefig(FIGURES / "progression_mrr.png", dpi=150)
