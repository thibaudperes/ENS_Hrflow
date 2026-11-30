"""Validation par chaîne de tous les modèles, et comparaison de Markov : hasard contre chaîne.

Écrit results/validation.json et results/fuite.json, et enregistre une run MLflow (mlflow.db).
"""

import json
import time
from pathlib import Path

import mlflow

from hrflow.chaines import (
    SEED,
    decouper_au_hasard,
    decouper_par_chaine,
    numeroter_chaines,
    part_fuite,
)
from hrflow.donnees import charger
from hrflow.hybride import WM, WT, WV, entrainer, recos_hybride
from hrflow.markov import compter_transitions, recos_markov
from hrflow.metriques import accuracy, hit_at_10, mrr_at_10, score_final
from hrflow.simples import (
    calculer_ecarts,
    classement_popularite,
    derniere_action,
    plus_frequents,
    recos_popularite,
    recos_voisins,
)
from hrflow.texte import recos_texte, vectoriser

RACINE = Path(__file__).resolve().parents[1]
RESULTS = RACINE / "results"


def ecrire(nom: str, contenu: dict) -> None:
    RESULTS.mkdir(exist_ok=True)
    texte = json.dumps(contenu, indent=2, ensure_ascii=False) + "\n"
    (RESULTS / nom).write_text(texte, encoding="utf-8")


def main() -> None:
    debut = time.perf_counter()
    x_train, y_train, _, offres = charger()
    texte = vectoriser(offres)  # le texte ne dépend pas du découpage : calculé une seule fois

    # 1. La fuite et les chaînes
    chaines = numeroter_chaines(x_train, y_train)
    x_tr, x_val, y_tr, y_val = decouper_par_chaine(x_train, y_train, chaines)
    assert not set(chaines.loc[x_tr.index]) & set(chaines.loc[x_val.index])
    sessions, cibles = list(x_val["job_ids"]), list(y_val["job_id"])

    # 2. Tous les modèles, entraînés et mesurés sur le découpage par chaîne
    modele = entrainer(x_tr, y_tr, texte=texte)
    classement = classement_popularite(x_tr)
    recos = {
        "popularite": [recos_popularite(s, classement) for s in sessions],
        "voisins": [recos_voisins(s, modele["top_ecarts"]) for s in sessions],
        "texte": [recos_texte(s, modele) for s in sessions],
        "markov": [recos_markov(s, modele) for s in sessions],
        "hybride": [recos_hybride(s, modele) for s in sessions],
    }
    mrr = {nom: mrr_at_10(r, cibles) for nom, r in recos.items()}
    hit = {nom: hit_at_10(r, cibles) for nom, r in recos.items()}
    acc = float(accuracy([derniere_action(a) for a in x_val["actions"]], y_val["action"]))
    score = score_final(mrr["hybride"], acc)

    # 3. Markov sur un découpage au hasard : des morceaux d'une même navigation des deux côtés
    xh_tr, xh_val, yh_tr, yh_val = decouper_au_hasard(x_train, y_train)
    modele_h = {
        "transitions": compter_transitions(xh_tr, yh_tr),
        "top_ecarts": plus_frequents(calculer_ecarts(xh_tr, yh_tr)),
        "ids_offres": modele["ids_offres"],
    }
    recos_h = [recos_markov(s, modele_h) for s in xh_val["job_ids"]]
    markov_hasard = mrr_at_10(recos_h, list(yh_val["job_id"]))

    ecrire(
        "validation.json",
        {
            "decoupage": f"par chaîne (GroupShuffleSplit, 20 % des chaînes, graine {SEED})",
            "n_train": len(x_tr),
            "n_validation": len(x_val),
            "mrr_at_10": {nom: round(v, 4) for nom, v in mrr.items()},
            "hit_at_10": {nom: round(v, 4) for nom, v in hit.items()},
            "accuracy_derniere_action": round(acc, 4),
            "score_final": round(score, 4),
            "poids_hybride": {"markov": WM, "voisins": WV, "texte": WT},
        },
    )
    ecrire(
        "fuite.json",
        {
            "n_sessions": len(x_train),
            "part_cible_egale_premiere_offre_suivante": round(part_fuite(x_train, y_train), 4),
            "n_chaines": int(chaines.nunique()),
            "plus_longue_chaine": int(chaines.value_counts().max()),
            "markov_mrr_at_10": {
                "decoupage_au_hasard": round(markov_hasard, 4),
                "decoupage_par_chaine": round(mrr["markov"], 4),
            },
            "n_validation": {
                "decoupage_au_hasard": len(xh_val),
                "decoupage_par_chaine": len(x_val),
            },
        },
    )

    mlflow.set_tracking_uri(f"sqlite:///{RACINE / 'mlflow.db'}")
    mlflow.set_experiment("hrflow")
    with mlflow.start_run(run_name="evaluer"):
        mlflow.log_params(
            {"decoupage": "par_chaine", "graine": SEED, "n_train": len(x_tr), "n_val": len(x_val)}
        )
        mlflow.log_params({"poids_markov": WM, "poids_voisins": WV, "poids_texte": WT})
        mlflow.log_metrics({f"mrr_{nom}": v for nom, v in mrr.items()})
        mlflow.log_metrics({f"hit_{nom}": v for nom, v in hit.items()})
        mlflow.log_metrics(
            {"accuracy": acc, "score_final": score, "mrr_markov_hasard": markov_hasard}
        )

    print(f"validation par chaîne : {len(x_tr)} sessions en train, {len(x_val)} en validation")
    for nom, v in mrr.items():
        print(f"  MRR@10 {nom:<11} {v:.4f}   hit@10 {hit[nom]:.4f}")
    print(f"  accuracy (dernière action) {acc:.4f}")
    print(f"  score final {score:.4f}")
    print(f"Markov : {markov_hasard:.4f} au hasard, {mrr['markov']:.4f} par chaîne")
    print(f"{time.perf_counter() - debut:.0f} s")


if __name__ == "__main__":
    main()
