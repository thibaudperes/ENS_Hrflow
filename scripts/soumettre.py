"""La soumission : hybride entraîné sur tout le train, dernière action (notebook, section 9).

Écrit submissions/soumission.csv (non versionné). La fuite des sessions coupées n'est pas utilisée.
"""

from ast import literal_eval
from pathlib import Path

import pandas as pd

from hrflow.donnees import charger
from hrflow.hybride import entrainer, recos_hybride
from hrflow.simples import derniere_action

SORTIE = Path(__file__).resolve().parents[1] / "submissions"


def verifier(soumission: pd.DataFrame, x_test: pd.DataFrame) -> None:
    recos = [literal_eval(r) for r in soumission["job_id"]]
    assert list(soumission.columns) == ["session_id", "action", "job_id"]
    assert len(soumission) == len(x_test)
    assert (soumission["session_id"].to_numpy() == x_test["session_id"].to_numpy()).all()
    assert not soumission.isna().any().any()
    assert all(len(r) == 10 and len(set(r)) == 10 for r in recos)
    assert not any(set(r) & set(vues) for r, vues in zip(recos, x_test["job_ids"], strict=True))
    assert soumission["action"].isin(["view", "apply"]).all()


def main() -> None:
    x_train, y_train, x_test, offres = charger()
    modele = entrainer(x_train, y_train, offres)  # Markov et les écarts sur TOUT le train

    recos_test = [recos_hybride(s, modele) for s in x_test["job_ids"]]
    actions_test = [derniere_action(a) for a in x_test["actions"]]

    soumission = pd.DataFrame(
        {
            "session_id": x_test["session_id"],
            "action": actions_test,
            "job_id": [str(r) for r in recos_test],  # une liste écrite comme un texte
        }
    )
    verifier(soumission, x_test)
    SORTIE.mkdir(exist_ok=True)
    soumission.to_csv(SORTIE / "soumission.csv", index=False)
    print(f"soumission.csv : {len(soumission)} lignes, vérifications passées")


if __name__ == "__main__":
    main()
