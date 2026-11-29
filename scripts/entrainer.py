"""Le modèle final, entraîné sur tout le train : models/modele.joblib (non versionné).

C'est le dictionnaire modele que charge l'API (monté en lecture seule sur /models dans Docker).
"""

from pathlib import Path

import joblib

from hrflow.donnees import charger
from hrflow.hybride import entrainer

MODELS = Path(__file__).resolve().parents[1] / "models"


def main() -> None:
    x_train, y_train, _, offres = charger()
    modele = entrainer(x_train, y_train, offres)
    MODELS.mkdir(exist_ok=True)
    joblib.dump(modele, MODELS / "modele.joblib")
    taille = (MODELS / "modele.joblib").stat().st_size / 1e6
    n_offres = len(modele["ids_offres"])
    print(f"modele.joblib : {taille:.1f} Mo, {len(x_train)} sessions, {n_offres} offres")


if __name__ == "__main__":
    main()
