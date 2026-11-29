"""Lecture des fichiers du challenge (notebook, sections 1.2 à 1.5 et 9.1)."""

import json
from ast import literal_eval
from pathlib import Path

import pandas as pd

RAW = Path(__file__).resolve().parents[2] / "data" / "raw"


def lire_sessions(chemin: Path) -> pd.DataFrame:
    """Un CSV de sessions, avec job_ids et actions reconvertis en vraies listes."""
    sessions = pd.read_csv(chemin)
    # Un CSV ne contient que du texte : "[305, 299]" doit redevenir la liste [305, 299].
    sessions["job_ids"] = sessions["job_ids"].apply(literal_eval)
    sessions["actions"] = sessions["actions"].apply(literal_eval)
    return sessions


def charger(raw: Path = RAW) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """x_train, y_train, x_test et le dictionnaire des textes d'offres {"84": texte, …}."""
    raw = Path(raw)
    x_train = lire_sessions(raw / "x_train.csv")
    y_train = pd.read_csv(raw / "y_train.csv")
    x_test = lire_sessions(raw / "x_test.csv")
    with open(raw / "job_listings.json", encoding="utf-8") as f:
        offres = json.load(f)
    # Tout le code suppose que la ligne k de x_train et la ligne k de y_train sont la même session.
    assert (x_train["session_id"] == y_train["session_id"]).all()
    return x_train, y_train, x_test, offres
