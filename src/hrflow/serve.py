"""Point d'entrée d'uvicorn : charge le modèle depuis MODELE_PATH et crée l'application."""

from hrflow.api import charger_modele, create_app

app = create_app(charger_modele())
