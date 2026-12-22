FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

# Les bibliothèques d'abord : cette couche reste en cache tant que requirements.txt ne change pas
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Puis le code du service
COPY hrflow/ hrflow/

# Un utilisateur sans droits d'administration : le service n'a besoin que de lire
RUN useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin app
USER app

# Le modèle n'est pas dans l'image : il est monté au lancement, en lecture seule, sur /models
ENV MODELE_PATH=/models/modele.joblib

EXPOSE 8080
CMD ["uvicorn", "hrflow.api:app", "--host", "0.0.0.0", "--port", "8080"]
