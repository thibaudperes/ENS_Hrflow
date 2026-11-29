FROM python:3.12-slim

RUN pip install --no-cache-dir uv

WORKDIR /app

# Couche 1 : les dépendances seules, verrouillées par uv.lock (gardée en cache tant qu'elles ne
# changent pas).
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

# Couche 2 : le code du projet.
COPY src/ src/
RUN uv sync --frozen --no-dev

# Un utilisateur sans droits d'administration : le service n'a besoin que de lire.
RUN useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin app
USER app

# Le modèle n'est pas dans l'image : il est monté en lecture seule sur /models.
ENV PATH="/app/.venv/bin:$PATH"
ENV MODELE_PATH=/models/modele.joblib

EXPOSE 8080
CMD ["uvicorn", "hrflow.serve:app", "--host", "0.0.0.0", "--port", "8080"]
