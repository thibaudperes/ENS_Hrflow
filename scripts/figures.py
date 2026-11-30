"""La figure du README : le MRR@10 de chaque modèle en validation.

Lit results/validation.json et écrit reports/figures/progression_mrr.png.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # pas de fenêtre : on écrit seulement un fichier
import matplotlib.pyplot as plt  # noqa: E402

RACINE = Path(__file__).resolve().parents[1]
VALIDATION = RACINE / "results" / "validation.json"
FIGURE = RACINE / "reports" / "figures" / "progression_mrr.png"

# Clé dans validation.json → libellé affiché, dans l'ordre de la figure (de haut en bas).
MODELES = {
    "popularite": "Offres populaires",
    "texte": "TF-IDF",
    "voisins": "Écarts de numéros",
    "markov": "Markov",
    "hybride": "Combinaison des trois",
}
GRIS, ACCENT = "#9aa5b1", "#d9480f"


def en_francais(valeur: float) -> str:
    return f"{valeur:.4f}".replace(".", ",")


def main() -> None:
    mrr = json.loads(VALIDATION.read_text(encoding="utf-8"))["mrr_at_10"]
    libelles = list(MODELES.values())
    valeurs = [mrr[cle] for cle in MODELES]
    couleurs = [ACCENT if cle == "hybride" else GRIS for cle in MODELES]

    fig, ax = plt.subplots(figsize=(8, 3.6), facecolor="white")
    ax.set_facecolor("white")
    barres = ax.barh(libelles, valeurs, color=couleurs)
    ax.invert_yaxis()  # Offres populaires en haut, Combinaison des trois en bas
    for barre, valeur in zip(barres, valeurs, strict=True):
        ax.text(
            barre.get_width() + max(valeurs) * 0.01,
            barre.get_y() + barre.get_height() / 2,
            en_francais(valeur),
            va="center",
        )
    ax.set_xlim(0, max(valeurs) * 1.15)
    ax.set_xlabel("MRR@10")
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:.2f}".replace(".", ","))
    ax.set_title("MRR@10 en validation")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()

    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE, dpi=150, facecolor="white")
    print(f"Figure écrite : {FIGURE.relative_to(RACINE)}")


if __name__ == "__main__":
    main()
