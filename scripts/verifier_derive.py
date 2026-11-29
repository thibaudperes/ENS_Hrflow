"""Contrôle manuel : les sessions de test ressemblent-elles aux sessions d'entraînement ?"""

from hrflow.derive import profil_sessions, table_derive
from hrflow.donnees import charger


def main() -> None:
    x_train, y_train, x_test, _ = charger()
    offres_connues = set(x_train["job_ids"].explode()) | set(y_train["job_id"])
    reference = profil_sessions(x_train, offres_connues)
    courant = profil_sessions(x_test, offres_connues)
    table = table_derive(reference, courant)
    print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    derives = table.loc[table["derive"], "caracteristique"].tolist()
    print(f"\nDérive sur {len(derives)}/{len(table)} caractéristiques : {derives or 'aucune'}")


if __name__ == "__main__":
    main()
