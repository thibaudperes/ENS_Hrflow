"""La fuite des sessions coupées, les chaînes et les découpages (notebook, sections 1.7, 3, 4)."""

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

SEED = 42


def premiere_suivante(x: pd.DataFrame) -> pd.Series:
    """À la ligne de la session s : la 1re offre de la session s+1 (NaN pour la dernière)."""
    premiere = pd.Series([session[0] for session in x["job_ids"]], index=x.index)
    return premiere.shift(-1)


def part_fuite(x: pd.DataFrame, y: pd.DataFrame) -> float:
    """Part des sessions dont la cible est la 1re offre de la session suivante."""
    return float((premiere_suivante(x) == y["job_id"]).mean())


def numeroter_chaines(x: pd.DataFrame, y: pd.DataFrame) -> pd.Series:
    """Un numéro de chaîne par session : s et s+1 partagent une chaîne si elles sont liées."""
    lien = y["job_id"] == premiere_suivante(x)  # True : s et s+1 sont la même navigation
    chaines = []
    numero = 0
    for s in range(len(x)):
        chaines.append(numero)  # la session s reçoit le numéro de la chaîne en cours
        if not lien.iloc[s]:  # pas liée à la suivante : la chaîne s'arrête là
            numero = numero + 1
    return pd.Series(chaines, index=x.index, name="chaine")


def decouper_par_chaine(x, y, chaines, test_size=0.2, seed=SEED):
    """20 % des chaînes en validation : une navigation n'est jamais coupée en deux."""
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    idx_tr, idx_val = next(gss.split(x, y, groups=chaines))
    return x.iloc[idx_tr], x.iloc[idx_val], y.iloc[idx_tr], y.iloc[idx_val]


def decouper_au_hasard(x, y, seed=SEED):
    """20 % des sessions en validation, au hasard : coupe des navigations en deux."""
    x_tr, x_val, y_tr, y_val = train_test_split(x, y, train_size=0.8, random_state=seed)
    return x_tr, x_val, y_tr, y_val
