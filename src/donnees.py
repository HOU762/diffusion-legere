"""Chargement de Fashion-MNIST et choix d'un sous-ensemble équilibré."""
import gzip
import sys

import numpy as np
import torch

from .utils import RACINE

CLASSES = ["T-shirt", "Pantalon", "Pull", "Robe", "Manteau",
           "Sandale", "Chemise", "Basket", "Sac", "Bottine"]


def _lire(nom, entete):
    chemin = RACINE / "data" / "brut" / nom
    if not chemin.exists():
        sys.path.insert(0, str(RACINE / "data"))
        from telecharger import telecharger
        telecharger()
    with gzip.open(chemin) as f:
        return np.frombuffer(f.read(), np.uint8, offset=entete)


def charger(partie="train", classes=None, par_classe=None, graine=0):
    """Renvoie (images, étiquettes).

    images     : tenseur N x 1 x 28 x 28 entre -1 et 1
    étiquettes : numéros d'origine de Fashion-MNIST (0 à 9)
    par_classe : nombre d'images gardées pour chaque classe (None = toutes)
    """
    prefixe = "train" if partie == "train" else "t10k"
    x = _lire(f"{prefixe}-images-idx3-ubyte.gz", 16).reshape(-1, 1, 28, 28)
    y = _lire(f"{prefixe}-labels-idx1-ubyte.gz", 8)
    classes = list(range(10)) if classes is None else classes
    alea = np.random.default_rng(graine)
    indices = []
    for c in classes:
        i = np.flatnonzero(y == c)
        if par_classe is not None:
            i = alea.choice(i, par_classe, replace=False)
        indices.append(i)
    indices = np.sort(np.concatenate(indices))
    images = torch.from_numpy(x[indices].copy()).float() / 127.5 - 1
    return images, torch.from_numpy(y[indices].astype(np.int64))


def lots(x, y, taille, generateur=None):
    """Mini-lots mélangés (le dernier lot incomplet est ignoré)."""
    ordre = torch.randperm(len(x), generator=generateur)
    for i in range(0, len(x) - taille + 1, taille):
        j = ordre[i:i + taille]
        yield x[j], y[j]
