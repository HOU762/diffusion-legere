"""Télécharge Fashion-MNIST (30 Mo) depuis le dépôt officiel de Zalando Research.

Usage : python data/telecharger.py
Chaque fichier est contrôlé avec la somme MD5 publiée par les auteurs.
"""
import hashlib
import urllib.request
from pathlib import Path

DOSSIER = Path(__file__).resolve().parent / "brut"
BASE = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
FICHIERS = {
    "train-images-idx3-ubyte.gz": "8d4fb7e6c68d591d4c3dfef9ec88bf0d",
    "train-labels-idx1-ubyte.gz": "25c81989df183df01b3e8a0aad5dffbe",
    "t10k-images-idx3-ubyte.gz": "bef4ecab320f06d8554ea6380940ec79",
    "t10k-labels-idx1-ubyte.gz": "bb300cfdad3c16e7a12a480ee83cd310",
}


def md5(chemin):
    return hashlib.md5(chemin.read_bytes()).hexdigest()


def telecharger():
    DOSSIER.mkdir(parents=True, exist_ok=True)
    for nom, somme in FICHIERS.items():
        cible = DOSSIER / nom
        if cible.exists() and md5(cible) == somme:
            continue
        print("Téléchargement :", nom)
        urllib.request.urlretrieve(BASE + nom, cible)
        if md5(cible) != somme:
            cible.unlink()
            raise RuntimeError(f"Fichier corrompu : {nom}. Relancez le script.")
    print("Fashion-MNIST est prêt dans", DOSSIER)


if __name__ == "__main__":
    telecharger()
