"""Mesures de qualité, de fidélité et de diversité.

Toutes utilisent les 64 caractéristiques de notre classifieur Fashion-MNIST. La distance de
Fréchet obtenue (« FD ») suit la formule du FID, mais ses valeurs ne sont PAS comparables aux
FID publiés, qui utilisent le réseau Inception.
"""
import numpy as np
import torch
from scipy import linalg


def distance_frechet(a, b):
    """Écart entre deux nuages de points résumés par moyenne et covariance (0 = identiques)."""
    a, b = a.double().cpu().numpy(), b.double().cpu().numpy()
    ma, mb = a.mean(0), b.mean(0)
    ca, cb = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    # trace de la racine de ca*cb : valeurs propres réelles et positives
    valeurs = linalg.eigvals(ca @ cb).real.clip(min=0)
    return float(((ma - mb) ** 2).sum() + np.trace(ca) + np.trace(cb) - 2 * np.sqrt(valeurs).sum())


def precision_rappel(reel, genere, k=5):
    """Précision : part d'images générées proches du réel.
    Rappel : part du réel couverte par les images générées (diversité)."""
    def rayons(z):
        return torch.cdist(z, z).kthvalue(k + 1, dim=1).values
    d = torch.cdist(genere, reel)
    precision = (d <= rayons(reel)[None]).any(1).float().mean().item()
    rappel = (d.T <= rayons(genere)[None]).any(1).float().mean().item()
    return precision, rappel


def diversite_intra(images, y):
    """Distance moyenne entre deux images d'une même classe (en pixels, moyenne des classes)."""
    res = []
    for c in y.unique():
        z = images[y == c].flatten(1)
        res.append(torch.pdist(z).mean().item())
    return float(np.mean(res))


def plus_proche_voisin(images, base, taille=250):
    """Distance de chaque image à la plus proche image d'entraînement, et son indice."""
    b = base.flatten(1)
    dist, ind = zip(*[torch.cdist(p.flatten(1), b).min(1) for p in images.split(taille)])
    return torch.cat(dist), torch.cat(ind)


def evaluer(images, y, juge, reel_x, reel_y):
    """Toutes les mesures pour un lot d'images générées. `reel` : même nombre d'images de test."""
    f, pred = juge.analyser(images)
    fr, _ = juge.analyser(reel_x)
    p, r = precision_rappel(fr, f)
    return {"fd": distance_frechet(fr, f),
            "conformite": (pred == y).float().mean().item(),
            "precision": p, "rappel": r,
            "diversite": diversite_intra(images, y) / diversite_intra(reel_x, reel_y)}
