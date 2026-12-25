"""Tests rapides : python -m pytest tests -q"""
import math

import pytest
import torch

from src.baseline import CVAE
from src.diffusion import METHODES, Diffusion, calendrier
from src.metriques import distance_frechet, precision_rappel
from src.modele import UNet


@pytest.mark.parametrize("nom", ["lineaire", "cosinus"])
def test_calendrier_decroissant(nom):
    abar = calendrier(nom, 1000)
    assert (abar[1:] < abar[:-1]).all() and abar[0] > 0.99 and abar[-1] < 1e-3


@pytest.mark.parametrize("prediction", ["eps", "v"])
def test_x0_retrouve(prediction):
    """Avec une prédiction parfaite, on retrouve exactement l'image propre."""
    d = Diffusion(prediction=prediction)
    x0, bruit = torch.rand(4, 1, 28, 28) * 2 - 1, torch.randn(4, 1, 28, 28)
    t = 300
    xt, v = d.bruiter(x0, torch.full((4,), t), bruit)
    parfait = lambda x, tt, y: v if prediction == "v" else bruit
    parfait.nb_classes = 10
    y = torch.zeros(4, dtype=torch.long)
    assert torch.allclose(d._predire_x0(parfait, xt, t, y, 1), x0, atol=1e-4)


@pytest.mark.parametrize("methode", METHODES)
def test_methodes_loi_connue(methode):
    """Données gaussiennes N(m, 0,2²) : la bonne sortie du réseau est connue par calcul.
    Chaque méthode doit donc redonner la bonne moyenne et le bon écart-type."""
    d, m, ecart = Diffusion(prediction="v"), 0.1, 0.2

    def ideal(x, t, y):
        a, s = d.a[t[0]].item(), d.s[t[0]].item()
        x0 = m + a * ecart**2 / (a**2 * ecart**2 + s**2) * (x - a * m)
        return (a * x - x0) / s
    ideal.eval, ideal.nb_classes = lambda: None, 10
    g = torch.Generator().manual_seed(0)
    x = d.generer(ideal, torch.zeros(64, dtype=torch.long), 200, methode, generateur=g)
    assert math.isclose(x.mean().item(), m, abs_tol=0.01)
    assert math.isclose(x.std().item(), ecart, rel_tol=0.06)


def test_unet_et_guidance():
    m, d = UNet(16), Diffusion()
    y = torch.tensor([0, 9])
    assert m(torch.randn(2, 1, 28, 28), torch.tensor([0, 999]), y).shape == (2, 1, 28, 28)
    x, film = d.generer(m, y, 5, "dpm++", 2.0, garder=3)
    assert x.shape == (2, 1, 28, 28) and len(film) == 3 and x.abs().max() <= 1


def test_ddim_reproductible():
    m, d, y = UNet(16), Diffusion(), torch.tensor([3])
    a, b = [d.generer(m, y, 5, generateur=torch.Generator().manual_seed(1)) for _ in range(2)]
    assert torch.equal(a, b)


def test_metriques():
    a = torch.randn(400, 8, generator=torch.Generator().manual_seed(0))
    assert abs(distance_frechet(a, a)) < 1e-6
    assert abs(distance_frechet(a, a + 1) - 8) < 1e-6
    assert precision_rappel(a, a) == (1.0, 1.0)
    assert precision_rappel(a, a + 100) == (0.0, 0.0)


def test_cvae():
    x, y = torch.rand(4, 1, 28, 28) * 2 - 1, torch.arange(4)
    m = CVAE()
    assert m.perte(x, y).isfinite() and m.generer(y).shape == x.shape
